#pragma once
#include "simulator.hpp"
#include <vector>

namespace sjtu {

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  size_t n = keys.size();

  // We need to keep K and V concatenated up to round i, or concatenate incrementally.
  // Notice keys and values are in HBM.
  // We can maintain K_prefix and V_prefix in HBM or SRAM.
  // In each round i:
  // query is Q_i (shape: (i+1, 512)), in HBM.
  // K_prefix has shape (i+1, 512)
  // V_prefix has shape (i+1, 512)

  // Let's create prefixes:
  Matrix *k_accum = keys[0];
  Matrix *v_accum = values[0];

  // We can track them across iterations.
  for (size_t i = 0; i < n; ++i) {
    auto current_query = rater.GetNextQuery(); // shape: (i+1, 512) in HBM

    if (i > 0) {
      // Concatenate keys[i] to k_accum in HBM
      Matrix *new_k = matrix_memory_allocator.Allocate("k_accum_" + std::to_string(i));
      gpu_sim.Concat(k_accum, keys[i], new_k, 0, Position::kInGpuHbm);
      if (i > 1) {
        gpu_sim.ReleaseMatrix(k_accum);
      }
      k_accum = new_k;

      // Concatenate values[i] to v_accum in HBM
      Matrix *new_v = matrix_memory_allocator.Allocate("v_accum_" + std::to_string(i));
      gpu_sim.Concat(v_accum, values[i], new_v, 0, Position::kInGpuHbm);
      if (i > 1) {
        gpu_sim.ReleaseMatrix(v_accum);
      }
      v_accum = new_v;
    }

    // Now k_accum and v_accum are shape (i+1, 512) in HBM.
    // To do MatMul, we need matrices in SRAM.
    // 1. Copy or Move Q, K, V to SRAM?
    // Note: k_accum and v_accum will be needed for future iterations, so we should Copy them or Copy first then Move.
    // Or Copy in HBM then MoveMatrixToSharedMem, or Move to SRAM and Copy back to HBM, etc.
    // Let's Copy k_accum and v_accum in HBM, or copy to SRAM.
    // Wait! Can Copy have src in HBM and dest in SRAM?
    // Look at Copy implementation: dest->position_ = src->GetPosition(). Copy keeps same position!
    // So to get a copy in SRAM:
    // We can Copy k_accum in HBM -> k_copy (HBM) -> MoveMatrixToSharedMem(k_copy) -> k_copy (SRAM).
    Matrix *k_sram = matrix_memory_allocator.Allocate("k_sram_" + std::to_string(i));
    gpu_sim.Copy(k_accum, k_sram, Position::kInGpuHbm);
    gpu_sim.MoveMatrixToSharedMem(k_sram);

    Matrix *v_sram = matrix_memory_allocator.Allocate("v_sram_" + std::to_string(i));
    gpu_sim.Copy(v_accum, v_sram, Position::kInGpuHbm);
    gpu_sim.MoveMatrixToSharedMem(v_sram);

    // For current_query, it's only used in this round, so we can directly Move it to SharedMem!
    gpu_sim.MoveMatrixToSharedMem(current_query);

    // Transpose k_sram in SRAM:
    gpu_sim.Transpose(k_sram, Position::kInSharedMemory); // Now k_sram is (512, i+1)

    // Q: (i+1, 512), K^T: (512, i+1)
    // MatMul(Q, K^T) -> QK (shape: (i+1, i+1))
    Matrix *qk = matrix_memory_allocator.Allocate("qk_" + std::to_string(i));
    gpu_sim.MatMul(current_query, k_sram, qk);

    // Release k_sram and current_query from SRAM as they are no longer needed
    gpu_sim.ReleaseMatrix(k_sram);
    gpu_sim.ReleaseMatrix(current_query);

    // Now row-wise softmax of qk.
    // qk has (i+1) rows.
    // For each row:
    // row = GetRow(qk, r, SRAM)
    // exp_row = MatExp(row)
    // sum_val = Sum(exp_row)
    // norm_row = MatDiv(exp_row, sum_val)
    // Then concatenate all norm_rows vertically back into softmax_qk!
    Matrix *softmax_qk = nullptr;
    for (size_t r = 0; r < i + 1; ++r) {
      Matrix *row = matrix_memory_allocator.Allocate("row_" + std::to_string(r));
      gpu_sim.GetRow(qk, r, row, Position::kInSharedMemory);

      Matrix *exp_row = matrix_memory_allocator.Allocate("exp_row_" + std::to_string(r));
      gpu_sim.MatExp(row, exp_row);
      gpu_sim.ReleaseMatrix(row);

      Matrix *sum_val = matrix_memory_allocator.Allocate("sum_val_" + std::to_string(r));
      gpu_sim.Sum(exp_row, sum_val);

      Matrix *norm_row = matrix_memory_allocator.Allocate("norm_row_" + std::to_string(r));
      gpu_sim.MatDiv(exp_row, sum_val, norm_row);
      gpu_sim.ReleaseMatrix(exp_row);
      gpu_sim.ReleaseMatrix(sum_val);

      if (softmax_qk == nullptr) {
        softmax_qk = norm_row;
      } else {
        Matrix *new_softmax = matrix_memory_allocator.Allocate("softmax_accum_" + std::to_string(r));
        gpu_sim.Concat(softmax_qk, norm_row, new_softmax, 0, Position::kInSharedMemory);
        gpu_sim.ReleaseMatrix(softmax_qk);
        gpu_sim.ReleaseMatrix(norm_row);
        softmax_qk = new_softmax;
      }
    }
    gpu_sim.ReleaseMatrix(qk);

    // Now softmax_qk is (i+1, i+1) in SRAM.
    // v_sram is (i+1, 512) in SRAM.
    // MatMul(softmax_qk, v_sram) -> ans_sram (i+1, 512)
    Matrix *ans_sram = matrix_memory_allocator.Allocate("ans_sram_" + std::to_string(i));
    gpu_sim.MatMul(softmax_qk, v_sram, ans_sram);
    gpu_sim.ReleaseMatrix(softmax_qk);
    gpu_sim.ReleaseMatrix(v_sram);

    // Move ans_sram to HBM
    gpu_sim.MoveMatrixToGpuHbm(ans_sram);

    gpu_sim.Run(false, &matrix_memory_allocator);
    rater.CommitAnswer(*ans_sram);
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu
