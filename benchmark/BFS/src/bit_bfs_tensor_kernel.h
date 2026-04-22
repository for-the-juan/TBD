#ifndef BIT_BFS_TENSOR_KETNEL_H
#define BIT_BFS_TENSOR_KERNEL_H

#include "common.h"
#include "mma_utils.h"

__global__ void bit_spmv_tensor_kernel(const int nslices,
                                       const int mask_type_size,
                                       const int slice_size,
                                       const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                       const int *d_bit_matrix_row_id,
                                       const MASK_TYPE *d_bit_matrix_slice_mask,
                                       const MASK_TYPE *d_mask_x,
                                       MASK_TYPE *d_mask_y,
                                       int *d_nnzy,
                                       MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  if (global_warp_id < nslices)
  {
    int slice_idx = global_warp_id;
    int mask_x = d_mask_x[slice_idx];
    if (mask_x)
    {
      EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
      EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
      int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
      int idx = row_start + lane_id;
      for (int i = 0; i < loop_num; i++)
      {
        int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
        // round 1
        uint32_t fragB = threadID_in_group == 0 ? mask_x : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        uint32_t tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          }
        }
        // round 2
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x : 0;
        // Perform the MMA operation
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          }
        }
        // round 3
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x : 0;
        // Perform the MMA operation
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          }
        }
        // round 4
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x : 0;
        // Perform the MMA operation
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          }
        }
        idx += WARP_SIZE;
      }
    }
  }
}

__global__ void bit_spmv_tensor_kernel_v2_cc(const int nslices,
                                             const int mask_type_size,
                                             const int slice_size,
                                             const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                             const int *d_bit_matrix_row_id,
                                             const MASK_TYPE *d_bit_matrix_slice_mask,
                                             const MASK_TYPE *d_mask_x,
                                             MASK_TYPE *d_mask_y,
                                             int *d_nnzy,
                                             MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  int x = groupID;
  int y = threadID_in_group * 2;

  if (global_warp_id < nslices)
  {
    int slice_idx = global_warp_id;
    int mask_x = d_mask_x[slice_idx];
    if (mask_x)
    {
      EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
      EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
      int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
      int idx = row_start + lane_id;
      for (int i = 0; i < loop_num; i++)
      {
        int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        uint32_t fragB = threadID_in_group == 0 ? mask_x : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
        tmp_arr[0] = fragC[0];
        // round 2
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x : 0;
        // Perform the MMA operation
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
        tmp_arr[1] = fragC[0];
        // round 3
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x : 0;
        // Perform the MMA operation
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
        tmp_arr[2] = fragC[0];
        // round 4
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x : 0;
        // Perform the MMA operation
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
        tmp_arr[3] = fragC[0];
        if ((threadID_in_group == 0 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 1 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 2 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 3 && tmp_arr[threadID_in_group]))
        // if (tmp)
        {
          int pos = row_idx >> 5;
          MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
          MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        idx += WARP_SIZE;
      }
    }
  }
}

__global__ void bit_spmv_tensor_kernel_v2(const int nslices,
                                          const int mask_type_size,
                                          const int slice_size,
                                          const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                          const int *d_bit_matrix_row_id,
                                          const MASK_TYPE *d_bit_matrix_slice_mask,
                                          const MASK_TYPE *d_mask_x,
                                          MASK_TYPE *d_mask_y,
                                          int *d_nnzy,
                                          MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  if (global_warp_id < nslices)
  {
    int slice_idx = global_warp_id;
    int mask_x = d_mask_x[slice_idx];
    if (mask_x)
    {
      EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
      EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
      int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
      int idx = row_start + lane_id;
      for (int i = 0; i < loop_num; i++)
      {
        int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        uint32_t fragB = threadID_in_group == 0 ? mask_x : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        // round 2
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x : 0;
        // Perform the MMA operation
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        // round 3
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x : 0;
        // Perform the MMA operation
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        // round 4
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x : 0;
        // Perform the MMA operation
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if ((threadID_in_group == 0 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 1 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 2 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 3 && tmp_arr[threadID_in_group]))
        // if (tmp)
        {
          int pos = row_idx >> 5;
          MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
          MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        idx += WARP_SIZE;
      }
    }
  }
}

__global__ void bit_spmv_tensor_kernel_v2_not_unroll(const int nslices,
                                          const int mask_type_size,
                                          const int slice_size,
                                          const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                          const int *d_bit_matrix_row_id,
                                          const MASK_TYPE *d_bit_matrix_slice_mask,
                                          const MASK_TYPE *d_mask_x,
                                          MASK_TYPE *d_mask_y,
                                          int *d_nnzy,
                                          MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  if (global_warp_id < nslices)
  {
    int slice_idx = global_warp_id;
    int mask_x = d_mask_x[slice_idx];
    if (mask_x)
    {
      EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
      EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
      int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
      int idx = row_start + lane_id;
      for (int i = 0; i < loop_num; i++)
      {
        int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        uint32_t fragB;
        for (int round = 0; round < 4; round ++)
        {
          fragC[0] = 0;
          fragC[1] = 0;
          fragB = threadID_in_group == round ? mask_x : 0;
          mma_m8n8k128(fragC, fragA, fragB);
          tmp_arr[round] = fragC[0];
        }
        if ((threadID_in_group == 0 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 1 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 2 && tmp_arr[threadID_in_group]) ||
            (threadID_in_group == 3 && tmp_arr[threadID_in_group]))
        // if (tmp)
        {
          int pos = row_idx >> 5;
          MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
          MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        idx += WARP_SIZE;
      }
    }
  }
}


__global__ void bit_spmspv_tensor_kernel(const int slice_size,
                                         const int mask_type_size,
                                         const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                         const int *d_bit_matrix_row_id,
                                         const MASK_TYPE *d_bit_matrix_slice_mask,
                                         const MASK_TYPE *d_mask_x,
                                         const int *d_colidx_x,
                                         const int *d_nnzx,
                                         MASK_TYPE *d_mask_y,
                                         int *d_colidx_y,
                                         int *d_nnzy,
                                         MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < (*d_nnzx))
  {
    int slice_idx = d_colidx_x[global_warp_id]; // x_col / SLICE_SIZE;
    EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
    EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
    int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
    int idx = row_start + lane_id;
    int mask_x = d_mask_x[slice_idx];
    for (int i = 0; i < loop_num; i++)
    {
      int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
      // round 1
      uint32_t fragB = threadID_in_group == 0 ? mask_x : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      uint32_t tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
        if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          if (old_mask_y == 0)
          {
            int pos = atomicAdd(d_nnzy, 1);
            d_colidx_y[pos] = row_idx / mask_type_size;
          }
        }
      }
      // round 2
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
        if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          if (old_mask_y == 0)
          {
            int pos = atomicAdd(d_nnzy, 1);
            d_colidx_y[pos] = row_idx / mask_type_size;
          }
        }
      }
      // round 3
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
        if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          if (old_mask_y == 0)
          {
            int pos = atomicAdd(d_nnzy, 1);
            d_colidx_y[pos] = row_idx / mask_type_size;
          }
        }
      }
      // round 4
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
        if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
          if (old_mask_y == 0)
          {
            int pos = atomicAdd(d_nnzy, 1);
            d_colidx_y[pos] = row_idx / mask_type_size;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void bit_spmspv_tensor_kernel_v2(const int slice_size,
                                            const int mask_type_size,
                                            const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                            const int *d_bit_matrix_row_id,
                                            const MASK_TYPE *d_bit_matrix_slice_mask,
                                            const MASK_TYPE *d_mask_x,
                                            const int *d_colidx_x,
                                            const int *d_nnzx,
                                            MASK_TYPE *d_mask_y,
                                            int *d_colidx_y,
                                            int *d_nnzy,
                                            MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < (*d_nnzx))
  {
    int slice_idx = d_colidx_x[global_warp_id]; // x_col / SLICE_SIZE;
    EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
    EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
    int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[slice_idx];
    int idx = row_start + lane_id;
    for (int i = 0; i < loop_num; i++)
    {
      int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
      // round 1
      uint32_t fragB = threadID_in_group == 0 ? mask_x : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      uint32_t tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_nnzy, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 2
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_nnzy, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_nnzy, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_nnzy, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void bit_spmspv_tensor_kernel_v3_cc(const int slice_size,
                                            const int mask_type_size,
                                            const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                            const int *d_bit_matrix_row_id,
                                            const MASK_TYPE *d_bit_matrix_slice_mask,
                                            const MASK_TYPE *d_mask_x,
                                            const int *d_colidx_x,
                                            const int *d_nnzx,
                                            MASK_TYPE *d_mask_y,
                                            int *d_colidx_y,
                                            int *d_nnzy,
                                            MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  int x = groupID;
  int y = threadID_in_group * 2;

  uint32_t tmp_arr[4] = {0, 0, 0, 0};
  if (global_warp_id < (*d_nnzx))
  {
    int slice_idx = d_colidx_x[global_warp_id]; // x_col / SLICE_SIZE;
    EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
    EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
    int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[slice_idx];
    int idx = row_start + lane_id;
    for (int i = 0; i < loop_num; i++)
    {
      int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
      // round 1
      uint32_t fragB = threadID_in_group == 0 ? mask_x : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
      // tmp = threadID_in_group == 0 ? fragC[0];
      tmp_arr[0] = fragC[0];
      // round 2
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x : 0;
      // Perform the MMA operation
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
      tmp_arr[1] = fragC[0];
      // round 3
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x : 0;
      // Perform the MMA operation
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
      tmp_arr[2] = fragC[0];
      // round 4
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x : 0;
      // Perform the MMA operation
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
      tmp_arr[3] = fragC[0];

      if ((threadID_in_group == 0 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 1 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 2 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 3 && tmp_arr[threadID_in_group]))
      {
        int pos = row_idx >> 5;
        MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_nnzy, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void bit_spmspv_tensor_kernel_v3(const int slice_size,
                                            const int mask_type_size,
                                            const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                            const int *d_bit_matrix_row_id,
                                            const MASK_TYPE *d_bit_matrix_slice_mask,
                                            const MASK_TYPE *d_mask_x,
                                            const int *d_colidx_x,
                                            const int *d_nnzx,
                                            MASK_TYPE *d_mask_y,
                                            int *d_colidx_y,
                                            int *d_nnzy,
                                            MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  uint32_t tmp_arr[4] = {0, 0, 0, 0};
  if (global_warp_id < (*d_nnzx))
  {
    int slice_idx = d_colidx_x[global_warp_id]; // x_col / SLICE_SIZE;
    EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
    EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
    int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[slice_idx];
    int idx = row_start + lane_id;
    for (int i = 0; i < loop_num; i++)
    {
      int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
      // round 1
      uint32_t fragB = threadID_in_group == 0 ? mask_x : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp = threadID_in_group == 0 ? fragC[0];
      tmp_arr[0] = fragC[0];
      // round 2
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      // round 3
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      // round 4
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x : 0;
      // Perform the MMA operation
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      // volatile uint32_t tmp = tmp_arr[threadID_in_group];
      // uint32_t tmp;
      // if (threadID_in_group == 0)
      //   tmp = tmp_arr[0];
      // if (threadID_in_group == 1)
      //   tmp = tmp_arr[1];
      // if (threadID_in_group == 2)
      //   tmp = tmp_arr[2];
      // if (threadID_in_group == 3)
      //   tmp = tmp_arr[3];

      // tmp = tmp_arr[threadID_in_group];

      if ((threadID_in_group == 0 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 1 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 2 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 3 && tmp_arr[threadID_in_group]))
      // if (tmp)
      {
        int pos = row_idx >> 5;
        MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_nnzy, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}


__global__ void bit_spmspv_tensor_kernel_v3_not_unroll(const int slice_size,
                                            const int mask_type_size,
                                            const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                            const int *d_bit_matrix_row_id,
                                            const MASK_TYPE *d_bit_matrix_slice_mask,
                                            const MASK_TYPE *d_mask_x,
                                            const int *d_colidx_x,
                                            const int *d_nnzx,
                                            MASK_TYPE *d_mask_y,
                                            int *d_colidx_y,
                                            int *d_nnzy,
                                            MASK_TYPE *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  uint32_t tmp_arr[4] = {0, 0, 0, 0};
  if (global_warp_id < (*d_nnzx))
  {
    int slice_idx = d_colidx_x[global_warp_id]; // x_col / SLICE_SIZE;
    EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
    EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];
    int loop_num = (row_end - row_start + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[slice_idx];
    int idx = row_start + lane_id;
    for (int i = 0; i < loop_num; i++)
    {
      int row_idx = idx < row_end ? d_bit_matrix_row_id[idx] : 0;
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < row_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t fragB;

      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
      if ((threadID_in_group == 0 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 1 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 2 && tmp_arr[threadID_in_group]) ||
          (threadID_in_group == 3 && tmp_arr[threadID_in_group]))
      // if (tmp)
      {
        int pos = row_idx >> 5;
        MASK_TYPE shift_mask = ((MASK_TYPE)1) << (31 - (row_idx % 32));
        MASK_TYPE old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          MASK_TYPE old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_nnzy, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}


#endif
