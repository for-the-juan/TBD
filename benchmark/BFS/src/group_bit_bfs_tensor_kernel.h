#ifndef GROUP_BIT_BFS_TENSOR_KERNEL_H
#define GROUP_BIT_BFS_TENSOR_KERNEL_H

#include "common.h"
#include "sparse_matrix.h"
#include "mma_utils.h"


__global__ void group_bit_spmv_gpu_tensor_kernel_block8_unsorted(const int ncolumns,
                                                                 const int nslices,
                                                                 const int ngroups,
                                                                 const int x_type_size,
                                                                 const int slice_size,
                                                                 const int *d_bit_matrix_row_id,
                                                                 const unsigned int *d_bit_matrix_slice_mask,
                                                                 const int *d_bit_matrix_reordered_slice_idx,
                                                                 const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                 const int slice_per_group,
                                                                 const unsigned int *d_mask_x,
                                                                 unsigned int *d_mask_y,
                                                                 int *d_nnzy,
                                                                 unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  if (global_warp_id < ngroups)
  {
    unsigned int mask_x = d_mask_x[global_warp_id];
    if (mask_x)
    {
      int group_idx = global_warp_id;
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
      EDGE_TYPE group_length = group_end - group_start;
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      // const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        uint32_t tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 2
        row_idx = local_row_id.x;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.x;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.x;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void group_bit_spmv_gpu_tensor_kernel_block8_unsorted_v2(const int ncolumns,
                                                                    const int nslices,
                                                                    const int ngroups,
                                                                    const int x_type_size,
                                                                    const int slice_size,
                                                                    const int *d_bit_matrix_row_id,
                                                                    const unsigned int *d_bit_matrix_slice_mask,
                                                                    const int *d_bit_matrix_reordered_slice_idx,
                                                                    const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                    const int slice_per_group,
                                                                    const unsigned int *d_mask_x,
                                                                    unsigned int *d_mask_y,
                                                                    int *d_nnzy,
                                                                    unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < ngroups)
  {
    unsigned int mask_x = d_mask_x[global_warp_id];
    if (mask_x)
    {
      int group_idx = global_warp_id;
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
      EDGE_TYPE group_length = group_end - group_start;
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        uint32_t tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void group_bit_spmv_gpu_tensor_kernel_block8_unsorted_v3_cc(const int ncolumns,
                                                                    const int nslices,
                                                                    const int ngroups,
                                                                    const int x_type_size,
                                                                    const int slice_size,
                                                                    const int *d_bit_matrix_row_id,
                                                                    const unsigned int *d_bit_matrix_slice_mask,
                                                                    const int *d_bit_matrix_reordered_slice_idx,
                                                                    const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                    const int slice_per_group,
                                                                    const unsigned int *d_mask_x,
                                                                    unsigned int *d_mask_y,
                                                                    int *d_nnzy,
                                                                    unsigned int *d_mask_res,
                                                                           int *cnt)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  int x = groupID;
  int y = threadID_in_group * 2;
  if (global_warp_id < ngroups)
  {
    unsigned int mask_x = d_mask_x[global_warp_id];
    if (mask_x)
    {
      int group_idx = global_warp_id;
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
      EDGE_TYPE group_length = group_end - group_start;
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];

        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }

        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void group_bit_spmv_gpu_tensor_kernel_block8_unsorted_v3(const int ncolumns,
                                                                    const int nslices,
                                                                    const int ngroups,
                                                                    const int x_type_size,
                                                                    const int slice_size,
                                                                    const int *d_bit_matrix_row_id,
                                                                    const unsigned int *d_bit_matrix_slice_mask,
                                                                    const int *d_bit_matrix_reordered_slice_idx,
                                                                    const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                    const int slice_per_group,
                                                                    const unsigned int *d_mask_x,
                                                                    unsigned int *d_mask_y,
                                                                    int *d_nnzy,
                                                                    unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < ngroups)
  {
    unsigned int mask_x = d_mask_x[global_warp_id];
    if (mask_x)
    {
      int group_idx = global_warp_id;
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
      EDGE_TYPE group_length = group_end - group_start;
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];

        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }

        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void group_bit_spmv_gpu_tensor_kernel_block8_unsorted_v3_not_unroll(const int ncolumns,
                                                                    const int nslices,
                                                                    const int ngroups,
                                                                    const int x_type_size,
                                                                    const int slice_size,
                                                                    const int *d_bit_matrix_row_id,
                                                                    const unsigned int *d_bit_matrix_slice_mask,
                                                                    const int *d_bit_matrix_reordered_slice_idx,
                                                                    const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                    const int slice_per_group,
                                                                    const unsigned int *d_mask_x,
                                                                    unsigned int *d_mask_y,
                                                                    int *d_nnzy,
                                                                    unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < ngroups)
  {
    unsigned int mask_x = d_mask_x[global_warp_id];
    if (mask_x)
    {
      int group_idx = global_warp_id;
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
      EDGE_TYPE group_length = group_end - group_start;
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        uint32_t fragB;
        // round 1
        int row_idx = local_row_id.x;
      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }

        // round 2
        row_idx = local_row_id.y;
      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.z;
      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.w;
      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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


__global__ void balanced_group_bit_spmv_tensor_kernel_block8(const int ncolumns,
                                                             const int nslices,
                                                             const int ngroups,
                                                             const int x_type_size,
                                                             const int slice_size,
                                                             const int *d_bit_matrix_row_id,
                                                             const unsigned int *d_bit_matrix_slice_mask,
                                                             const int *d_bit_matrix_reordered_slice_idx,
                                                             const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                             const int *d_bit_matrix_group_idx,
                                                             const int slice_per_group,
                                                             const unsigned int *d_mask_x,
                                                             unsigned int *d_mask_y,
                                                             int *d_nnzy,
                                                             unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < ngroups)
  {
    int group_idx = d_bit_matrix_group_idx[global_warp_id];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[global_warp_id];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[global_warp_id + 1];
      EDGE_TYPE group_length = group_end - group_start;
      const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;

        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        uint32_t tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 0 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 2
        row_idx = local_row_id.x;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 1 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.x;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 2 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.x;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp = fragC[0];
        if (threadID_in_group == 3 && tmp)
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void balanced_group_bit_spmv_tensor_kernel_block8_v2_cc(const int ncolumns,
                                                                const int nslices,
                                                                const int ngroups,
                                                                const int x_type_size,
                                                                const int slice_size,
                                                                const int *d_bit_matrix_row_id,
                                                                const unsigned int *d_bit_matrix_slice_mask,
                                                                const int *d_bit_matrix_reordered_slice_idx,
                                                                const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                const int *d_bit_matrix_group_idx,
                                                                const int slice_per_group,
                                                                const unsigned int *d_mask_x,
                                                                unsigned int *d_mask_y,
                                                                int *d_nnzy,
                                                                unsigned int *d_mask_res,
                                                                           int *cnt)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  int x = groupID;
  int y = threadID_in_group * 2;

  if (global_warp_id < ngroups)
  {
    int group_idx = d_bit_matrix_group_idx[global_warp_id];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[global_warp_id];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[global_warp_id + 1];
      EDGE_TYPE group_length = group_end - group_start;
      const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];

        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }

        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void balanced_group_bit_spmv_tensor_kernel_block8_v2(const int ncolumns,
                                                                const int nslices,
                                                                const int ngroups,
                                                                const int x_type_size,
                                                                const int slice_size,
                                                                const int *d_bit_matrix_row_id,
                                                                const unsigned int *d_bit_matrix_slice_mask,
                                                                const int *d_bit_matrix_reordered_slice_idx,
                                                                const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                const int *d_bit_matrix_group_idx,
                                                                const int slice_per_group,
                                                                const unsigned int *d_mask_x,
                                                                unsigned int *d_mask_y,
                                                                int *d_nnzy,
                                                                unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < ngroups)
  {
    int group_idx = d_bit_matrix_group_idx[global_warp_id];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[global_warp_id];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[global_warp_id + 1];
      EDGE_TYPE group_length = group_end - group_start;
      const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];

        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }

        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.z;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.w;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void balanced_group_bit_spmv_tensor_kernel_block8_v2_not_unroll(const int ncolumns,
                                                                const int nslices,
                                                                const int ngroups,
                                                                const int x_type_size,
                                                                const int slice_size,
                                                                const int *d_bit_matrix_row_id,
                                                                const unsigned int *d_bit_matrix_slice_mask,
                                                                const int *d_bit_matrix_reordered_slice_idx,
                                                                const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                const int *d_bit_matrix_group_idx,
                                                                const int slice_per_group,
                                                                const unsigned int *d_mask_x,
                                                                unsigned int *d_mask_y,
                                                                int *d_nnzy,
                                                                unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < ngroups)
  {
    int group_idx = d_bit_matrix_group_idx[global_warp_id];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[global_warp_id];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[global_warp_id + 1];
      EDGE_TYPE group_length = group_end - group_start;
      const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int4 local_row_id;
        if (idx < group_end)
        {
          const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int4[0];
        }
        else
        {
          local_row_id = int4{-1, -1, -1, -1};
        }

        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        uint32_t fragB;
        // round 1
        int row_idx = local_row_id.x;
        for (int round = 0; round < 4; round ++)
        {
          fragC[0] = 0;
          fragC[1] = 0;
          fragB = threadID_in_group == round ? mask_x & 0xFF000000 : 0;
          mma_m8n8k128(fragC, fragA, fragB);
          tmp_arr[round] = fragC[0];
        }

        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }

        // round 2
        row_idx = local_row_id.y;
        for (int round = 0; round < 4; round ++)
        {
          fragC[0] = 0;
          fragC[1] = 0;
          fragB = threadID_in_group == round ? mask_x & 0x00FF0000 : 0;
          mma_m8n8k128(fragC, fragA, fragB);
          tmp_arr[round] = fragC[0];
        }
        
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 3
        row_idx = local_row_id.z;
        for (int round = 0; round < 4; round ++)
        {
          fragC[0] = 0;
          fragC[1] = 0;
          fragB = threadID_in_group == round ? mask_x & 0x0000FF00 : 0;
          mma_m8n8k128(fragC, fragA, fragB);
          tmp_arr[round] = fragC[0];
        }
        
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 4
        row_idx = local_row_id.w;
        for (int round = 0; round < 4; round ++)
        {
          fragC[0] = 0;
          fragC[1] = 0;
          fragB = threadID_in_group == round ? mask_x & 0x000000FF : 0;
          mma_m8n8k128(fragC, fragA, fragB);
          tmp_arr[round] = fragC[0];
        }
        
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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


__global__ void group_bit_spmspv_tensor_kernel_block8_unsorted(const int ncolumns,
                                                               const int nslices,
                                                               const int ngroups,
                                                               const int x_type_size,
                                                               const int slice_size,
                                                               const int *d_bit_matrix_row_id,
                                                               const unsigned int *d_bit_matrix_slice_mask,
                                                               const int *d_bit_matrix_reordered_slice_idx,
                                                               const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                               const int slice_per_group,
                                                               const unsigned int *d_mask_x,
                                                               const int *d_colidx_x,
                                                               const int *d_nnzx,
                                                               unsigned int *d_mask_y,
                                                               int *d_colidx_y,
                                                               int *d_nnzy,
                                                               unsigned int *d_mask_res,
                                                               int *d_seg_nnz_x,
                                                               int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < (*d_seg_nnz_x))
  {
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;

      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      uint32_t tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 2
      row_idx = local_row_id.x;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.x;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.x;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void group_bit_spmspv_tensor_kernel_block8_unsorted_v2_cc(const int ncolumns,
                                                                  const int nslices,
                                                                  const int ngroups,
                                                                  const int x_type_size,
                                                                  const int slice_size,
                                                                  const int *d_bit_matrix_row_id,
                                                                  const unsigned int *d_bit_matrix_slice_mask,
                                                                  const int *d_bit_matrix_reordered_slice_idx,
                                                                  const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                  const int slice_per_group,
                                                                  const unsigned int *d_mask_x,
                                                                  const int *d_colidx_x,
                                                                  const int *d_nnzx,
                                                                  unsigned int *d_mask_y,
                                                                  int *d_colidx_y,
                                                                  int *d_nnzy,
                                                                  unsigned int *d_mask_res,
                                                                  int *d_seg_nnz_x,
                                                                  int *d_seg_nnz_y,
                                                                           int *cnt)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  int x = groupID;
  int y = threadID_in_group * 2;

  if (global_warp_id < (*d_seg_nnz_x))
  {
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];


      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }

      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];

      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];

      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void group_bit_spmspv_tensor_kernel_block8_unsorted_v2(const int ncolumns,
                                                                  const int nslices,
                                                                  const int ngroups,
                                                                  const int x_type_size,
                                                                  const int slice_size,
                                                                  const int *d_bit_matrix_row_id,
                                                                  const unsigned int *d_bit_matrix_slice_mask,
                                                                  const int *d_bit_matrix_reordered_slice_idx,
                                                                  const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                  const int slice_per_group,
                                                                  const unsigned int *d_mask_x,
                                                                  const int *d_colidx_x,
                                                                  const int *d_nnzx,
                                                                  unsigned int *d_mask_y,
                                                                  int *d_colidx_y,
                                                                  int *d_nnzy,
                                                                  unsigned int *d_mask_res,
                                                                  int *d_seg_nnz_x,
                                                                  int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < (*d_seg_nnz_x))
  {
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];


      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }

      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];

      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];

      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void group_bit_spmspv_tensor_kernel_block8_unsorted_v2_not_unroll(const int ncolumns,
                                                                  const int nslices,
                                                                  const int ngroups,
                                                                  const int x_type_size,
                                                                  const int slice_size,
                                                                  const int *d_bit_matrix_row_id,
                                                                  const unsigned int *d_bit_matrix_slice_mask,
                                                                  const int *d_bit_matrix_reordered_slice_idx,
                                                                  const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                  const int slice_per_group,
                                                                  const unsigned int *d_mask_x,
                                                                  const int *d_colidx_x,
                                                                  const int *d_nnzx,
                                                                  unsigned int *d_mask_y,
                                                                  int *d_colidx_y,
                                                                  int *d_nnzy,
                                                                  unsigned int *d_mask_res,
                                                                  int *d_seg_nnz_x,
                                                                  int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < (*d_seg_nnz_x))
  {
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      uint32_t fragB;

      // round 1
      int row_idx = local_row_id.x;
      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }

      // round 2
      row_idx = local_row_id.y;
        for (int round = 0; round < 4; round ++)
        {
          fragC[0] = 0;
          fragC[1] = 0;
          fragB = threadID_in_group == round ? mask_x & 0x00FF0000 : 0;
          mma_m8n8k128(fragC, fragA, fragB);
          tmp_arr[round] = fragC[0];
        }

      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.z;
        for (int round = 0; round < 4; round ++)
        {
          fragC[0] = 0;
          fragC[1] = 0;
          fragB = threadID_in_group == round ? mask_x & 0x0000FF00 : 0;
          mma_m8n8k128(fragC, fragA, fragB);
          tmp_arr[round] = fragC[0];
        }
      

      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.w;
        for (int round = 0; round < 4; round ++)
        {
          fragC[0] = 0;
          fragC[1] = 0;
          fragB = threadID_in_group == round ? mask_x & 0x000000FF : 0;
          mma_m8n8k128(fragC, fragA, fragB);
          tmp_arr[round] = fragC[0];
        }

      
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}


__global__ void group_bit_spmspv_tensor_kernel_block8_unsorted_v3(const int ncolumns,
                                                                  const int nslices,
                                                                  const int ngroups,
                                                                  const int x_type_size,
                                                                  const int slice_size,
                                                                  const int *d_bit_matrix_row_id,
                                                                  const unsigned int *d_bit_matrix_slice_mask,
                                                                  const int *d_bit_matrix_reordered_slice_idx,
                                                                  const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                  const int slice_per_group,
                                                                  const unsigned int *d_mask_x,
                                                                  const int *d_colidx_x,
                                                                  const int *d_nnzx,
                                                                  unsigned int *d_mask_y,
                                                                  int *d_colidx_y,
                                                                  int *d_nnzy,
                                                                  unsigned int *d_mask_res,
                                                                  int *d_seg_nnz_x,
                                                                  int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < (*d_seg_nnz_x))
  {
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      // uint32_t tmp_arr[4];
      uint32_t tmp;
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[0] = fragC[0];
      tmp = threadID_in_group == 0 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[1] = fragC[0];
      tmp = threadID_in_group == 1 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[2] = fragC[0];
      tmp = threadID_in_group == 2 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[3] = fragC[0];
      tmp = threadID_in_group == 3? fragC[0] : 0;


      // if (threadID_in_group == 0 && tmp_arr[0] ||
      //     threadID_in_group == 1 && tmp_arr[1] ||
      //     threadID_in_group == 2 && tmp_arr[2] ||
      //     threadID_in_group == 3 && tmp_arr[3])
      if (tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }

      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[0] = fragC[0];
      tmp = threadID_in_group == 0 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[1] = fragC[0];
      tmp = threadID_in_group == 1 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[2] = fragC[0];
      tmp = threadID_in_group == 2 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[3] = fragC[0];
      tmp = threadID_in_group == 3 ? fragC[0] : 0;

      // if (threadID_in_group == 0 && tmp_arr[0] ||
      //     threadID_in_group == 1 && tmp_arr[1] ||
      //     threadID_in_group == 2 && tmp_arr[2] ||
      //     threadID_in_group == 3 && tmp_arr[3])
      if (tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[0] = fragC[0];
      tmp = threadID_in_group == 0 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[1] = fragC[0];
      tmp = threadID_in_group == 1 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[2] = fragC[0];
      tmp = threadID_in_group == 2 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[3] = fragC[0];
      tmp = threadID_in_group == 3 ? fragC[0] : 0;

      // if (threadID_in_group == 0 && tmp_arr[0] ||
      //     threadID_in_group == 1 && tmp_arr[1] ||
      //     threadID_in_group == 2 && tmp_arr[2] ||
      //     threadID_in_group == 3 && tmp_arr[3])
      if (tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[0] = fragC[0];
      tmp = threadID_in_group == 0 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[1] = fragC[0];
      tmp = threadID_in_group == 1 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[2] = fragC[0];
      tmp = threadID_in_group == 2 ? fragC[0] : 0;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      // tmp_arr[3] = fragC[0];
      tmp = threadID_in_group == 3 ? fragC[0] : 0;
      // if (threadID_in_group == 0 && tmp_arr[0] ||
      //     threadID_in_group == 1 && tmp_arr[1] ||
      //     threadID_in_group == 2 && tmp_arr[2] ||
      //     threadID_in_group == 3 && tmp_arr[3])
      if (tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void balanced_group_bit_spmspv_tensor_kernel_block8_unsorted(const int ncolumns,
                                                                        const int nslices,
                                                                        const int ngroups,
                                                                        const int total_groups,
                                                                        const int x_type_size,
                                                                        const int slice_size,
                                                                        const int *d_bit_matrix_row_id,
                                                                        const unsigned int *d_bit_matrix_slice_mask,
                                                                        const int *d_bit_matrix_reordered_slice_idx,
                                                                        const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                        const int *d_long_group_idx,
                                                                        const int *d_long_group_id,
                                                                        const int slice_per_group,
                                                                        const unsigned int *d_mask_x,
                                                                        const int *d_colidx_x,
                                                                        const int *d_nnzx,
                                                                        unsigned int *d_mask_y,
                                                                        int *d_colidx_y,
                                                                        int *d_nnzy,
                                                                        unsigned int *d_mask_res,
                                                                        int *d_seg_nnz_x,
                                                                        int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < total_groups)
  {
    int group_id = d_long_group_id[global_warp_id];
    int group_idx = d_long_group_idx[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;

      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      uint32_t tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 0 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 2
      row_idx = local_row_id.x;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 1 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.x;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 2 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.x;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp = fragC[0];
      if (threadID_in_group == 3 && tmp)
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void balanced_group_bit_spmspv_tensor_kernel_block8_unsorted_v2_cc (const int ncolumns,
                                                                           const int nslices,
                                                                           const int ngroups,
                                                                           const int total_groups,
                                                                           const int x_type_size,
                                                                           const int slice_size,
                                                                           const int *d_bit_matrix_row_id,
                                                                           const unsigned int *d_bit_matrix_slice_mask,
                                                                           const int *d_bit_matrix_reordered_slice_idx,
                                                                           const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                           const int *d_long_group_idx,
                                                                           const int *d_long_group_id,
                                                                           const int slice_per_group,
                                                                           const unsigned int *d_mask_x,
                                                                           const int *d_colidx_x,
                                                                           const int *d_nnzx,
                                                                           unsigned int *d_mask_y,
                                                                           int *d_colidx_y,
                                                                           int *d_nnzy,
                                                                           unsigned int *d_mask_res,
                                                                           int *d_seg_nnz_x,
                                                                           int *d_seg_nnz_y,
                                                                           int *cnt)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  int x = groupID;
  int y = threadID_in_group * 2;

  if (global_warp_id < total_groups)
  {
    int group_id = d_long_group_id[global_warp_id];
    int group_idx = d_long_group_idx[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];

      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }

      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void balanced_group_bit_spmspv_tensor_kernel_block8_unsorted_v2(const int ncolumns,
                                                                           const int nslices,
                                                                           const int ngroups,
                                                                           const int total_groups,
                                                                           const int x_type_size,
                                                                           const int slice_size,
                                                                           const int *d_bit_matrix_row_id,
                                                                           const unsigned int *d_bit_matrix_slice_mask,
                                                                           const int *d_bit_matrix_reordered_slice_idx,
                                                                           const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                           const int *d_long_group_idx,
                                                                           const int *d_long_group_id,
                                                                           const int slice_per_group,
                                                                           const unsigned int *d_mask_x,
                                                                           const int *d_colidx_x,
                                                                           const int *d_nnzx,
                                                                           unsigned int *d_mask_y,
                                                                           int *d_colidx_y,
                                                                           int *d_nnzy,
                                                                           unsigned int *d_mask_res,
                                                                           int *d_seg_nnz_x,
                                                                           int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < total_groups)
  {
    int group_id = d_long_group_id[global_warp_id];
    int group_idx = d_long_group_idx[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFF000000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];

      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }

      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x00FF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.z;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FF00 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.w;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x000000FF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void balanced_group_bit_spmspv_tensor_kernel_block8_unsorted_v2_not_unroll(const int ncolumns,
                                                                           const int nslices,
                                                                           const int ngroups,
                                                                           const int total_groups,
                                                                           const int x_type_size,
                                                                           const int slice_size,
                                                                           const int *d_bit_matrix_row_id,
                                                                           const unsigned int *d_bit_matrix_slice_mask,
                                                                           const int *d_bit_matrix_reordered_slice_idx,
                                                                           const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                           const int *d_long_group_idx,
                                                                           const int *d_long_group_id,
                                                                           const int slice_per_group,
                                                                           const unsigned int *d_mask_x,
                                                                           const int *d_colidx_x,
                                                                           const int *d_nnzx,
                                                                           unsigned int *d_mask_y,
                                                                           int *d_colidx_y,
                                                                           int *d_nnzy,
                                                                           unsigned int *d_mask_res,
                                                                           int *d_seg_nnz_x,
                                                                           int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < total_groups)
  {
    int group_id = d_long_group_id[global_warp_id];
    int group_idx = d_long_group_idx[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int4 local_row_id;
      if (idx < group_end)
      {
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int4[0];
      }
      else
      {
        local_row_id = int4{-1, -1, -1, -1};
      }

      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB;
      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0xFF000000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }

      // round 2
      row_idx = local_row_id.y;
      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0x00FF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 3
      row_idx = local_row_id.z;

      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0x0000FF00 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 4
      row_idx = local_row_id.w;
      for (int round = 0; round < 4; round ++)
      {
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == round ? mask_x & 0x000000FF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[round] = fragC[0];
      }
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void group_bit_spmv_gpu_tensor_kernel_block16_unsorted_v3_cc(const int ncolumns,
                                                                     const int nslices,
                                                                     const int ngroups,
                                                                     const int x_type_size,
                                                                     const int slice_size,
                                                                     const int *d_bit_matrix_row_id,
                                                                     const unsigned int *d_bit_matrix_slice_mask,
                                                                     const int *d_bit_matrix_reordered_slice_idx,
                                                                     const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                     const int slice_per_group,
                                                                     const unsigned int *d_mask_x,
                                                                     unsigned int *d_mask_y,
                                                                     int *d_nnzy,
                                                                     unsigned int *d_mask_res,
                                                                           int *cnt)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  int x = groupID;
  int y = threadID_in_group * 2;
  if (global_warp_id < ngroups)
  {
    unsigned int mask_x = d_mask_x[global_warp_id];
    if (mask_x)
    {
      int group_idx = global_warp_id;
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
      EDGE_TYPE group_length = group_end - group_start;
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int2 local_row_id;
        if (idx < group_end)
        {
          const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int2[0];
        }
        else
        {
          local_row_id = int2{-1, -1};
        }
        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFFFF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFFFF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFFFF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFFFF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FFFF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FFFF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FFFF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FFFF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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


__global__ void group_bit_spmv_gpu_tensor_kernel_block16_unsorted_v3(const int ncolumns,
                                                                     const int nslices,
                                                                     const int ngroups,
                                                                     const int x_type_size,
                                                                     const int slice_size,
                                                                     const int *d_bit_matrix_row_id,
                                                                     const unsigned int *d_bit_matrix_slice_mask,
                                                                     const int *d_bit_matrix_reordered_slice_idx,
                                                                     const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                     const int slice_per_group,
                                                                     const unsigned int *d_mask_x,
                                                                     unsigned int *d_mask_y,
                                                                     int *d_nnzy,
                                                                     unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < ngroups)
  {
    unsigned int mask_x = d_mask_x[global_warp_id];
    if (mask_x)
    {
      int group_idx = global_warp_id;
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
      EDGE_TYPE group_length = group_end - group_start;
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int2 local_row_id;
        if (idx < group_end)
        {
          const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int2[0];
        }
        else
        {
          local_row_id = int2{-1, -1};
        }
        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFFFF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFFFF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFFFF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFFFF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FFFF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FFFF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FFFF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FFFF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void balanced_group_bit_spmv_tensor_kernel_block16_v2_cc(const int ncolumns,
                                                                 const int nslices,
                                                                 const int ngroups,
                                                                 const int x_type_size,
                                                                 const int slice_size,
                                                                 const int *d_bit_matrix_row_id,
                                                                 const unsigned int *d_bit_matrix_slice_mask,
                                                                 const int *d_bit_matrix_reordered_slice_idx,
                                                                 const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                 const int *d_bit_matrix_group_idx,
                                                                 const int slice_per_group,
                                                                 const unsigned int *d_mask_x,
                                                                 unsigned int *d_mask_y,
                                                                 int *d_nnzy,
                                                                 unsigned int *d_mask_res,
                                                                           int *cnt)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  int x = groupID;
  int y = threadID_in_group * 2;
  if (global_warp_id < ngroups)
  {
    int group_idx = d_bit_matrix_group_idx[global_warp_id];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[global_warp_id];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[global_warp_id + 1];
      EDGE_TYPE group_length = group_end - group_start;
      const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int2 local_row_id;
        if (idx < group_end)
        {
          const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int2[0];
        }
        else
        {
          local_row_id = int2{-1, -1};
        }
        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFFFF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFFFF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFFFF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFFFF0000 : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FFFF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FFFF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FFFF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FFFF : 0;
        // mma_m8n8k128(fragC, fragA, fragB);
        bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void balanced_group_bit_spmv_tensor_kernel_block16_v2(const int ncolumns,
                                                                 const int nslices,
                                                                 const int ngroups,
                                                                 const int x_type_size,
                                                                 const int slice_size,
                                                                 const int *d_bit_matrix_row_id,
                                                                 const unsigned int *d_bit_matrix_slice_mask,
                                                                 const int *d_bit_matrix_reordered_slice_idx,
                                                                 const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                 const int *d_bit_matrix_group_idx,
                                                                 const int slice_per_group,
                                                                 const unsigned int *d_mask_x,
                                                                 unsigned int *d_mask_y,
                                                                 int *d_nnzy,
                                                                 unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < ngroups)
  {
    int group_idx = d_bit_matrix_group_idx[global_warp_id];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      EDGE_TYPE group_start = d_bit_matrix_group_size_offset[global_warp_id];
      EDGE_TYPE group_end = d_bit_matrix_group_size_offset[global_warp_id + 1];
      EDGE_TYPE group_length = group_end - group_start;
      const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
      EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
      EDGE_TYPE idx = group_start + lane_id;
      for (EDGE_TYPE i = 0; i < loop_num; i++)
      {
        int2 local_row_id;
        if (idx < group_end)
        {
          const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
          local_row_id = local_row_id_int2[0];
        }
        else
        {
          local_row_id = int2{-1, -1};
        }
        uint32_t fragC[2] = {0, 0};
        uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
        uint32_t tmp_arr[4];
        // round 1
        int row_idx = local_row_id.x;
        uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFFFF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0xFFFF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0xFFFF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0xFFFF0000 : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
          if ((old_mask_res & shift_mask) == 0)
          {
            atomicAdd(d_nnzy, 1);
            atomicOr(&d_mask_y[pos], shift_mask);
          }
        }
        // round 2
        row_idx = local_row_id.y;
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 0 ? mask_x & 0x0000FFFF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[0] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 1 ? mask_x & 0x0000FFFF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[1] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 2 ? mask_x & 0x0000FFFF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[2] = fragC[0];
        fragC[0] = 0;
        fragC[1] = 0;
        fragB = threadID_in_group == 3 ? mask_x & 0x0000FFFF : 0;
        mma_m8n8k128(fragC, fragA, fragB);
        tmp_arr[3] = fragC[0];
        if (threadID_in_group == 0 && tmp_arr[0] ||
            threadID_in_group == 1 && tmp_arr[1] ||
            threadID_in_group == 2 && tmp_arr[2] ||
            threadID_in_group == 3 && tmp_arr[3])
        {
          int pos = row_idx >> 5;
          unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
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

__global__ void group_bit_spmspv_tensor_kernel_block16_unsorted_v2_cc(const int ncolumns,
                                                                   const int nslices,
                                                                   const int ngroups,
                                                                   const int x_type_size,
                                                                   const int slice_size,
                                                                   const int *d_bit_matrix_row_id,
                                                                   const unsigned int *d_bit_matrix_slice_mask,
                                                                   const int *d_bit_matrix_reordered_slice_idx,
                                                                   const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                   const int slice_per_group,
                                                                   const unsigned int *d_mask_x,
                                                                   const int *d_colidx_x,
                                                                   const int *d_nnzx,
                                                                   unsigned int *d_mask_y,
                                                                   int *d_colidx_y,
                                                                   int *d_nnzy,
                                                                   unsigned int *d_mask_res,
                                                                   int *d_seg_nnz_x,
                                                                   int *d_seg_nnz_y,
                                                                           int *cnt)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  int x = groupID;
  int y = threadID_in_group * 2;
  if (global_warp_id < (*d_seg_nnz_x))
  {
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int2 local_row_id;
      if (idx < group_end)
      {
        const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int2[0];
      }
      else
      {
        local_row_id = int2{-1, -1};
      }
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFFFF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFFFF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFFFF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFFFF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FFFF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FFFF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FFFF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FFFF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}


__global__ void group_bit_spmspv_tensor_kernel_block16_unsorted_v2(const int ncolumns,
                                                                   const int nslices,
                                                                   const int ngroups,
                                                                   const int x_type_size,
                                                                   const int slice_size,
                                                                   const int *d_bit_matrix_row_id,
                                                                   const unsigned int *d_bit_matrix_slice_mask,
                                                                   const int *d_bit_matrix_reordered_slice_idx,
                                                                   const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                   const int slice_per_group,
                                                                   const unsigned int *d_mask_x,
                                                                   const int *d_colidx_x,
                                                                   const int *d_nnzx,
                                                                   unsigned int *d_mask_y,
                                                                   int *d_colidx_y,
                                                                   int *d_nnzy,
                                                                   unsigned int *d_mask_res,
                                                                   int *d_seg_nnz_x,
                                                                   int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < (*d_seg_nnz_x))
  {
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int2 local_row_id;
      if (idx < group_end)
      {
        const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int2[0];
      }
      else
      {
        local_row_id = int2{-1, -1};
      }
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFFFF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFFFF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFFFF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFFFF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FFFF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FFFF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FFFF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FFFF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void balanced_group_bit_spmspv_tensor_kernel_block16_unsorted_v2_cc(const int ncolumns,
                                                                            const int nslices,
                                                                            const int ngroups,
                                                                            const int total_groups,
                                                                            const int x_type_size,
                                                                            const int slice_size,
                                                                            const int *d_bit_matrix_row_id,
                                                                            const unsigned int *d_bit_matrix_slice_mask,
                                                                            const int *d_bit_matrix_reordered_slice_idx,
                                                                            const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                            const int *d_long_group_idx,
                                                                            const int *d_long_group_id,
                                                                            const int slice_per_group,
                                                                            const unsigned int *d_mask_x,
                                                                            const int *d_colidx_x,
                                                                            const int *d_nnzx,
                                                                            unsigned int *d_mask_y,
                                                                            int *d_colidx_y,
                                                                            int *d_nnzy,
                                                                            unsigned int *d_mask_res,
                                                                            int *d_seg_nnz_x,
                                                                            int *d_seg_nnz_y,
                                                                           int *cnt)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;

  int x = groupID;
  int y = threadID_in_group * 2;
  
  if (global_warp_id < total_groups)
  {
    int group_id = d_long_group_id[global_warp_id];
    int group_idx = d_long_group_idx[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int2 local_row_id;
      if (idx < group_end)
      {
        const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int2[0];
      }
      else
      {
        local_row_id = int2{-1, -1};
      }
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFFFF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFFFF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFFFF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFFFF0000 : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FFFF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FFFF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FFFF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FFFF : 0;
      // mma_m8n8k128(fragC, fragA, fragB);
      bit_88128_cuda_gemm_ptx(fragC, fragA, fragB, x, y);
// if (lane_id == 0) atomicAdd(&cnt[0], 1);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

__global__ void balanced_group_bit_spmspv_tensor_kernel_block16_unsorted_v2(const int ncolumns,
                                                                            const int nslices,
                                                                            const int ngroups,
                                                                            const int total_groups,
                                                                            const int x_type_size,
                                                                            const int slice_size,
                                                                            const int *d_bit_matrix_row_id,
                                                                            const unsigned int *d_bit_matrix_slice_mask,
                                                                            const int *d_bit_matrix_reordered_slice_idx,
                                                                            const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                            const int *d_long_group_idx,
                                                                            const int *d_long_group_id,
                                                                            const int slice_per_group,
                                                                            const unsigned int *d_mask_x,
                                                                            const int *d_colidx_x,
                                                                            const int *d_nnzx,
                                                                            unsigned int *d_mask_y,
                                                                            int *d_colidx_y,
                                                                            int *d_nnzy,
                                                                            unsigned int *d_mask_res,
                                                                            int *d_seg_nnz_x,
                                                                            int *d_seg_nnz_y)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp
  int groupID = lane_id >> 2;
  int threadID_in_group = lane_id % 4;
  if (global_warp_id < total_groups)
  {
    int group_id = d_long_group_id[global_warp_id];
    int group_idx = d_long_group_idx[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    EDGE_TYPE loop_num = (group_length + WARP_SIZE - 1) / WARP_SIZE;
    unsigned int mask_x = d_mask_x[group_idx];
    EDGE_TYPE idx = group_start + lane_id;
    for (EDGE_TYPE i = 0; i < loop_num; i++)
    {
      int2 local_row_id;
      if (idx < group_end)
      {
        const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[idx * slice_per_group]);
        local_row_id = local_row_id_int2[0];
      }
      else
      {
        local_row_id = int2{-1, -1};
      }
      uint32_t fragC[2] = {0, 0};
      uint32_t fragA = idx < group_end ? d_bit_matrix_slice_mask[idx] : 0;
      uint32_t tmp_arr[4];
      // round 1
      int row_idx = local_row_id.x;
      uint32_t fragB = threadID_in_group == 0 ? mask_x & 0xFFFF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0xFFFF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0xFFFF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0xFFFF0000 : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      // round 2
      row_idx = local_row_id.y;
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 0 ? mask_x & 0x0000FFFF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[0] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 1 ? mask_x & 0x0000FFFF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[1] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 2 ? mask_x & 0x0000FFFF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[2] = fragC[0];
      fragC[0] = 0;
      fragC[1] = 0;
      fragB = threadID_in_group == 3 ? mask_x & 0x0000FFFF : 0;
      mma_m8n8k128(fragC, fragA, fragB);
      tmp_arr[3] = fragC[0];
      if (threadID_in_group == 0 && tmp_arr[0] ||
          threadID_in_group == 1 && tmp_arr[1] ||
          threadID_in_group == 2 && tmp_arr[2] ||
          threadID_in_group == 3 && tmp_arr[3])
      {
        int pos = row_idx >> 5;
        unsigned int shift_mask = ((unsigned int)1) << (31 - (row_idx % 32));
        unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_mask);
        if ((old_mask_res & shift_mask) == 0)
        {
          unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_mask);
          atomicAdd(d_nnzy, 1);
          if (old_mask_y == 0)
          {
            int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
            d_colidx_y[nnz_tmp] = pos;
          }
        }
      }
      idx += WARP_SIZE;
    }
  }
}

#endif