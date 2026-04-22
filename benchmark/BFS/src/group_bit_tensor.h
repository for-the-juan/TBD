#ifndef BIT_GROUP_BFS_TENSOR_H
#define BIT_GROUP_BFS_TENSOR_H

#include "common.h"
#include "sparse_matrix.h"
#include "group_bit_bfs_tensor_kernel.h"
#include "group_bit_bfs_kernel.h"
#include "bit_spmv_ref.h"

void run_group_bit_bfs_tensor_cc(SparseMatrixCSR *csr_matrix,
                                 SparseMatrixBIT *bit_matrix,
                                 int *colidx_x,
                                 int *nnzx,
                                 int *num_iter,
                                 double *bfs_time,
                                 EDGE_TYPE *visited_edges,
                                 int *frontier,
                                 double *iter_times,
                                 bool report,
                                 bool balanced,
                                 int *mma_count, int times)
{
  struct timeval t1, t2;
  int x_type_size = sizeof(X_TYPE) * 8;
  int start_vertex = colidx_x[0];

  int mask_x_size = (bit_matrix->ncolumns + x_type_size - 1) / x_type_size;
  X_TYPE *mask_x = (X_TYPE *)malloc(mask_x_size * sizeof(X_TYPE));
  memset(mask_x, 0, mask_x_size * sizeof(X_TYPE));
  mask_x[start_vertex / x_type_size] |= ((X_TYPE)1) << (x_type_size - 1 - (start_vertex % x_type_size));

  int mask_y_size = (bit_matrix->nrows + x_type_size - 1) / x_type_size;
  X_TYPE *mask_y = (X_TYPE *)malloc(mask_y_size * sizeof(X_TYPE));
  memset(mask_y, 0, mask_y_size * sizeof(X_TYPE));

  int nnzy = 0;
  int *colidx_y = (int *)malloc(bit_matrix->nrows * sizeof(int));

  X_TYPE *mask_res = (X_TYPE *)malloc(mask_y_size * sizeof(X_TYPE));
  memset(mask_res, 0, mask_y_size * sizeof(X_TYPE));
  mask_res[start_vertex / x_type_size] |= ((X_TYPE)1) << (x_type_size - 1 - (start_vertex % x_type_size));

  EDGE_TYPE group_size_sum = bit_matrix->group_size_offset[bit_matrix->ngroups];

  int slice_per_group = sizeof(unsigned int) * 8 / SLICE_SIZE;

  colidx_x[0] = colidx_x[0] / x_type_size;

  int *d_bit_matrix_row_id;
  unsigned int *d_bit_matrix_group_slice_mask;
  int *d_bit_matrix_reordered_slice_idx;
  EDGE_TYPE *d_bit_matrix_group_size_offset;
  int *d_bit_matrix_group_idx;
  int *d_bit_matrix_long_group_offset;

  X_TYPE *d_mask_x;
  int *d_colidx_x;
  int *d_nnzx;
  X_TYPE *d_mask_y;
  int *d_colidx_y;
  X_TYPE *d_mask_res;
  int *d_nnzy;

  int h_cnt = 0;
  int *d_cnt;
  cudaMalloc(&d_cnt, sizeof(int));
  cudaMemset(d_cnt, 0, sizeof(int));

  cudaMalloc((void **)&d_bit_matrix_row_id, sizeof(int) * slice_per_group * group_size_sum);
  cudaMemcpy(d_bit_matrix_row_id, bit_matrix->row_id, sizeof(int) * slice_per_group * group_size_sum, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_bit_matrix_group_slice_mask, sizeof(unsigned int) * group_size_sum);
  cudaMemcpy(d_bit_matrix_group_slice_mask, bit_matrix->group_slice_mask, sizeof(unsigned int) * group_size_sum, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_bit_matrix_reordered_slice_idx, sizeof(int) * bit_matrix->nslices);
  cudaMemcpy(d_bit_matrix_reordered_slice_idx, bit_matrix->reordered_slice_idx, sizeof(int) * bit_matrix->nslices, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_bit_matrix_group_size_offset, sizeof(EDGE_TYPE) * (bit_matrix->ngroups + 1));
  cudaMemcpy(d_bit_matrix_group_size_offset, bit_matrix->group_size_offset, sizeof(EDGE_TYPE) * (bit_matrix->ngroups + 1), cudaMemcpyHostToDevice);

  if (balanced)
  {
    cudaMalloc((void **)&d_bit_matrix_group_idx, sizeof(int) * (bit_matrix->ngroups));
    cudaMemcpy(d_bit_matrix_group_idx, bit_matrix->group_idx, sizeof(int) * (bit_matrix->ngroups), cudaMemcpyHostToDevice);

    int num_groups = (bit_matrix->nslices + slice_per_group - 1) / slice_per_group;
    cudaMalloc((void **)&d_bit_matrix_long_group_offset, sizeof(int) * (num_groups + 1));
    cudaMemcpy(d_bit_matrix_long_group_offset, bit_matrix->long_group_offset, sizeof(int) * (num_groups + 1), cudaMemcpyHostToDevice);
  }
  cudaMalloc((void **)&d_mask_x, sizeof(X_TYPE) * mask_x_size);
  cudaMemcpy(d_mask_x, mask_x, sizeof(X_TYPE) * mask_x_size, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_colidx_x, sizeof(int) * bit_matrix->ncolumns);
  cudaMemcpy(d_colidx_x, colidx_x, sizeof(int) * bit_matrix->ncolumns, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_nnzx, sizeof(int));
  cudaMemcpy(d_nnzx, nnzx, sizeof(int), cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_mask_y, sizeof(X_TYPE) * mask_y_size);
  cudaMemset(d_mask_y, 0, sizeof(X_TYPE) * mask_y_size);

  cudaMalloc((void **)&d_mask_res, sizeof(X_TYPE) * mask_y_size);
  cudaMemcpy(d_mask_res, mask_res, sizeof(X_TYPE) * mask_y_size, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_colidx_y, sizeof(int) * bit_matrix->nrows);
  cudaMalloc((void **)&d_nnzy, sizeof(int));
  cudaMemset(d_nnzy, 0, sizeof(int));

  int num_blocks;  //= (bit_matrix->ngroups + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
  int num_threads; //= WARP_PER_BLOCK * WARP_SIZE;

  int *d_long_group_idx;
  cudaMalloc((void **)&d_long_group_idx, bit_matrix->ngroups * sizeof(int));
  int *d_long_group_id;
  cudaMalloc((void **)&d_long_group_id, bit_matrix->ngroups * sizeof(int));

  int switch_to_spmv = bit_matrix->nrows <= 1e6 ? bit_matrix->nrows * 0.003 : bit_matrix->nrows * 0.0007;
  int *d_counter;
  cudaMalloc((void **)&d_counter, sizeof(int));
  int seg_nnz_x = *nnzx;
  int *d_seg_nnz_x;
  int *d_seg_nnz_y;
  cudaMalloc((void **)&d_seg_nnz_x, sizeof(int));
  cudaMalloc((void **)&d_seg_nnz_y, sizeof(int));
  cudaMemcpy(d_seg_nnz_x, nnzx, sizeof(int), cudaMemcpyHostToDevice);
  cudaMemset(d_seg_nnz_y, 0, sizeof(int));

  int *d_total_groups;
  cudaMalloc(&d_total_groups, sizeof(int));
  cudaMemset(d_total_groups, 0, sizeof(int)); // Initialize total_group to 0
  int total_groups = 0;
  char *kernel;

  if (balanced)
  {
    gettimeofday(&t1, NULL);
#ifdef POWER
    if (times == 0)
    {
      time_log("../../power/BFS/time");
      for (int j = 0; j < 2000; j++)
      {
        // __asm__ volatile("" ::: "memory");
#endif
        // int cnt = 0;
        while ((*nnzx) != 0)
        {
          // cnt++;
          // if (cnt == 1)
          //   printf("j = %d, ", j);
          cudaMemset(d_mask_y, 0, sizeof(MASK_TYPE) * mask_y_size);
          cudaMemset(d_nnzy, 0, sizeof(int));
          if (*nnzx < switch_to_spmv)
          {
            cudaMemset(d_total_groups, 0, sizeof(int)); // Initialize total_group to 0
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
            num_blocks = ((*nnzx) + num_threads - 1) / num_threads;
            process_long_group<<<num_blocks, num_threads>>>(d_colidx_x,
                                                            d_bit_matrix_long_group_offset,
                                                            d_bit_matrix_group_idx,
                                                            d_long_group_idx,
                                                            d_long_group_id,
                                                            d_total_groups,
                                                            d_seg_nnz_x);
            cudaDeviceSynchronize();
            cudaMemset(d_seg_nnz_y, 0, sizeof(int));
            cudaMemcpy(&total_groups, d_total_groups, sizeof(int), cudaMemcpyDeviceToHost);
            num_blocks = ((total_groups) + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
#if SLICE_SIZE == 8
            balanced_group_bit_spmspv_tensor_kernel_block8_unsorted_v2_cc<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                                       bit_matrix->nslices,
                                                                                                       bit_matrix->ngroups,
                                                                                                       total_groups,
                                                                                                       x_type_size,
                                                                                                       bit_matrix->slice_size,
                                                                                                       d_bit_matrix_row_id,
                                                                                                       d_bit_matrix_group_slice_mask,
                                                                                                       d_bit_matrix_reordered_slice_idx,
                                                                                                       d_bit_matrix_group_size_offset,
                                                                                                       d_long_group_idx,
                                                                                                       d_long_group_id,
                                                                                                       slice_per_group,
                                                                                                       d_mask_x,
                                                                                                       d_colidx_x,
                                                                                                       d_nnzx,
                                                                                                       d_mask_y,
                                                                                                       d_colidx_y,
                                                                                                       d_nnzy,
                                                                                                       d_mask_res,
                                                                                                       d_seg_nnz_x,
                                                                                                       d_seg_nnz_y,
                                                                                                       d_cnt);
#else
        balanced_group_bit_spmspv_tensor_kernel_block16_unsorted_v2_cc<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                                    bit_matrix->nslices,
                                                                                                    bit_matrix->ngroups,
                                                                                                    total_groups,
                                                                                                    x_type_size,
                                                                                                    bit_matrix->slice_size,
                                                                                                    d_bit_matrix_row_id,
                                                                                                    d_bit_matrix_group_slice_mask,
                                                                                                    d_bit_matrix_reordered_slice_idx,
                                                                                                    d_bit_matrix_group_size_offset,
                                                                                                    d_long_group_idx,
                                                                                                    d_long_group_id,
                                                                                                    slice_per_group,
                                                                                                    d_mask_x,
                                                                                                    d_colidx_x,
                                                                                                    d_nnzx,
                                                                                                    d_mask_y,
                                                                                                    d_colidx_y,
                                                                                                    d_nnzy,
                                                                                                    d_mask_res,
                                                                                                    d_seg_nnz_x,
                                                                                                    d_seg_nnz_y,
                                                                                                    d_cnt);
#endif
            cudaDeviceSynchronize();
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
            std::swap(d_nnzx, d_nnzy);
            std::swap(d_mask_x, d_mask_y);
            std::swap(d_colidx_x, d_colidx_y);
            std::swap(d_seg_nnz_x, d_seg_nnz_y);
          }
          else
          {
            num_blocks = (bit_matrix->ngroups + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
#if SLICE_SIZE == 8
            balanced_group_bit_spmv_tensor_kernel_block8_v2_cc<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                            bit_matrix->nslices,
                                                                                            bit_matrix->ngroups,
                                                                                            x_type_size,
                                                                                            bit_matrix->slice_size,
                                                                                            d_bit_matrix_row_id,
                                                                                            d_bit_matrix_group_slice_mask,
                                                                                            d_bit_matrix_reordered_slice_idx,
                                                                                            d_bit_matrix_group_size_offset,
                                                                                            d_bit_matrix_group_idx,
                                                                                            slice_per_group,
                                                                                            d_mask_x,
                                                                                            d_mask_y,
                                                                                            d_nnzy,
                                                                                            d_mask_res,
                                                                                            d_cnt);
#else
        balanced_group_bit_spmv_tensor_kernel_block16_v2_cc<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                         bit_matrix->nslices,
                                                                                         bit_matrix->ngroups,
                                                                                         x_type_size,
                                                                                         bit_matrix->slice_size,
                                                                                         d_bit_matrix_row_id,
                                                                                         d_bit_matrix_group_slice_mask,
                                                                                         d_bit_matrix_reordered_slice_idx,
                                                                                         d_bit_matrix_group_size_offset,
                                                                                         d_bit_matrix_group_idx,
                                                                                         slice_per_group,
                                                                                         d_mask_x,
                                                                                         d_mask_y,
                                                                                         d_nnzy,
                                                                                         d_mask_res,
                                                                                         d_cnt);
#endif
            cudaDeviceSynchronize();
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
            if ((*nnzx) < switch_to_spmv)
            {
              cudaMemset(d_counter, 0, sizeof(int));
              // spmspv kernel in the next iteration, generate the colidx for x
              num_threads = WARP_PER_BLOCK * WARP_SIZE;
              num_blocks = (mask_y_size + num_threads - 1) / num_threads;

              copy_dense_y_to_sparse_x_kernel<<<num_blocks, num_threads>>>(mask_y_size,
                                                                           d_mask_y,
                                                                           d_colidx_x,
                                                                           d_counter);
              cudaDeviceSynchronize();
            }
            std::swap(d_mask_x, d_mask_y);
            std::swap(d_nnzx, d_nnzy);
            std::swap(d_seg_nnz_x, d_counter);
          }
          (*num_iter)++;
        }
        gettimeofday(&t2, NULL);
        // printf("6:%d\n", cnt);
#ifdef POWER
        (*nnzx) = 1;
        cudaMemcpy(d_mask_res, mask_res, sizeof(X_TYPE) * mask_y_size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_colidx_x, colidx_x, sizeof(int) * bit_matrix->ncolumns, cudaMemcpyHostToDevice);
        cudaMemcpy(d_seg_nnz_x, nnzx, sizeof(int), cudaMemcpyHostToDevice);
        // cudaMemset(d_seg_nnz_y, 0, sizeof(int));
        cudaMemcpy(d_mask_x, mask_x, sizeof(X_TYPE) * mask_x_size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nnzx, nnzx, sizeof(int), cudaMemcpyHostToDevice);
      }
      sleep(5);
      time_log("../../power/BFS/time");
    }
#endif
    (*bfs_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    cudaMemcpy(mask_res, d_mask_res, mask_y_size * sizeof(int), cudaMemcpyDeviceToHost);
    (*visited_edges) = get_visit_edges(csr_matrix, mask_res, mask_y_size);

    // if (report)
    //   printf("Tensor Balanced Group BFS, source = %i, iter = %i, runtime = %.2f ms\n", start_vertex, (*num_iter), (*bfs_time));
  }
  else
  {
    gettimeofday(&t1, NULL);
#ifdef POWER
    if (times == 0)
    {
      time_log("../../power/BFS/time");
      for (int j = 0; j < 2000; j++)
      {
        // __asm__ volatile("" ::: "memory");
#endif
        // int cnt = 0;
        while ((*nnzx) != 0)
        {
          // cnt++;
          cudaMemset(d_mask_y, 0, sizeof(MASK_TYPE) * mask_y_size);
          cudaMemset(d_nnzy, 0, sizeof(int));

          if (*nnzx < switch_to_spmv)
          {
            cudaMemset(d_seg_nnz_y, 0, sizeof(int));
            num_blocks = ((*nnzx) + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
#if SLICE_SIZE == 8
            group_bit_spmspv_tensor_kernel_block8_unsorted_v2_cc<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                              bit_matrix->nslices,
                                                                                              bit_matrix->ngroups,
                                                                                              x_type_size,
                                                                                              bit_matrix->slice_size,
                                                                                              d_bit_matrix_row_id,
                                                                                              d_bit_matrix_group_slice_mask,
                                                                                              d_bit_matrix_reordered_slice_idx,
                                                                                              d_bit_matrix_group_size_offset,
                                                                                              slice_per_group,
                                                                                              d_mask_x,
                                                                                              d_colidx_x,
                                                                                              d_nnzx,
                                                                                              d_mask_y,
                                                                                              d_colidx_y,
                                                                                              d_nnzy,
                                                                                              d_mask_res,
                                                                                              d_seg_nnz_x,
                                                                                              d_seg_nnz_y,
                                                                                              d_cnt);
#else
        group_bit_spmspv_tensor_kernel_block16_unsorted_v2_cc<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                           bit_matrix->nslices,
                                                                                           bit_matrix->ngroups,
                                                                                           x_type_size,
                                                                                           bit_matrix->slice_size,
                                                                                           d_bit_matrix_row_id,
                                                                                           d_bit_matrix_group_slice_mask,
                                                                                           d_bit_matrix_reordered_slice_idx,
                                                                                           d_bit_matrix_group_size_offset,
                                                                                           slice_per_group,
                                                                                           d_mask_x,
                                                                                           d_colidx_x,
                                                                                           d_nnzx,
                                                                                           d_mask_y,
                                                                                           d_colidx_y,
                                                                                           d_nnzy,
                                                                                           d_mask_res,
                                                                                           d_seg_nnz_x,
                                                                                           d_seg_nnz_y,
                                                                                           d_cnt);
#endif
            cudaDeviceSynchronize();
            int nnzx_tmp = (*nnzx);
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
            std::swap(d_nnzx, d_nnzy);
            std::swap(d_mask_x, d_mask_y);
            std::swap(d_colidx_x, d_colidx_y);
            std::swap(d_seg_nnz_x, d_seg_nnz_y);
          }
          else
          {
            num_blocks = (bit_matrix->ngroups + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
#if SLICE_SIZE == 8
            group_bit_spmv_gpu_tensor_kernel_block8_unsorted_v3_cc<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                                bit_matrix->nslices,
                                                                                                bit_matrix->ngroups,
                                                                                                x_type_size,
                                                                                                bit_matrix->slice_size,
                                                                                                d_bit_matrix_row_id,
                                                                                                d_bit_matrix_group_slice_mask,
                                                                                                d_bit_matrix_reordered_slice_idx,
                                                                                                d_bit_matrix_group_size_offset,
                                                                                                slice_per_group,
                                                                                                d_mask_x,
                                                                                                d_mask_y,
                                                                                                d_nnzy,
                                                                                                d_mask_res,
                                                                                                d_cnt);
#else
        group_bit_spmv_gpu_tensor_kernel_block16_unsorted_v3_cc<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                             bit_matrix->nslices,
                                                                                             bit_matrix->ngroups,
                                                                                             x_type_size,
                                                                                             bit_matrix->slice_size,
                                                                                             d_bit_matrix_row_id,
                                                                                             d_bit_matrix_group_slice_mask,
                                                                                             d_bit_matrix_reordered_slice_idx,
                                                                                             d_bit_matrix_group_size_offset,
                                                                                             slice_per_group,
                                                                                             d_mask_x,
                                                                                             d_mask_y,
                                                                                             d_nnzy,
                                                                                             d_mask_res,
                                                                                             d_cnt);
#endif
            cudaDeviceSynchronize();
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
            if ((*nnzx) < switch_to_spmv)
            {
              cudaMemset(d_counter, 0, sizeof(int));
              // spmspv kernel in the next iteration, generate the colidx for x
              num_threads = WARP_PER_BLOCK * WARP_SIZE;
              num_blocks = (mask_y_size + num_threads - 1) / num_threads;

              copy_dense_y_to_sparse_x_kernel<<<num_blocks, num_threads>>>(mask_y_size,
                                                                           d_mask_y,
                                                                           d_colidx_x,
                                                                           d_counter);
              cudaDeviceSynchronize();
            }
            std::swap(d_mask_x, d_mask_y);
            std::swap(d_nnzx, d_nnzy);
            std::swap(d_seg_nnz_x, d_counter);
          }
          (*num_iter)++;
        }
        gettimeofday(&t2, NULL);
        // printf("7:%d\n", cnt);
#ifdef POWER
        (*nnzx) = 1;
      }
      sleep(5);
      time_log("../../power/BFS/time");
    }
#endif
    (*bfs_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    cudaMemcpy(mask_res, d_mask_res, mask_y_size * sizeof(int), cudaMemcpyDeviceToHost);
    (*visited_edges) = get_visit_edges(csr_matrix, mask_res, mask_y_size);

    // if (report)
    //   printf("Tensor Group BFS, source = %i, iter = %i, runtime = %.2f ms\n", start_vertex, (*num_iter), (*bfs_time));
  }
  cudaMemcpy(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
  (*mma_count) = h_cnt;

  cudaFree(d_bit_matrix_row_id);
  cudaFree(d_bit_matrix_group_slice_mask);
  cudaFree(d_bit_matrix_reordered_slice_idx);
  cudaFree(d_bit_matrix_group_size_offset);
  cudaFree(d_mask_x);
  cudaFree(d_colidx_x);
  cudaFree(d_nnzx);
  cudaFree(d_mask_y);
  cudaFree(d_mask_res);
  cudaFree(d_colidx_y);
  cudaFree(d_nnzy);
  if (balanced)
  {
    cudaFree(d_bit_matrix_group_idx);
    cudaFree(d_bit_matrix_long_group_offset);
  }
  cudaFree(d_long_group_id);
  cudaFree(d_long_group_idx);
  cudaFree(d_seg_nnz_x);
  cudaFree(d_seg_nnz_y);
  cudaFree(d_counter);
  cudaFree(d_total_groups);

  free(mask_x);
  free(mask_y);
  free(colidx_y);
  free(mask_res);
}

void run_group_bit_bfs_tensor(SparseMatrixCSR *csr_matrix,
                              SparseMatrixBIT *bit_matrix,
                              int *colidx_x,
                              int *nnzx,
                              int *num_iter,
                              double *bfs_time,
                              EDGE_TYPE *visited_edges,
                              int *frontier,
                              double *iter_times,
                              bool report,
                              bool balanced, int times)
{
  struct timeval t1, t2;
  int x_type_size = sizeof(X_TYPE) * 8;
  int start_vertex = colidx_x[0];

  int mask_x_size = (bit_matrix->ncolumns + x_type_size - 1) / x_type_size;
  X_TYPE *mask_x = (X_TYPE *)malloc(mask_x_size * sizeof(X_TYPE));
  memset(mask_x, 0, mask_x_size * sizeof(X_TYPE));
  mask_x[start_vertex / x_type_size] |= ((X_TYPE)1) << (x_type_size - 1 - (start_vertex % x_type_size));

  int mask_y_size = (bit_matrix->nrows + x_type_size - 1) / x_type_size;
  X_TYPE *mask_y = (X_TYPE *)malloc(mask_y_size * sizeof(X_TYPE));
  memset(mask_y, 0, mask_y_size * sizeof(X_TYPE));

  int nnzy = 0;
  int *colidx_y = (int *)malloc(bit_matrix->nrows * sizeof(int));

  X_TYPE *mask_res = (X_TYPE *)malloc(mask_y_size * sizeof(X_TYPE));
  memset(mask_res, 0, mask_y_size * sizeof(X_TYPE));
  mask_res[start_vertex / x_type_size] |= ((X_TYPE)1) << (x_type_size - 1 - (start_vertex % x_type_size));

  EDGE_TYPE group_size_sum = bit_matrix->group_size_offset[bit_matrix->ngroups];

  int slice_per_group = sizeof(unsigned int) * 8 / SLICE_SIZE;

  colidx_x[0] = colidx_x[0] / x_type_size;

  int *d_bit_matrix_row_id;
  unsigned int *d_bit_matrix_group_slice_mask;
  int *d_bit_matrix_reordered_slice_idx;
  EDGE_TYPE *d_bit_matrix_group_size_offset;
  int *d_bit_matrix_group_idx;
  int *d_bit_matrix_long_group_offset;

  X_TYPE *d_mask_x;
  int *d_colidx_x;
  int *d_nnzx;
  X_TYPE *d_mask_y;
  int *d_colidx_y;
  X_TYPE *d_mask_res;
  int *d_nnzy;

  cudaMalloc((void **)&d_bit_matrix_row_id, sizeof(int) * slice_per_group * group_size_sum);
  cudaMemcpy(d_bit_matrix_row_id, bit_matrix->row_id, sizeof(int) * slice_per_group * group_size_sum, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_bit_matrix_group_slice_mask, sizeof(unsigned int) * group_size_sum);
  cudaMemcpy(d_bit_matrix_group_slice_mask, bit_matrix->group_slice_mask, sizeof(unsigned int) * group_size_sum, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_bit_matrix_reordered_slice_idx, sizeof(int) * bit_matrix->nslices);
  cudaMemcpy(d_bit_matrix_reordered_slice_idx, bit_matrix->reordered_slice_idx, sizeof(int) * bit_matrix->nslices, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_bit_matrix_group_size_offset, sizeof(EDGE_TYPE) * (bit_matrix->ngroups + 1));
  cudaMemcpy(d_bit_matrix_group_size_offset, bit_matrix->group_size_offset, sizeof(EDGE_TYPE) * (bit_matrix->ngroups + 1), cudaMemcpyHostToDevice);

  if (balanced)
  {
    cudaMalloc((void **)&d_bit_matrix_group_idx, sizeof(int) * (bit_matrix->ngroups));
    cudaMemcpy(d_bit_matrix_group_idx, bit_matrix->group_idx, sizeof(int) * (bit_matrix->ngroups), cudaMemcpyHostToDevice);

    int num_groups = (bit_matrix->nslices + slice_per_group - 1) / slice_per_group;
    cudaMalloc((void **)&d_bit_matrix_long_group_offset, sizeof(int) * (num_groups + 1));
    cudaMemcpy(d_bit_matrix_long_group_offset, bit_matrix->long_group_offset, sizeof(int) * (num_groups + 1), cudaMemcpyHostToDevice);
  }
  cudaMalloc((void **)&d_mask_x, sizeof(X_TYPE) * mask_x_size);
  cudaMemcpy(d_mask_x, mask_x, sizeof(X_TYPE) * mask_x_size, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_colidx_x, sizeof(int) * bit_matrix->ncolumns);
  cudaMemcpy(d_colidx_x, colidx_x, sizeof(int) * bit_matrix->ncolumns, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_nnzx, sizeof(int));
  cudaMemcpy(d_nnzx, nnzx, sizeof(int), cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_mask_y, sizeof(X_TYPE) * mask_y_size);
  cudaMemset(d_mask_y, 0, sizeof(X_TYPE) * mask_y_size);

  cudaMalloc((void **)&d_mask_res, sizeof(X_TYPE) * mask_y_size);
  cudaMemcpy(d_mask_res, mask_res, sizeof(X_TYPE) * mask_y_size, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_colidx_y, sizeof(int) * bit_matrix->nrows);
  cudaMalloc((void **)&d_nnzy, sizeof(int));
  cudaMemset(d_nnzy, 0, sizeof(int));

  int num_blocks;  //= (bit_matrix->ngroups + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
  int num_threads; //= WARP_PER_BLOCK * WARP_SIZE;

  int *d_long_group_idx;
  cudaMalloc((void **)&d_long_group_idx, bit_matrix->ngroups * sizeof(int));
  int *d_long_group_id;
  cudaMalloc((void **)&d_long_group_id, bit_matrix->ngroups * sizeof(int));

  int switch_to_spmv = bit_matrix->nrows <= 1e6 ? bit_matrix->nrows * 0.003 : bit_matrix->nrows * 0.0007;
  int *d_counter;
  cudaMalloc((void **)&d_counter, sizeof(int));
  int seg_nnz_x = *nnzx;
  int *d_seg_nnz_x;
  int *d_seg_nnz_y;
  cudaMalloc((void **)&d_seg_nnz_x, sizeof(int));
  cudaMalloc((void **)&d_seg_nnz_y, sizeof(int));
  cudaMemcpy(d_seg_nnz_x, nnzx, sizeof(int), cudaMemcpyHostToDevice);
  cudaMemset(d_seg_nnz_y, 0, sizeof(int));

  int *d_total_groups;
  cudaMalloc(&d_total_groups, sizeof(int));
  cudaMemset(d_total_groups, 0, sizeof(int)); // Initialize total_group to 0
  int total_groups = 0;
  char *kernel;

  if (balanced)
  {
    gettimeofday(&t1, NULL);
#ifdef POWER
    if (times == 0)
    {
      time_log("../../power/BFS/time");
      for (int j = 0; j < 2000; j++)
      {

        // __asm__ volatile("" ::: "memory");
#endif
        // int cnt = 0;
        while ((*nnzx) != 0)
        {
          // cnt++;
          // if (cnt == 1)
          //   printf("j = %d, ", j);
          cudaMemset(d_mask_y, 0, sizeof(MASK_TYPE) * mask_y_size);
          cudaMemset(d_nnzy, 0, sizeof(int));
          if (*nnzx < switch_to_spmv)
          {
            cudaMemset(d_total_groups, 0, sizeof(int)); // Initialize total_group to 0
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
            num_blocks = ((*nnzx) + num_threads - 1) / num_threads;
            process_long_group<<<num_blocks, num_threads>>>(d_colidx_x,
                                                            d_bit_matrix_long_group_offset,
                                                            d_bit_matrix_group_idx,
                                                            d_long_group_idx,
                                                            d_long_group_id,
                                                            d_total_groups,
                                                            d_seg_nnz_x);
            cudaDeviceSynchronize();
            cudaMemset(d_seg_nnz_y, 0, sizeof(int));
            cudaMemcpy(&total_groups, d_total_groups, sizeof(int), cudaMemcpyDeviceToHost);
            num_blocks = ((total_groups) + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
#if SLICE_SIZE == 8
            balanced_group_bit_spmspv_tensor_kernel_block8_unsorted_v2<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                                    bit_matrix->nslices,
                                                                                                    bit_matrix->ngroups,
                                                                                                    total_groups,
                                                                                                    x_type_size,
                                                                                                    bit_matrix->slice_size,
                                                                                                    d_bit_matrix_row_id,
                                                                                                    d_bit_matrix_group_slice_mask,
                                                                                                    d_bit_matrix_reordered_slice_idx,
                                                                                                    d_bit_matrix_group_size_offset,
                                                                                                    d_long_group_idx,
                                                                                                    d_long_group_id,
                                                                                                    slice_per_group,
                                                                                                    d_mask_x,
                                                                                                    d_colidx_x,
                                                                                                    d_nnzx,
                                                                                                    d_mask_y,
                                                                                                    d_colidx_y,
                                                                                                    d_nnzy,
                                                                                                    d_mask_res,
                                                                                                    d_seg_nnz_x,
                                                                                                    d_seg_nnz_y);
#else
        balanced_group_bit_spmspv_tensor_kernel_block16_unsorted_v2<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                                 bit_matrix->nslices,
                                                                                                 bit_matrix->ngroups,
                                                                                                 total_groups,
                                                                                                 x_type_size,
                                                                                                 bit_matrix->slice_size,
                                                                                                 d_bit_matrix_row_id,
                                                                                                 d_bit_matrix_group_slice_mask,
                                                                                                 d_bit_matrix_reordered_slice_idx,
                                                                                                 d_bit_matrix_group_size_offset,
                                                                                                 d_long_group_idx,
                                                                                                 d_long_group_id,
                                                                                                 slice_per_group,
                                                                                                 d_mask_x,
                                                                                                 d_colidx_x,
                                                                                                 d_nnzx,
                                                                                                 d_mask_y,
                                                                                                 d_colidx_y,
                                                                                                 d_nnzy,
                                                                                                 d_mask_res,
                                                                                                 d_seg_nnz_x,
                                                                                                 d_seg_nnz_y);
#endif
            cudaDeviceSynchronize();
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
            std::swap(d_nnzx, d_nnzy);
            std::swap(d_mask_x, d_mask_y);
            std::swap(d_colidx_x, d_colidx_y);
            std::swap(d_seg_nnz_x, d_seg_nnz_y);
          }
          else
          {
            num_blocks = (bit_matrix->ngroups + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
#if SLICE_SIZE == 8
            balanced_group_bit_spmv_tensor_kernel_block8_v2<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                         bit_matrix->nslices,
                                                                                         bit_matrix->ngroups,
                                                                                         x_type_size,
                                                                                         bit_matrix->slice_size,
                                                                                         d_bit_matrix_row_id,
                                                                                         d_bit_matrix_group_slice_mask,
                                                                                         d_bit_matrix_reordered_slice_idx,
                                                                                         d_bit_matrix_group_size_offset,
                                                                                         d_bit_matrix_group_idx,
                                                                                         slice_per_group,
                                                                                         d_mask_x,
                                                                                         d_mask_y,
                                                                                         d_nnzy,
                                                                                         d_mask_res);
#else
        balanced_group_bit_spmv_tensor_kernel_block16_v2<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                      bit_matrix->nslices,
                                                                                      bit_matrix->ngroups,
                                                                                      x_type_size,
                                                                                      bit_matrix->slice_size,
                                                                                      d_bit_matrix_row_id,
                                                                                      d_bit_matrix_group_slice_mask,
                                                                                      d_bit_matrix_reordered_slice_idx,
                                                                                      d_bit_matrix_group_size_offset,
                                                                                      d_bit_matrix_group_idx,
                                                                                      slice_per_group,
                                                                                      d_mask_x,
                                                                                      d_mask_y,
                                                                                      d_nnzy,
                                                                                      d_mask_res);
#endif
            cudaDeviceSynchronize();
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
            if ((*nnzx) < switch_to_spmv)
            {
              cudaMemset(d_counter, 0, sizeof(int));
              // spmspv kernel in the next iteration, generate the colidx for x
              num_threads = WARP_PER_BLOCK * WARP_SIZE;
              num_blocks = (mask_y_size + num_threads - 1) / num_threads;

              copy_dense_y_to_sparse_x_kernel<<<num_blocks, num_threads>>>(mask_y_size,
                                                                           d_mask_y,
                                                                           d_colidx_x,
                                                                           d_counter);
              cudaDeviceSynchronize();
            }
            std::swap(d_mask_x, d_mask_y);
            std::swap(d_nnzx, d_nnzy);
            std::swap(d_seg_nnz_x, d_counter);
          }
          (*num_iter)++;
        }
        gettimeofday(&t2, NULL);
        // printf("8:%d\n", cnt);
#ifdef POWER
        (*nnzx) = 1;
        cudaMemcpy(d_mask_res, mask_res, sizeof(X_TYPE) * mask_y_size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_colidx_x, colidx_x, sizeof(int) * bit_matrix->ncolumns, cudaMemcpyHostToDevice);
        cudaMemcpy(d_seg_nnz_x, nnzx, sizeof(int), cudaMemcpyHostToDevice);
        // cudaMemset(d_seg_nnz_y, 0, sizeof(int));
        cudaMemcpy(d_mask_x, mask_x, sizeof(X_TYPE) * mask_x_size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nnzx, nnzx, sizeof(int), cudaMemcpyHostToDevice);
      }
      sleep(5);
      time_log("../../power/BFS/time");
    }
#endif
    (*bfs_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    cudaMemcpy(mask_res, d_mask_res, mask_y_size * sizeof(int), cudaMemcpyDeviceToHost);
    (*visited_edges) = get_visit_edges(csr_matrix, mask_res, mask_y_size);

    // if (report)
    //   printf("Tensor Balanced Group BFS, source = %i, iter = %i, runtime = %.2f ms\n", start_vertex, (*num_iter), (*bfs_time));
  }
  else
  {
    gettimeofday(&t1, NULL);
#ifdef POWER
    if (times == 0)
    {
      time_log("../../power/BFS/time");
      for (int j = 0; j < 2000; j++)
      {
        // __asm__ volatile("" ::: "memory");
#endif
        // int cnt = 0;
        while ((*nnzx) != 0)
        {
          // cnt++;
          cudaMemset(d_mask_y, 0, sizeof(MASK_TYPE) * mask_y_size);
          cudaMemset(d_nnzy, 0, sizeof(int));

          if (*nnzx < switch_to_spmv)
          {
            cudaMemset(d_seg_nnz_y, 0, sizeof(int));
            num_blocks = ((*nnzx) + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
#if SLICE_SIZE == 8
            group_bit_spmspv_tensor_kernel_block8_unsorted_v2<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                           bit_matrix->nslices,
                                                                                           bit_matrix->ngroups,
                                                                                           x_type_size,
                                                                                           bit_matrix->slice_size,
                                                                                           d_bit_matrix_row_id,
                                                                                           d_bit_matrix_group_slice_mask,
                                                                                           d_bit_matrix_reordered_slice_idx,
                                                                                           d_bit_matrix_group_size_offset,
                                                                                           slice_per_group,
                                                                                           d_mask_x,
                                                                                           d_colidx_x,
                                                                                           d_nnzx,
                                                                                           d_mask_y,
                                                                                           d_colidx_y,
                                                                                           d_nnzy,
                                                                                           d_mask_res,
                                                                                           d_seg_nnz_x,
                                                                                           d_seg_nnz_y);
#else
        group_bit_spmspv_tensor_kernel_block16_unsorted_v2<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                        bit_matrix->nslices,
                                                                                        bit_matrix->ngroups,
                                                                                        x_type_size,
                                                                                        bit_matrix->slice_size,
                                                                                        d_bit_matrix_row_id,
                                                                                        d_bit_matrix_group_slice_mask,
                                                                                        d_bit_matrix_reordered_slice_idx,
                                                                                        d_bit_matrix_group_size_offset,
                                                                                        slice_per_group,
                                                                                        d_mask_x,
                                                                                        d_colidx_x,
                                                                                        d_nnzx,
                                                                                        d_mask_y,
                                                                                        d_colidx_y,
                                                                                        d_nnzy,
                                                                                        d_mask_res,
                                                                                        d_seg_nnz_x,
                                                                                        d_seg_nnz_y);
#endif
            cudaDeviceSynchronize();
            int nnzx_tmp = (*nnzx);
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
            std::swap(d_nnzx, d_nnzy);
            std::swap(d_mask_x, d_mask_y);
            std::swap(d_colidx_x, d_colidx_y);
            std::swap(d_seg_nnz_x, d_seg_nnz_y);
          }
          else
          {
            num_blocks = (bit_matrix->ngroups + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
#if SLICE_SIZE == 8
            group_bit_spmv_gpu_tensor_kernel_block8_unsorted_v3<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                             bit_matrix->nslices,
                                                                                             bit_matrix->ngroups,
                                                                                             x_type_size,
                                                                                             bit_matrix->slice_size,
                                                                                             d_bit_matrix_row_id,
                                                                                             d_bit_matrix_group_slice_mask,
                                                                                             d_bit_matrix_reordered_slice_idx,
                                                                                             d_bit_matrix_group_size_offset,
                                                                                             slice_per_group,
                                                                                             d_mask_x,
                                                                                             d_mask_y,
                                                                                             d_nnzy,
                                                                                             d_mask_res);
#else
        group_bit_spmv_gpu_tensor_kernel_block16_unsorted_v3<<<num_blocks, num_threads>>>(bit_matrix->ncolumns,
                                                                                          bit_matrix->nslices,
                                                                                          bit_matrix->ngroups,
                                                                                          x_type_size,
                                                                                          bit_matrix->slice_size,
                                                                                          d_bit_matrix_row_id,
                                                                                          d_bit_matrix_group_slice_mask,
                                                                                          d_bit_matrix_reordered_slice_idx,
                                                                                          d_bit_matrix_group_size_offset,
                                                                                          slice_per_group,
                                                                                          d_mask_x,
                                                                                          d_mask_y,
                                                                                          d_nnzy,
                                                                                          d_mask_res);
#endif
            cudaDeviceSynchronize();
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
            if ((*nnzx) < switch_to_spmv)
            {
              cudaMemset(d_counter, 0, sizeof(int));
              // spmspv kernel in the next iteration, generate the colidx for x
              num_threads = WARP_PER_BLOCK * WARP_SIZE;
              num_blocks = (mask_y_size + num_threads - 1) / num_threads;

              copy_dense_y_to_sparse_x_kernel<<<num_blocks, num_threads>>>(mask_y_size,
                                                                           d_mask_y,
                                                                           d_colidx_x,
                                                                           d_counter);
              cudaDeviceSynchronize();
            }
            std::swap(d_mask_x, d_mask_y);
            std::swap(d_nnzx, d_nnzy);
            std::swap(d_seg_nnz_x, d_counter);
          }
          (*num_iter)++;
        }
        gettimeofday(&t2, NULL);
        // printf("9:%d\n", cnt);
#ifdef POWER
        (*nnzx) = 1;
      }
      sleep(5);
      time_log("../../power/BFS/time");
    }
#endif
    (*bfs_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    cudaMemcpy(mask_res, d_mask_res, mask_y_size * sizeof(int), cudaMemcpyDeviceToHost);
    (*visited_edges) = get_visit_edges(csr_matrix, mask_res, mask_y_size);

    // if (report)
    //   printf("Tensor Group BFS, source = %i, iter = %i, runtime = %.2f ms\n", start_vertex, (*num_iter), (*bfs_time));
  }
  cudaFree(d_bit_matrix_row_id);
  cudaFree(d_bit_matrix_group_slice_mask);
  cudaFree(d_bit_matrix_reordered_slice_idx);
  cudaFree(d_bit_matrix_group_size_offset);
  cudaFree(d_mask_x);
  cudaFree(d_colidx_x);
  cudaFree(d_nnzx);
  cudaFree(d_mask_y);
  cudaFree(d_mask_res);
  cudaFree(d_colidx_y);
  cudaFree(d_nnzy);
  if (balanced)
  {
    cudaFree(d_bit_matrix_group_idx);
    cudaFree(d_bit_matrix_long_group_offset);
  }
  cudaFree(d_long_group_id);
  cudaFree(d_long_group_idx);
  cudaFree(d_seg_nnz_x);
  cudaFree(d_seg_nnz_y);
  cudaFree(d_counter);
  cudaFree(d_total_groups);

  free(mask_x);
  free(mask_y);
  free(colidx_y);
  free(mask_res);
}

#endif
