#ifndef BIT_BFS_TENSOR_H
#define BIT_BFS_TENSOR_H

#include "common.h"
#include "sparse_matrix.h"
#include "bit_bfs_tensor_kernel.h"
#include "group_bit_bfs_kernel.h"
#include "bit_spmv_ref.h"

void run_bit_bfs_tensor_cc(SparseMatrixCSR *csr_matrix,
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
  printf("run bit bfs using cc mma \n");
  struct timeval t1, t2;
  int mask_type_size = sizeof(MASK_TYPE) * 8;
  int start_vertex = colidx_x[0];

  int mask_x_size = (bit_matrix->ncolumns + mask_type_size - 1) / mask_type_size;
  MASK_TYPE *mask_x = (MASK_TYPE *)malloc(mask_x_size * sizeof(MASK_TYPE));
  memset(mask_x, 0, mask_x_size * sizeof(MASK_TYPE));
  mask_x[start_vertex / mask_type_size] |= ((MASK_TYPE)1) << (mask_type_size - 1 - (start_vertex % mask_type_size));

  int mask_y_size = (bit_matrix->nrows + mask_type_size - 1) / mask_type_size;
  MASK_TYPE *mask_y = (MASK_TYPE *)malloc(mask_y_size * sizeof(MASK_TYPE));
  memset(mask_y, 0, mask_y_size * sizeof(MASK_TYPE));

  int nnzy = 0;
  int *colidx_y = (int *)malloc(bit_matrix->nrows * sizeof(int));

  MASK_TYPE *mask_res = (MASK_TYPE *)malloc(mask_y_size * sizeof(MASK_TYPE));
  memset(mask_res, 0, mask_y_size * sizeof(MASK_TYPE));
  mask_res[start_vertex / mask_type_size] |= ((MASK_TYPE)1) << (mask_type_size - 1 - (start_vertex % mask_type_size));

  colidx_x[0] = colidx_x[0] / mask_type_size;

  EDGE_TYPE row_sum = bit_matrix->slice_length_offset[bit_matrix->nslices];

  EDGE_TYPE *d_bit_matrix_slice_length_offset;
  int *d_bit_matrix_row_id;
  MASK_TYPE *d_bit_matrix_slice_mask;
  MASK_TYPE *d_mask_x;
  int *d_colidx_x;
  int *d_nnzx;
  MASK_TYPE *d_mask_y;
  int *d_colidx_y;
  MASK_TYPE *d_mask_res;
  int *d_nnzy;

  cudaMalloc((void **)&d_bit_matrix_slice_length_offset, sizeof(EDGE_TYPE) * (bit_matrix->nslices + 1));
  cudaMemcpy(d_bit_matrix_slice_length_offset, bit_matrix->slice_length_offset, sizeof(EDGE_TYPE) * (bit_matrix->nslices + 1), cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_bit_matrix_row_id, sizeof(int) * bit_matrix->slice_length_offset[bit_matrix->nslices]);
  cudaMemcpy(d_bit_matrix_row_id, bit_matrix->row_id, sizeof(int) * bit_matrix->slice_length_offset[bit_matrix->nslices], cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_bit_matrix_slice_mask, sizeof(MASK_TYPE) * bit_matrix->slice_length_offset[bit_matrix->nslices]);
  cudaMemcpy(d_bit_matrix_slice_mask, bit_matrix->slice_mask, sizeof(MASK_TYPE) * bit_matrix->slice_length_offset[bit_matrix->nslices], cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_mask_x, sizeof(MASK_TYPE) * mask_x_size);
  cudaMemcpy(d_mask_x, mask_x, sizeof(MASK_TYPE) * mask_x_size, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_colidx_x, sizeof(int) * bit_matrix->ncolumns);
  cudaMemcpy(d_colidx_x, colidx_x, sizeof(int) * bit_matrix->ncolumns, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_nnzx, sizeof(int));
  cudaMemcpy(d_nnzx, nnzx, sizeof(int), cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_mask_y, sizeof(MASK_TYPE) * mask_y_size);
  cudaMemset(d_mask_y, 0, sizeof(MASK_TYPE) * mask_y_size);

  cudaMalloc((void **)&d_mask_res, sizeof(MASK_TYPE) * mask_y_size);
  cudaMemcpy(d_mask_res, mask_res, sizeof(MASK_TYPE) * mask_y_size, cudaMemcpyHostToDevice);

  cudaMalloc((void **)&d_colidx_y, sizeof(int) * bit_matrix->nrows);
  cudaMalloc((void **)&d_nnzy, sizeof(int));
  cudaMemset(d_nnzy, 0, sizeof(int));

  int num_blocks;  //= (bit_matrix->nslices + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
  int num_threads; // = WARP_PER_BLOCK * WARP_SIZE;

  int switch_to_spmv = bit_matrix->nrows; //<= 1e6 ? bit_matrix->nrows * 0.003 : bit_matrix->nrows * 0.0005;
  int *d_counter;
  cudaMalloc((void **)&d_counter, sizeof(int));
  int seg_nnz_x = *nnzx;
  int *d_seg_nnz_x;
  int *d_seg_nnz_y;
  cudaMalloc((void **)&d_seg_nnz_x, sizeof(int));
  cudaMalloc((void **)&d_seg_nnz_y, sizeof(int));
  cudaMemcpy(d_seg_nnz_x, nnzx, sizeof(int), cudaMemcpyHostToDevice);
  cudaMemset(d_seg_nnz_y, 0, sizeof(int));

  gettimeofday(&t1, NULL);
#ifdef POWER
  if (times == 0)
  {
    time_log("../../power/BFS/time");
    for (int j = 0; j < 2000; j++)
    {
      // __asm__ volatile("" ::: "memory");
#endif
      int cnt = 0;
      while ((*nnzx) != 0)
      {
        cnt++;
        cudaMemset(d_mask_y, 0, sizeof(MASK_TYPE) * mask_y_size);
        cudaMemset(d_nnzy, 0, sizeof(int));
        if (*nnzx < switch_to_spmv)
        {
          cudaMemset(d_seg_nnz_y, 0, sizeof(int));
          num_blocks = ((*nnzx) + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
          num_threads = WARP_PER_BLOCK * WARP_SIZE;
          bit_spmspv_tensor_kernel_v3_cc<<<num_blocks, num_threads>>>(bit_matrix->slice_size,
                                                                      mask_type_size,
                                                                      d_bit_matrix_slice_length_offset,
                                                                      d_bit_matrix_row_id,
                                                                      d_bit_matrix_slice_mask,
                                                                      d_mask_x,
                                                                      d_colidx_x,
                                                                      d_nnzx,
                                                                      d_mask_y,
                                                                      d_colidx_y,
                                                                      d_nnzy,
                                                                      d_mask_res);
          //  d_seg_nnz_x,
          //  d_seg_nnz_y);
          cudaDeviceSynchronize();
          cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);
          std::swap(d_nnzx, d_nnzy);
          std::swap(d_mask_x, d_mask_y);
          std::swap(d_colidx_x, d_colidx_y);
          std::swap(d_seg_nnz_x, d_seg_nnz_y);
        }
        else
        {
          num_blocks = (bit_matrix->nslices + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
          num_threads = WARP_PER_BLOCK * WARP_SIZE;
          bit_spmv_tensor_kernel_v2_cc<<<num_blocks, num_threads>>>(bit_matrix->nslices,
                                                                    mask_type_size,
                                                                    bit_matrix->slice_size,
                                                                    d_bit_matrix_slice_length_offset,
                                                                    d_bit_matrix_row_id,
                                                                    d_bit_matrix_slice_mask,
                                                                    d_mask_x,
                                                                    d_mask_y,
                                                                    d_nnzy,
                                                                    d_mask_res);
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
      printf("10:%d\n", cnt);
#ifdef POWER
      (*nnzx) = 1;
    }
    sleep(5);
    time_log("../../power/BFS/time");
  }
#endif
  (*bfs_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
  cudaMemcpy(mask_res, d_mask_res, mask_y_size * sizeof(unsigned int), cudaMemcpyDeviceToHost);
  (*visited_edges) = get_visit_edges(csr_matrix, mask_res, mask_y_size);
  // if (report)
  //   printf("Tensor Blocked BFS, iter = %i, runtime = %.2f ms\n", (*num_iter), (*bfs_time));

  cudaFree(d_bit_matrix_slice_length_offset);
  cudaFree(d_bit_matrix_row_id);
  cudaFree(d_bit_matrix_slice_mask);
  cudaFree(d_mask_x);
  cudaFree(d_colidx_x);
  cudaFree(d_nnzx);
  cudaFree(d_mask_y);
  cudaFree(d_colidx_y);
  cudaFree(d_mask_res);
  cudaFree(d_nnzy);
  cudaFree(d_counter);
  cudaFree(d_seg_nnz_x);
  cudaFree(d_seg_nnz_y);
  free(mask_x);
  free(mask_y);
  free(mask_res);
  free(colidx_y);
}

#endif