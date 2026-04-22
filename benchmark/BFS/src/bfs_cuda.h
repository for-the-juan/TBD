#ifndef BFS_CUDA_H
#define BFS_CUDA_H

#include "common.h"
#include "sparse_matrix.h"
#include "sorting_utils.h"
#include "utils.h"
#include "bfs_cuda_kernel.h"
#include "bfs_ref.h"
#include "spmv_cuda.h"

void sellcs_preprocess(const SparseMatrixCSR *csr_matrix, SparseMatrixSELLCS *sellcs_matrix, bool sort_flag, size_t *size_of_matrix, int *vop_size, size_t *sellcs_mem)
{
    int padded_size;
    int *rows_size;

    if (sort_flag)
    {
        sellcs_matrix->row_order = sort_by_1st_colidx(csr_matrix->row_pointers, csr_matrix->column_indices, csr_matrix->nrows);
        rows_size = get_rows_size_sorted(sellcs_matrix->row_order, csr_matrix->row_pointers, csr_matrix->nrows, &padded_size);
        get_order_by_row_size_radix_sorted(sellcs_matrix->row_order, rows_size, csr_matrix->nrows, sellcs_matrix->sigma);
    }
    else
    {
        rows_size = get_rows_size(csr_matrix->row_pointers, csr_matrix->nrows, &padded_size);
        sellcs_matrix->row_order = get_order_by_row_size_radix(rows_size, csr_matrix->nrows, sellcs_matrix->sigma);
    }

#if defined(ENABLE_DFC)
    convert_csr_to_sellcs_dfc(csr_matrix, sellcs_matrix, rows_size, sellcs_matrix->row_order, 0, size_of_matrix, vop_size);
#else
    convert_csr_to_sellcs(csr_matrix, sellcs_matrix, rows_size, sellcs_matrix->row_order, 0, size_of_matrix, vop_size, sellcs_mem);
#endif

    free(rows_size);
}
int get_start_index(int *row_order, int nrows)
{
    for (int i = 0; i < nrows; i++)
    {
        if (row_order[i] == 0)
        {
            return i;
        }
    }
    return -1;
}

void bfs_cuda(SparseMatrixCSR *csr_matrix,
              SparseMatrixSELLCS *sellcs_matrix,
              elem_t *bfs_x,
              int *colidx_x,
              int *nnzx,
              size_t size_of_matrix,
              int vop_size,
              int *num_iter,
              int *num_vex,
              double *bfs_time,
              bool bit_flag,
              bool sort_flag,
              bool record_run)
{
    size_t align_size = 2048;

    struct timeval t1, t2;
    // allocate bfs_y
    elem_t *bfs_y = (elem_t *)aligned_alloc(align_size, csr_matrix->nrows * sizeof(elem_t));
    memset(bfs_y, 0, csr_matrix->nrows * sizeof(elem_t));
    int *colidx_y = (int *)aligned_alloc(align_size, csr_matrix->nrows * sizeof(int));
    memset(colidx_y, 0, csr_matrix->nrows * sizeof(int));
    int nnzy = 0;

    // build bucket
    int *bucket = (int *)aligned_alloc(align_size, csr_matrix->ncolumns * sizeof(int));
    memset(bucket, 0, csr_matrix->ncolumns * sizeof(int));

    // // transfer data to device
    elem_t *d_sellcs_matrix_Val;
    int *d_sellcs_matrix_Colidx;
    int *d_sellcs_matrix_slice_widths;
    int *d_sellcs_matrix_slice_pointers;
    int *d_sellcs_matrix_slice_widths_pointers;
    int *d_sellcs_matrix_row_order;
    int *d_sellcs_matrix_vop_pointers;
    uint8_t *d_sellcs_matrix_vop_lengths;
    int *d_bucket;

    cudaMalloc((void **)&d_sellcs_matrix_Val, sizeof(elem_t) * size_of_matrix);
    cudaMemcpy(d_sellcs_matrix_Val, sellcs_matrix->values, sizeof(elem_t) * size_of_matrix, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_Colidx, sizeof(int) * size_of_matrix);
    cudaMemcpy(d_sellcs_matrix_Colidx, sellcs_matrix->column_indices, sizeof(int) * size_of_matrix, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_slice_widths, sizeof(int) * sellcs_matrix->nslices);
    cudaMemcpy(d_sellcs_matrix_slice_widths, sellcs_matrix->slice_widths, sizeof(int) * sellcs_matrix->nslices, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_slice_pointers, sizeof(int) * (sellcs_matrix->nslices + 1));
    cudaMemcpy(d_sellcs_matrix_slice_pointers, sellcs_matrix->slice_pointers, sizeof(int) * (sellcs_matrix->nslices + 1), cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_slice_widths_pointers, sizeof(int) * (sellcs_matrix->nslices + 1));
    cudaMemcpy(d_sellcs_matrix_slice_widths_pointers, sellcs_matrix->slice_widths_pointers, sizeof(int) * (sellcs_matrix->nslices + 1), cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_row_order, sizeof(int) * sellcs_matrix->nrows);
    cudaMemcpy(d_sellcs_matrix_row_order, sellcs_matrix->row_order, sizeof(int) * sellcs_matrix->nrows, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_vop_pointers, sizeof(int) * (sellcs_matrix->nslices + 1));
    // cudaMemcpy(d_sellcs_matrix_vop_pointers, sellcs_matrix->vop_pointers, sizeof(int) * (sellcs_matrix->nslices + 1), cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_vop_lengths, sizeof(uint8_t) * vop_size);
    // cudaMemcpy(d_sellcs_matrix_vop_lengths, sellcs_matrix->vop_lengths, sizeof(uint8_t) * vop_size, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_bucket, sizeof(int) * sellcs_matrix->ncolumns);
    cudaMemset(d_bucket, 0, sizeof(int) * sellcs_matrix->ncolumns);

    int *d_sellcs_matrix_vop_max_index;
    int *d_sellcs_matrix_vop_min_index;
    int *d_sellcs_matrix_slice_max_index;
    int *d_sellcs_matrix_slice_min_index;
    cudaMalloc((void **)&d_sellcs_matrix_vop_max_index, sizeof(int) * vop_size);
    cudaMemcpy(d_sellcs_matrix_vop_max_index, sellcs_matrix->vop_max_index, sizeof(int) * vop_size, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_vop_min_index, sizeof(int) * vop_size);
    cudaMemcpy(d_sellcs_matrix_vop_min_index, sellcs_matrix->vop_min_index, sizeof(int) * vop_size, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_slice_max_index, sizeof(int) * sellcs_matrix->nslices);
    cudaMemcpy(d_sellcs_matrix_slice_max_index, sellcs_matrix->slice_max_index, sizeof(int) * sellcs_matrix->nslices, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_sellcs_matrix_slice_min_index, sizeof(int) * sellcs_matrix->nslices);
    cudaMemcpy(d_sellcs_matrix_slice_min_index, sellcs_matrix->slice_min_index, sizeof(int) * sellcs_matrix->nslices, cudaMemcpyHostToDevice);

    elem_t *d_bfs_x;
    elem_t *d_bfs_y;
    int *d_colidx_x;
    int *d_colidx_y;
    int *d_nnzx;
    int *d_nnzy;

    cudaMalloc((void **)&d_bfs_x, sizeof(elem_t) * sellcs_matrix->ncolumns);
    cudaMemcpy(d_bfs_x, bfs_x, sizeof(elem_t) * sellcs_matrix->ncolumns, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_colidx_x, sizeof(int) * sellcs_matrix->ncolumns);
    cudaMemcpy(d_colidx_x, colidx_x, sizeof(int) * sellcs_matrix->ncolumns, cudaMemcpyHostToDevice);

    cudaMalloc((void **)&d_bfs_y, sizeof(elem_t) * sellcs_matrix->nrows);
    cudaMalloc((void **)&d_colidx_y, sizeof(int) * sellcs_matrix->nrows);
    cudaMemset(d_colidx_y, 0, sizeof(int) * sellcs_matrix->nrows);

    cudaMalloc((void **)&d_nnzx, sizeof(int));
    cudaMemcpy(d_nnzx, nnzx, sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_nnzy, sizeof(int));

    unsigned int *mask = (unsigned int *)aligned_alloc(align_size, sellcs_matrix->nslices * sizeof(unsigned int));
    memset(mask, 0, sellcs_matrix->nslices * sizeof(unsigned int));
    int stidx = get_start_index(sellcs_matrix->row_order, sellcs_matrix->nrows);
    int start_pos = stidx / 32;
    unsigned int t = 1;
    mask[start_pos] = (t << (31 - (stidx % 32)));

    unsigned int *d_mask;
    cudaMalloc((void **)&d_mask, sellcs_matrix->nslices * sizeof(unsigned int));
    cudaMemcpy(d_mask, mask, sellcs_matrix->nslices * sizeof(unsigned int), cudaMemcpyHostToDevice);
    unsigned int *d_x_mask;
    unsigned int *d_y_mask;
    int x_mask_size = (sellcs_matrix->ncolumns + 31) / 32;
    int y_mask_size = (sellcs_matrix->nrows + 31) / 32;
    unsigned int *x_mask = (unsigned int *)malloc(x_mask_size * sizeof(unsigned int));
    memset(x_mask, 0, x_mask_size * sizeof(unsigned int));
    x_mask[0] |= 0x1 << 31;
    cudaMalloc((void **)&d_x_mask, x_mask_size * sizeof(unsigned int));
    cudaMemcpy(d_x_mask, x_mask, x_mask_size * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMalloc((void **)&d_y_mask, y_mask_size * sizeof(unsigned int));

    int num_blocks;
    int num_threads;

    num_blocks = (sellcs_matrix->nslices + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
    num_threads = WARP_PER_BLOCK * WARP_SIZE;

    // // printf("num_blocks = %i, num_thread = %i\n", num_blocks, num_threads);

    const int switch_to_spmv = sellcs_matrix->nrows  <= 1e6 ? sellcs_matrix->nrows * 0.003 : sellcs_matrix->nrows * 0.00004;
    char *mode;
    char *last_mode = NULL;

    int x_max = 0;
    int x_min = sellcs_matrix->ncolumns;
    int *d_x_max;
    int *d_x_min;
    cudaMalloc((void **)&d_x_max, sizeof(int));
    cudaMalloc((void **)&d_x_min, sizeof(int));
    cudaMemcpy(d_x_max, &x_max, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x_min, &x_min, sizeof(int), cudaMemcpyHostToDevice);

    struct timeval t_start, t_end;
    double time_find = 0;
    // double time_kernel = 0;
    double time_copy = 0;
    double time_spmv_kernel = 0;
    double time_unvisited = 0;

    double *time_kernel = (double *)malloc(sellcs_matrix->nrows * sizeof(double));
    int *vertex = (int *)malloc(sellcs_matrix->nrows * sizeof(int));
    memset(time_kernel, 0, sellcs_matrix->nrows * sizeof(double));
    memset(vertex, 0, sellcs_matrix->nrows * sizeof(int));

    

    gettimeofday(&t1, NULL);

    do
    {
        cudaMemset(d_nnzy, 0, sizeof(int));

#if ISMASK
        cudaMemset(d_y_mask, 0, y_mask_size * sizeof(unsigned int));
#else
        cudaMemset(d_bfs_y, 0.0, sizeof(elem_t) * sellcs_matrix->nrows);
        cudaMemset(d_colidx_y, 0, sizeof(int) * sellcs_matrix->nrows);
#endif

        if (*nnzx < switch_to_spmv)
        {
            mode = "spmspv";
            if (record_run)
            {
                gettimeofday(&t_start, NULL);
            }

#if ISMASK
            // sellcs_spmspv_cuda_kernel_mask<<<num_blocks, num_threads>>>(sellcs_matrix->nrows,
            //                                                             sellcs_matrix->nslices,
            //                                                             sellcs_matrix->C,
            //                                                             d_sellcs_matrix_Colidx,
            //                                                             d_sellcs_matrix_row_order,
            //                                                             d_sellcs_matrix_slice_pointers,
            //                                                             d_sellcs_matrix_slice_widths,
            //                                                             d_sellcs_matrix_slice_widths_pointers,
            //                                                             d_sellcs_matrix_vop_lengths,
            //                                                             d_sellcs_matrix_vop_pointers,
            //                                                             d_bucket,
            //                                                             d_colidx_x,
            //                                                             d_nnzx,
            //                                                             d_colidx_y,
            //                                                             d_nnzy,
            //                                                             d_mask);

            num_threads = WARP_PER_BLOCK * WARP_SIZE;
            num_blocks = ((*nnzx) + num_threads - 1) / num_threads;
            find_max_min_cuda_kernel<<<num_blocks, num_threads>>>(d_colidx_x,
                                                                  d_nnzx,
                                                                  d_x_max,
                                                                  d_x_min);

            // if (record_run){
            //     gettimeofday(&t_end, NULL);
            //     time_find = (t_end.tv_sec - t_start.tv_sec) * 1000.0 + (t_end.tv_usec - t_start.tv_usec) / 1000.0;
            //     printf("Find min and max, runtime = %.3f\n", time_find);
            //     }
            if (record_run)
            {
                gettimeofday(&t_start, NULL);
            }

            num_blocks = (sellcs_matrix->nslices + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
            sellcs_spmspv_bypass_cuda_kernel_mask<<<num_blocks, num_threads>>>(sellcs_matrix->nrows,
                                                                               sellcs_matrix->nslices,
                                                                               sellcs_matrix->C,
                                                                               d_sellcs_matrix_Colidx,
                                                                               d_sellcs_matrix_row_order,
                                                                               d_sellcs_matrix_slice_pointers,
                                                                               d_sellcs_matrix_slice_widths,
                                                                               d_sellcs_matrix_slice_widths_pointers,
                                                                               d_sellcs_matrix_vop_lengths,
                                                                               d_sellcs_matrix_vop_pointers,
                                                                               d_bucket,
                                                                               d_sellcs_matrix_vop_max_index,
                                                                               d_sellcs_matrix_vop_min_index,
                                                                               d_sellcs_matrix_slice_max_index,
                                                                               d_sellcs_matrix_slice_min_index,
                                                                               d_colidx_x,
                                                                               d_nnzx,
                                                                               d_x_max,
                                                                               d_x_min,
                                                                               d_colidx_y,
                                                                               d_nnzy,
                                                                               d_mask);

#else
            sellcs_spmspv_cuda_kernel<<<num_blocks, num_threads>>>(sellcs_matrix->nrows,
                                                                   sellcs_matrix->nslices,
                                                                   sellcs_matrix->C,
                                                                   d_sellcs_matrix_Val,
                                                                   d_sellcs_matrix_Colidx,
                                                                   d_sellcs_matrix_row_order,
                                                                   d_sellcs_matrix_slice_pointers,
                                                                   d_sellcs_matrix_slice_widths,
                                                                   d_sellcs_matrix_slice_widths_pointers,
                                                                   d_sellcs_matrix_vop_lengths,
                                                                   d_sellcs_matrix_vop_pointers,
                                                                   d_bucket,
                                                                   d_bfs_x,
                                                                   d_colidx_x,
                                                                   d_nnzx,
                                                                   d_bfs_y,
                                                                   d_colidx_y,
                                                                   d_nnzy,
                                                                   d_mask);
#endif
            cudaDeviceSynchronize();
            if (record_run)
            {
                gettimeofday(&t_end, NULL);
                time_kernel[*num_iter] = (t_end.tv_sec - t_start.tv_sec) * 1000.0 + (t_end.tv_usec - t_start.tv_usec) / 1000.0;
                vertex[*num_iter] = *nnzx;
                printf("SpMSpV kernel, runtime = %.3f\n", time_kernel[*num_iter]);
            }

            if (record_run)
            {
                gettimeofday(&t_start, NULL);
            }
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);

            // Swap the pointers if the mode of the next iteration is spmspv
            if ((*nnzx) < switch_to_spmv)    
            {
                std::swap(d_bfs_x, d_bfs_y);
                std::swap(d_colidx_x, d_colidx_y);
                std::swap(d_nnzx, d_nnzy);
                std::swap(d_x_mask, d_y_mask);
            }
            else{ //scatter y to dense x
                num_threads = WARP_PER_BLOCK * WARP_SIZE;
                num_blocks = ((*nnzx) + num_threads - 1) / num_threads;
                copy_sparse_y_to_dense_x_kernel<<<num_blocks, num_threads>>>(d_bfs_x,
                                                                            d_colidx_x,
                                                                            d_x_mask,
                                                                            d_bfs_y,
                                                                            d_colidx_y,
                                                                            d_y_mask,
                                                                            d_nnzx,
                                                                            d_nnzy,
                                                                            switch_to_spmv);
                cudaDeviceSynchronize();
                std::swap(d_nnzx, d_nnzy);
            }
            if (record_run)
            {
                gettimeofday(&t_end, NULL);
                time_copy = (t_end.tv_sec - t_start.tv_sec) * 1000.0 + (t_end.tv_usec - t_start.tv_usec) / 1000.0;
                printf("%.3f\n", time_copy);
            }
            last_mode = mode;
        }
        else
        {
            mode = "spmv";
#if ISMASK
            if (record_run)
            {
                gettimeofday(&t_start, NULL);
            }
            num_blocks = (sellcs_matrix->nslices + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
            num_threads = WARP_PER_BLOCK * WARP_SIZE;
            sellcs_spmv_cuda_kernel_mask<<<num_blocks, num_threads>>>(sellcs_matrix->nrows,
                                                                      sellcs_matrix->nslices,
                                                                      sellcs_matrix->C,
                                                                      d_sellcs_matrix_Colidx,
                                                                      d_sellcs_matrix_row_order,
                                                                      d_sellcs_matrix_slice_pointers,
                                                                      d_sellcs_matrix_slice_widths,
                                                                      d_sellcs_matrix_slice_widths_pointers,
                                                                      d_sellcs_matrix_vop_lengths,
                                                                      d_sellcs_matrix_vop_pointers,
                                                                      d_x_mask,
                                                                      d_nnzx,
                                                                      d_y_mask,
                                                                      d_nnzy,
                                                                      d_mask);
#else
            sellcs_spmv_cuda_kernel<<<num_blocks, num_threads>>>(sellcs_matrix->nrows,
                                                                 sellcs_matrix->nslices,
                                                                 sellcs_matrix->C,
                                                                 d_sellcs_matrix_Val,
                                                                 d_sellcs_matrix_Colidx,
                                                                 d_sellcs_matrix_row_order,
                                                                 d_sellcs_matrix_slice_pointers,
                                                                 d_sellcs_matrix_slice_widths,
                                                                 d_sellcs_matrix_slice_widths_pointers,
                                                                 d_sellcs_matrix_vop_lengths,
                                                                 d_sellcs_matrix_vop_pointers,
                                                                 d_bfs_x,
                                                                 d_nnzx,
                                                                 d_bfs_y,
                                                                 d_nnzy,
                                                                 d_mask);
#endif

            cudaDeviceSynchronize();
            if (record_run){
                gettimeofday(&t_end, NULL);
                time_kernel[*num_iter] = (t_end.tv_sec - t_start.tv_sec) * 1000.0 + (t_end.tv_usec - t_start.tv_usec) / 1000.0;
                vertex[*num_iter] = *nnzx;
                time_spmv_kernel += (t_end.tv_sec - t_start.tv_sec) * 1000.0 + (t_end.tv_usec - t_start.tv_usec) / 1000.0;
                // printf("SpMV kernel, runtime = %.3f\n", time_kernel[*num_iter]);
            }

            // if(record_run){
            //     gettimeofday(&t_start, NULL);
            // }
            cudaMemcpy(nnzx, d_nnzy, sizeof(int), cudaMemcpyDeviceToHost);


            // Swap the pointers for the next iteration if the next mode is spmv
            if (*nnzx >= switch_to_spmv)
            {
                // gettimeofday(&t_start, NULL);
                std::swap(d_bfs_x, d_bfs_y);
                std::swap(d_colidx_x, d_colidx_y);
                std::swap(d_nnzx, d_nnzy);
                std::swap(d_x_mask, d_y_mask);
                // gettimeofday(&t_end, NULL);
                // double t_swap = (t_end.tv_sec - t_start.tv_sec) * 1000.0 + (t_end.tv_usec - t_start.tv_usec) / 1000.0;
                // printf("swap time = %.5f\n", t_swap);
            }
            else
            {  //copy dense y to sparse x
                num_threads = WARP_PER_BLOCK * WARP_SIZE;
                num_blocks = (sellcs_matrix->nrows  + num_threads - 1)/ num_threads;
                copy_dense_y_to_sparse_x_kernel<<<num_blocks, num_threads>>>(d_bfs_x,
                                                                      d_colidx_x,
                                                                      d_x_mask,
                                                                      d_bfs_y,
                                                                      d_colidx_y,
                                                                      d_y_mask,
                                                                      d_nnzx,
                                                                      d_nnzy,
                                                                      sellcs_matrix->nrows);

                cudaDeviceSynchronize();
                // std::swap(d_nnzx, d_nnzy);
            }
            if (record_run)
            {
                gettimeofday(&t_end, NULL);
                time_kernel[*num_iter] = (t_end.tv_sec - t_start.tv_sec) * 1000.0 + (t_end.tv_usec - t_start.tv_usec) / 1000.0;
                vertex[*num_iter] = *nnzx;
                // time_copy = (t_end.tv_sec - t_start.tv_sec) * 1000.0 + (t_end.tv_usec - t_start.tv_usec) / 1000.0;
                // printf("SpMV kernel, runtime = %.3f\n", time_kernel[*num_iter]);
            }
        }


        printf("mode = %s, nnzx = %i\n", mode, (*nnzx));

        (*num_vex) += (*nnzx);
        (*num_iter)++;

    } while ((*nnzx) != 0);

    gettimeofday(&t2, NULL);
    (*bfs_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    if (record_run)
        printf("bfs test, spmv kernel runtime = %.3f ms, unvisited = %.3f ms\n", time_spmv_kernel, time_unvisited);



    // Free device memory
    cudaFree(d_sellcs_matrix_Val);
    cudaFree(d_sellcs_matrix_Colidx);
    cudaFree(d_sellcs_matrix_slice_widths);
    cudaFree(d_sellcs_matrix_slice_pointers);
    cudaFree(d_sellcs_matrix_slice_widths_pointers);
    cudaFree(d_sellcs_matrix_row_order);
    cudaFree(d_sellcs_matrix_vop_pointers);
    cudaFree(d_sellcs_matrix_vop_lengths);
    cudaFree(d_bucket);
    cudaFree(d_sellcs_matrix_vop_max_index);
    cudaFree(d_sellcs_matrix_vop_min_index);
    cudaFree(d_sellcs_matrix_slice_max_index);
    cudaFree(d_sellcs_matrix_slice_min_index);
    cudaFree(d_bfs_x);
    cudaFree(d_bfs_y);
    cudaFree(d_colidx_x);
    cudaFree(d_colidx_y);
    cudaFree(d_mask);
    cudaFree(d_x_mask);
    cudaFree(d_y_mask);
    cudaFree(d_nnzx);
    cudaFree(d_nnzy);
    cudaFree(d_x_max);
    cudaFree(d_x_min);
    free(bfs_y);
    free(colidx_y);
    free(bucket);
    free(mask);
    free(x_mask);
}

#endif