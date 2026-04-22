#ifndef TSET_SPMV_H
#define TSET_SPMV_H

#include "common.h"
#include "sparse_matrix.h"
#include "sorting_utils.h"
#include "utils.h"
#include "spmv_cuda.h"

void test_csr_spmv(SparseMatrixCSR *csr_matrix,
                   elem_t *x,
                   elem_t *y,
                   double *csr_spmv_time)
{
    int *d_csr_ptr;
    int *d_csr_colidx;
    elem_t *d_csr_val;

    cudaMalloc((void **)&d_csr_ptr, (csr_matrix->nrows + 1) * sizeof(int));
    cudaMalloc((void **)&d_csr_colidx, csr_matrix->nnz * sizeof(int));
    cudaMalloc((void **)&d_csr_val, csr_matrix->nnz * sizeof(elem_t));
    cudaMemcpy(d_csr_ptr, csr_matrix->row_pointers, (csr_matrix->nrows + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csr_colidx, csr_matrix->column_indices, (csr_matrix->nnz) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csr_val, csr_matrix->values, (csr_matrix->nnz) * sizeof(elem_t), cudaMemcpyHostToDevice);

    elem_t *d_x;
    elem_t *d_y;
    cudaMalloc((void **)&d_x, sizeof(elem_t) * csr_matrix->ncolumns);
    cudaMemcpy(d_x, x, sizeof(elem_t) * csr_matrix->ncolumns, cudaMemcpyHostToDevice);

    cudaMalloc((void **)&d_y, sizeof(elem_t) * csr_matrix->nrows);

    int num_blocks = (csr_matrix->nrows + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
    int num_threads = WARP_PER_BLOCK * WARP_SIZE;

    struct timeval t1, t2;

    for (int i = 0; i < 500; i++)
    {
        cudaMemset(d_y, 0.0, sizeof(elem_t) * csr_matrix->nrows);
        gettimeofday(&t1, NULL);
        csr_spmv_kernel<<<num_blocks, num_threads>>>(csr_matrix->nrows,
                                                     d_csr_ptr,
                                                     d_csr_val,
                                                     d_csr_colidx,
                                                     d_x,
                                                     d_y);

        cudaDeviceSynchronize();
        gettimeofday(&t2, NULL);
        (*csr_spmv_time) += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    }

    cudaMemcpy(y, d_y, csr_matrix->nrows * sizeof(elem_t), cudaMemcpyDeviceToHost);

    (*csr_spmv_time) /= 500;

    cudaFree(d_csr_colidx);
    cudaFree(d_csr_ptr);
    cudaFree(d_csr_val);
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_sellp_spmv(SparseMatrixSELLP *sellp_matrix,
                     elem_t *x,
                     elem_t *y,
                     double *sellp_spmv_time)

{
    elem_t *d_sellp_val;
    int *d_sellp_colidx;
    size_t *d_sellp_slice_sets;
    size_t *d_sellp_slice_length;
    int num_slices = sellp_matrix->nslices;
    size_t total_nnz = sellp_matrix->slice_sets[num_slices] * sellp_matrix->slice_size;

    cudaMalloc((void **)&d_sellp_slice_sets, (num_slices + 1) * sizeof(size_t));
    cudaMalloc((void **)&d_sellp_colidx, total_nnz * sizeof(int));
    cudaMalloc((void **)&d_sellp_val, total_nnz * sizeof(elem_t));
    cudaMemcpy(d_sellp_slice_sets, sellp_matrix->slice_sets, (num_slices + 1) * sizeof(size_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sellp_colidx, sellp_matrix->column_indices, total_nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sellp_val, sellp_matrix->values, total_nnz * sizeof(elem_t), cudaMemcpyHostToDevice);

    elem_t *d_x;
    elem_t *d_y;
    cudaMalloc((void **)&d_x, sizeof(elem_t) * sellp_matrix->ncolumns);
    cudaMemcpy(d_x, x, sizeof(elem_t) * sellp_matrix->ncolumns, cudaMemcpyHostToDevice);

    cudaMalloc((void **)&d_y, sizeof(elem_t) * sellp_matrix->nrows);

    int block_size = WARP_PER_BLOCK * WARP_SIZE;

    int num_blocks = (sellp_matrix->nrows + block_size - 1) / block_size;
    int num_threads = WARP_PER_BLOCK * WARP_SIZE;

    struct timeval t1, t2;

    for (int i = 0; i < 100; i++)
    {
        cudaMemset(d_y, 0.0, sizeof(elem_t) * sellp_matrix->nrows);
        gettimeofday(&t1, NULL);
        sellp_spmv_kernel<<<num_blocks, num_threads>>>(sellp_matrix->nrows,
                                                       sellp_matrix->slice_size,
                                                       d_sellp_val,
                                                       d_sellp_colidx,
                                                       d_sellp_slice_sets,
                                                       d_x,
                                                       d_y);

        cudaDeviceSynchronize();
        gettimeofday(&t2, NULL);
        (*sellp_spmv_time) += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    }

    cudaMemcpy(y, d_y, sellp_matrix->nrows * sizeof(elem_t), cudaMemcpyDeviceToHost);

    (*sellp_spmv_time) /= 100;

    cudaFree(d_sellp_colidx);
    cudaFree(d_sellp_slice_sets);
    cudaFree(d_sellp_val);
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_sellcs_spmv(SparseMatrixSELLCS *sellcs_matrix,
                      size_t size_of_matrix,
                      elem_t *x,
                      elem_t *y,
                      double *sellcs_spmv_time)

{

    elem_t *d_sellcs_matrix_Val;
    int *d_sellcs_matrix_Colidx;
    int *d_sellcs_matrix_slice_widths;
    int *d_sellcs_matrix_slice_pointers;
    int *d_sellcs_matrix_slice_widths_pointers;
    int *d_sellcs_matrix_row_order;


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

    elem_t *d_x;
    elem_t *d_y;
    cudaMalloc((void **)&d_x, sizeof(elem_t) * sellcs_matrix->ncolumns);
    cudaMemcpy(d_x, x, sizeof(elem_t) * sellcs_matrix->ncolumns, cudaMemcpyHostToDevice);

    cudaMalloc((void **)&d_y, sizeof(elem_t) * sellcs_matrix->nrows);


    int num_blocks = (sellcs_matrix->nrows + sellcs_matrix->C - 1) / sellcs_matrix->C;
    int num_threads = WARP_PER_BLOCK * WARP_SIZE;

    struct timeval t1, t2;

    for (int i = 0; i < 500; i++)
    {
        cudaMemset(d_y, 0.0, sizeof(elem_t) * sellcs_matrix->nrows);
        gettimeofday(&t1, NULL);
        // sellcs_spmv_kernel<<<num_blocks, num_threads>>>(sellcs_matrix->nrows,
        //                                                 sellcs_matrix->C,
        //                                                 d_sellcs_matrix_Val,
        //                                                 d_sellcs_matrix_Colidx,
        //                                                 d_sellcs_matrix_slice_widths,
        //                                                 d_sellcs_matrix_slice_pointers,
        //                                                 d_sellcs_matrix_slice_widths_pointers,
        //                                                 d_sellcs_matrix_row_order,
        //                                                 d_x,
        //                                                 d_y);
        sellcs_spmv_kernel_v2<<<num_blocks, num_threads>>>(sellcs_matrix->nrows,
                                                sellcs_matrix->C,
                                                sellcs_matrix->nslices,
                                                d_sellcs_matrix_Val,
                                                d_sellcs_matrix_Colidx,
                                                d_sellcs_matrix_slice_widths,
                                                d_sellcs_matrix_slice_pointers,
                                                d_sellcs_matrix_slice_widths_pointers,
                                                d_sellcs_matrix_row_order,
                                                d_x,
                                                d_y);


        cudaDeviceSynchronize();
        gettimeofday(&t2, NULL);
        (*sellcs_spmv_time) += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    }

    cudaMemcpy(y, d_y, sellcs_matrix->nrows * sizeof(elem_t), cudaMemcpyDeviceToHost);

    (*sellcs_spmv_time) /= 500;

    cudaFree(d_sellcs_matrix_Val);
    cudaFree(d_sellcs_matrix_Colidx);
    cudaFree(d_sellcs_matrix_slice_widths);
    cudaFree(d_sellcs_matrix_slice_pointers);
    cudaFree(d_sellcs_matrix_slice_widths_pointers);
    cudaFree(d_sellcs_matrix_row_order);
    cudaFree(d_x);
    cudaFree(d_y);


}

#endif