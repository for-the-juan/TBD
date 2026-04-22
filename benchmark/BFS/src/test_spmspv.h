#ifndef TSET_SPMSPV_H
#define TSET_SPMSPV_H

#include "common.h"
#include "sparse_matrix.h"
#include "sorting_utils.h"
#include "utils.h"
#include "spmspv_cuda.h"

void test_csc_spmspv(SparseMatrixCSC *csc_matrix,
                     elem_t *x,
                     int *colidx_x,
                     int nnzx,
                     elem_t *y,
                     double *csc_spmspv_time)
{

    int *d_csc_ptr;
    int *d_csc_rowidx;
    elem_t *d_csc_val;

    cudaMalloc((void **)&d_csc_ptr, (csc_matrix->ncolumns + 1) * sizeof(int));
    cudaMalloc((void **)&d_csc_rowidx, csc_matrix->nnz * sizeof(int));
    cudaMalloc((void **)&d_csc_val, csc_matrix->nnz * sizeof(elem_t));
    cudaMemcpy(d_csc_ptr, csc_matrix->column_pointers, (csc_matrix->ncolumns + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csc_rowidx, csc_matrix->row_indices, (csc_matrix->nnz) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csc_val, csc_matrix->values, (csc_matrix->nnz) * sizeof(elem_t), cudaMemcpyHostToDevice);

    elem_t *d_x;
    int *d_colidx_x;

    elem_t *d_y;
    cudaMalloc((void **)&d_x, sizeof(elem_t) * csc_matrix->ncolumns);
    cudaMalloc((void **)&d_colidx_x, sizeof(int) * csc_matrix->ncolumns);
    cudaMemcpy(d_x, x, sizeof(elem_t) * csc_matrix->ncolumns, cudaMemcpyHostToDevice);
    cudaMemcpy(d_colidx_x, colidx_x, sizeof(int) * csc_matrix->ncolumns, cudaMemcpyHostToDevice);

    cudaMalloc((void **)&d_y, sizeof(elem_t) * csc_matrix->nrows);

    int num_blocks = (nnzx + WARP_PER_BLOCK - 1) / WARP_PER_BLOCK;
    int num_threads = WARP_PER_BLOCK * WARP_SIZE;

    struct timeval t1, t2;

    for (int i = 0; i < 500; i++)
    {
        cudaMemset(d_y, 0.0, sizeof(elem_t) * csc_matrix->nrows);
        gettimeofday(&t1, NULL);
        csc_spmspv_kernel<<<num_blocks, num_threads>>>(csc_matrix->ncolumns,
                                                       d_csc_ptr,
                                                       d_csc_val,
                                                       d_csc_rowidx,
                                                       d_x,
                                                       d_colidx_x,
                                                       nnzx,
                                                       d_y);

        cudaDeviceSynchronize();
        gettimeofday(&t2, NULL);
        (*csc_spmspv_time) += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    }

    cudaMemcpy(y, d_y, csc_matrix->nrows * sizeof(elem_t), cudaMemcpyDeviceToHost);

    (*csc_spmspv_time) /= 500;

    cudaFree(d_csc_rowidx);
    cudaFree(d_csc_ptr);
    cudaFree(d_csc_val);
    cudaFree(d_x);
    cudaFree(d_colidx_x);
    cudaFree(d_y);
}

void test_sellcs_spmspv(SparseMatrixSELLCS *sellcs_matrix,
                        elem_t *x,
                        int *colidx_x,
                        int nnzx,
                        elem_t *y,
                        size_t size_of_matrix,
                        double *sellcs_spmspv_time)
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

    int vop_size = sellcs_matrix->slice_widths_pointers[sellcs_matrix->nslices];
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


    int *bucket = (int *)malloc(sellcs_matrix->ncolumns * sizeof(int));
    memset(bucket, 0, sellcs_matrix->ncolumns * sizeof(int));
    int *d_bucket;
    cudaMalloc((void **)&d_bucket, sizeof(int) * sellcs_matrix->ncolumns);
    cudaMemset(d_bucket, 0, sizeof(int) * sellcs_matrix->ncolumns);


    elem_t *d_x;
    int *d_colidx_x;

    elem_t *d_y;
    cudaMalloc((void **)&d_x, sizeof(elem_t) * sellcs_matrix->ncolumns);
    cudaMalloc((void **)&d_colidx_x, sizeof(int) * sellcs_matrix->ncolumns);
    cudaMemcpy(d_x, x, sizeof(elem_t) * sellcs_matrix->ncolumns, cudaMemcpyHostToDevice);
    cudaMemcpy(d_colidx_x, colidx_x, sizeof(int) * sellcs_matrix->ncolumns, cudaMemcpyHostToDevice);

    cudaMalloc((void **)&d_y, sizeof(elem_t) * sellcs_matrix->nrows);

    int num_blocks = (sellcs_matrix->nrows + sellcs_matrix->C - 1) / sellcs_matrix->C;
    int num_threads = WARP_PER_BLOCK * WARP_SIZE;

    struct timeval t1, t2;

    for (int i = 0; i < 500; i++)
    {
        cudaMemset(d_y, 0.0, sizeof(elem_t) * sellcs_matrix->nrows);
        gettimeofday(&t1, NULL);
        sellcs_spmspv_kernel<<<num_blocks, num_threads>>>(sellcs_matrix->nrows,
                                                          sellcs_matrix->nslices,
                                                          sellcs_matrix->C,
                                                          d_sellcs_matrix_Val,
                                                          d_sellcs_matrix_Colidx,
                                                          d_sellcs_matrix_slice_pointers,
                                                          d_sellcs_matrix_slice_widths,
                                                          d_sellcs_matrix_slice_widths_pointers,
                                                          d_sellcs_matrix_row_order,
                                                          d_bucket,
                                                          d_sellcs_matrix_vop_max_index,
                                                          d_sellcs_matrix_vop_min_index,
                                                          d_sellcs_matrix_slice_max_index,
                                                          d_sellcs_matrix_slice_min_index,
                                                          d_x,
                                                          d_colidx_x,
                                                          nnzx,
                                                          d_y);

        cudaDeviceSynchronize();
        gettimeofday(&t2, NULL);
        (*sellcs_spmspv_time) += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    }

    cudaMemcpy(y, d_y, sellcs_matrix->nrows * sizeof(elem_t), cudaMemcpyDeviceToHost);

    (*sellcs_spmspv_time) /= 500;

    cudaFree(d_sellcs_matrix_Val);
    cudaFree(d_sellcs_matrix_Colidx);
    cudaFree(d_sellcs_matrix_slice_widths);
    cudaFree(d_sellcs_matrix_slice_pointers);
    cudaFree(d_sellcs_matrix_slice_widths_pointers);
    cudaFree(d_sellcs_matrix_row_order);
    cudaFree(d_x);
    cudaFree(d_colidx_x);
    cudaFree(d_y);
    cudaFree(d_bucket);
    cudaFree(d_sellcs_matrix_vop_max_index);
    cudaFree(d_sellcs_matrix_vop_min_index);
    cudaFree(d_sellcs_matrix_slice_max_index);
    cudaFree(d_sellcs_matrix_slice_min_index);

}

#endif