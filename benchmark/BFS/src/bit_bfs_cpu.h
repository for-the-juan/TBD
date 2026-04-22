#ifndef BIT_BFS_CPU_H
#define BIT_BFS_CPU_H

#include "bit_bfs_cpu_kernel.h"
#include "bfs_ref.h"
#include "bit_spmv_ref.h"

void run_bit_bfs_cpu(SparseMatrixCSR *csr_matrix,
                     SparseMatrixBIT *bit_matrix,
                     int *colidx_x,
                     int *nnzx,
                     int *num_iter,
                     double *bfs_time)
{
    int mask_type_size = sizeof(MASK_TYPE) * 8;

    int mask_x_size = (bit_matrix->ncolumns + mask_type_size - 1) / mask_type_size;
    MASK_TYPE *mask_x = (MASK_TYPE *)malloc(mask_x_size * sizeof(MASK_TYPE));
    memset(mask_x, 0, mask_x_size * sizeof(MASK_TYPE));
    mask_x[colidx_x[0] / mask_type_size] |= ((MASK_TYPE)1) << (mask_type_size - 1 - (colidx_x[0] % mask_type_size));
    int mask_y_size = (bit_matrix->nrows + mask_type_size - 1) / mask_type_size;
    MASK_TYPE *mask_y = (MASK_TYPE *)malloc(mask_y_size * sizeof(MASK_TYPE));
    int nnzy = 0;
    int *colidx_y = (int *)malloc(bit_matrix->nrows * sizeof(int));

    MASK_TYPE *mask_res = (MASK_TYPE *)malloc(mask_y_size * sizeof(MASK_TYPE));
    memset(mask_res, 0, mask_y_size * sizeof(MASK_TYPE));
    mask_res[colidx_x[0] / mask_type_size] |= ((MASK_TYPE)1) << (mask_type_size - 1 - (colidx_x[0] % mask_type_size));

    struct timeval t1, t2;

    // double test_time = 0;

    // for (int i = 0; i < 100; i ++)
    // {
    //     memset(mask_y, 0, mask_y_size * sizeof(MASK_TYPE));
    //     nnzy = 0;
    //     gettimeofday(&t1, NULL);
    //     bit_spmv_cpu_kernel(bit_matrix, mask_x, mask_y, &nnzy, mask_res);
    //     // bit_spmspv_cpu_kernel(bit_matrix, mask_x, colidx_x, nnzx, mask_y, colidx_y, &nnzy, mask_res);
    //     gettimeofday(&t2, NULL);
    //     test_time += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    // }

    // test_time /= 100;
    // // bit CSR-SpMV reference
    // double ref_time = 0;
    // int verify = bit_verify(csr_matrix, mask_x, mask_y, mask_y_size, &ref_time);
    // if (verify)
    // {
    //     printf("Check...Pass, test time = %.2f ms, ref time = %.2f ms\n", test_time, ref_time);
    // }

    gettimeofday(&t1, NULL);
    while (*nnzx != 0)
    {
        memset(mask_y, 0, mask_y_size * sizeof(MASK_TYPE));
        nnzy = 0;
        bit_spmv_cpu_kernel(bit_matrix, mask_x, mask_y, &nnzy, mask_res);
        // bit_spmspv_cpu_kernel(bit_matrix, mask_x, colidx_x, nnzx, mask_y, colidx_y, &nnzy, mask_res);
        // printf("iter = %i, nnzy= %i\n", iter, nnzy);
        std::swap(mask_x, mask_y);
        // std::swap(colidx_x, colidx_y);
        *nnzx = nnzy;
        (*num_iter)++;
    }
    gettimeofday(&t2, NULL);
    (*bfs_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    printf("CPU SpMV BFS, iter = %i, time = %.2f ms\n", *num_iter, *bfs_time);

    // char *kernel;
    // int switch_to_spmv = 0;//bit_matrix->nrows <= 1e6 ? bit_matrix->nrows * 0.004 : bit_matrix->nrows * 0.0004;//bit_matrix->nrows * 0.004;
    // gettimeofday(&t1, NULL);
    // while (*nnzx != 0)
    // {
    //     memset(mask_y, 0, mask_y_size * sizeof(MASK_TYPE));
    //     nnzy = 0;
    //     if (*nnzx < switch_to_spmv)
    //     {
    //         kernel = "SpMSpV";
    //         bit_spmspv_cpu_kernel(bit_matrix, mask_x, colidx_x, nnzx, mask_y, colidx_y, &nnzy, mask_res);
    //         *nnzx = nnzy;
    //         if (*nnzx < switch_to_spmv)
    //         {
    //             std::swap(colidx_x, colidx_y);
    //         }
    //         std::swap(mask_x, mask_y);
    //     }
    //     else{
    //         kernel = "SpMV";
    //         bit_spmv_cpu_kernel(bit_matrix, mask_x, mask_y, &nnzy,  mask_res);
    //         // bit_spmv_cpu_par_kernel(bit_matrix, mask_x, mask_y, &nnzy,  mask_res);
    //         *nnzx = nnzy;
    //         if (*nnzx < switch_to_spmv)
    //         {
    //             copy_dense_y_to_sparse_x(mask_y, colidx_y, mask_y_size);
    //             // copy_dense_y_to_sparse_x_par(mask_y, colidx_y, mask_y_size);
    //             std::swap(colidx_x, colidx_y);
    //         }
    //         std::swap(mask_x, mask_y);

    //     }
    //     (*num_iter) ++;
    //     // printf("iter %i, kernel = %s, nnzx = %i\n", *num_iter, kernel, *nnzx);
    // }
    // gettimeofday(&t2, NULL);
    // (*bfs_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    // printf("Run BFS, iter = %i, time = %.2f ms\n", *num_iter, *bfs_time);

    // for (int i = 0; i < mask_y_size; i ++)
    // {
    //     printf("mask %i = %u\n", i, mask_y[i]);
    // }

    // free(mask_x);
    // free(mask_y);
    // free(colidx_y);
    // free(mask_res);
}

#endif