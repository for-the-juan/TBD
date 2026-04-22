#ifndef BIT_BFS_CPU_KERNEL_H
#define BIT_BFS_CPU_KERNEL_H

#include "common.h"
#include "sparse_matrix.h"
#include "sorting_utils.h"
#include "utils.h"



void bit_spmv_cpu_kernel(SparseMatrixBIT *bit_matrix,
                         MASK_TYPE *mask_x,
                         MASK_TYPE *mask_y,
                         int *nnzy,
                         MASK_TYPE *mask_res)
{

    for (int slice_idx = 0; slice_idx < bit_matrix->nslices; slice_idx++)
    {
        if (mask_x[slice_idx]){
            int row_start = bit_matrix->slice_length_offset[slice_idx];
            int row_end = bit_matrix->slice_length_offset[slice_idx + 1];
            for (int rid = row_start; rid < row_end; rid++)
            {
                int row_idx = bit_matrix->row_id[rid];
                MASK_TYPE row_mask = bit_matrix->slice_mask[rid];
                if ((get_bit(mask_res, row_idx) == 0) && (row_mask & mask_x[slice_idx]))
                {
                    (*nnzy)++;
                    set_bit(mask_res, row_idx);
                    set_bit(mask_y, row_idx);
                    // mask_res[row_idx / 32] |= 1U << (31 - (row_idx % 32));
                    // mask_y[row_idx / 32] |= 1U << (31 - (row_idx % 32));
                }
            }
        }
    }
}

void bit_spmv_cpu_par_kernel(SparseMatrixBIT *bit_matrix,
                             MASK_TYPE *mask_x,
                             MASK_TYPE *mask_y,
                             int *nnzy,
                             MASK_TYPE *mask_res)
{
    int mask_type_size = sizeof(MASK_TYPE) * 8;
#pragma omp parallel for
    for (int slice_idx = 0; slice_idx < bit_matrix->nslices; slice_idx++)
    {
        if (mask_x[slice_idx])
        {
            int row_start = bit_matrix->slice_length_offset[slice_idx];
            int row_end = bit_matrix->slice_length_offset[slice_idx + 1];
            for (int rid = row_start; rid < row_end; rid++)
            {
                int row_idx = bit_matrix->row_id[rid];
                MASK_TYPE row_mask = bit_matrix->slice_mask[rid];
                if ((get_bit(mask_res, row_idx) == 0) && (row_mask & mask_x[slice_idx]))
                {
    #pragma omp atomic
                    (*nnzy)++;
    #pragma omp atomic
                    mask_res[row_idx / mask_type_size] |= ((MASK_TYPE) 1) << (mask_type_size - 1 - (row_idx % mask_type_size));
                    // set_bit(mask_res, row_idx);
    #pragma omp atomic
                    mask_y[row_idx / mask_type_size] |= ((MASK_TYPE) 1) << (mask_type_size - 1 - (row_idx % mask_type_size));
                    // set_bit(mask_y, row_idx);
                }
            }
        }
    }
}

void bit_spmspv_cpu_kernel(SparseMatrixBIT *bit_matrix,
                           MASK_TYPE *mask_x,
                           int *colidx_x,
                           int *nnzx,
                           MASK_TYPE *mask_y,
                           int *colidx_y,
                           int *nnzy,
                           MASK_TYPE *mask_res)
{
    for (int i = 0; i < *nnzx; i++)
    {
        int x_col = colidx_x[i];
        int slice_idx = x_col / SLICE_SIZE;
        int row_start = bit_matrix->slice_length_offset[slice_idx];
        int row_end = bit_matrix->slice_length_offset[slice_idx + 1];

        if (mask_x[slice_idx])
        {
            for (int rid = row_start; rid < row_end; rid++)
            {
                int row_idx = bit_matrix->row_id[rid];
                MASK_TYPE row_mask = bit_matrix->slice_mask[rid];
                // if (row_mask & mask_x[slice_idx])
                if ((get_bit(mask_res, row_idx) == 0) && (row_mask & mask_x[slice_idx]))
                {
                    set_bit(mask_res, row_idx);
                    set_bit(mask_y, row_idx);
                    // mask_res[row_idx / 32] |= 1U << (31 - (row_idx % 32));
                    // mask_y[row_idx / 32] |= 1U << (31 - (row_idx % 32));
                    colidx_y[*nnzy] = row_idx;
                    (*nnzy)++;
                }
            }
        }
    }
}

// void bit_balanced_group_spmspv_cpu_kernel(SparseMatrixBIT *bit_matrix,
//                                unsigned int *mask_x,
//                                int *colidx_x,
//                                int *nnzx,
//                                unsigned int *mask_y,
//                                int *colidx_y,
//                                int *nnzy,
//                                unsigned int *mask_res)
// {
//     //Step 1: extract the index of all splitted groups

//     for (int i = 0;  < *nnzx; i ++)
//     {
//         int col = colidx_x[i];
//         for (int j = bit_matrix->long_group_offset[col]; j < )
//     }


// }






void bit_spmspv_cpu_par_kernel(SparseMatrixBIT *bit_matrix,
                               MASK_TYPE *mask_x,
                               int *colidx_x,
                               int *nnzx,
                               MASK_TYPE *mask_y,
                               int *colidx_y,
                               int *nnzy,
                               MASK_TYPE *mask_res)
{
    int mask_type_size = sizeof(MASK_TYPE) * 8;
#pragma omp parallel
    {
        int local_nnzy = 0;
        int local_colidx_y[bit_matrix->nrows]; // Allocate enough space for local results

#pragma omp for
        for (int i = 0; i < *nnzx; i++)
        {
            int x_col = colidx_x[i];
            int slice_idx = x_col / SLICE_SIZE;
            int row_start = bit_matrix->slice_length_offset[slice_idx];
            int row_end = bit_matrix->slice_length_offset[slice_idx + 1];

            if (mask_x[slice_idx])
            {
                for (int rid = row_start; rid < row_end; rid++)
                {
                    int row_idx = bit_matrix->row_id[rid];
                    MASK_TYPE row_mask = bit_matrix->slice_mask[rid];
                    if ((get_bit(mask_res, row_idx) == 0) && (row_mask & mask_x[slice_idx]))
                    {
#pragma omp atomic
                        // set_bit(mask_res, row_idx);

                        mask_res[row_idx / mask_type_size] |= ((MASK_TYPE) 1) << (mask_type_size - 1 - (row_idx % mask_type_size));
#pragma omp atomic
                        mask_y[row_idx / mask_type_size] |= ((MASK_TYPE) 1) << (mask_type_size - 1 - (row_idx % mask_type_size));
                        // set_bit(mask_y, row_idx);

                        local_colidx_y[local_nnzy] = row_idx;
                        local_nnzy++;
                    }
                }
            }
        }

// Merge local results into global colidx_y and nnzy
#pragma omp critical
        {
            for (int j = 0; j < local_nnzy; j++)
            {
                colidx_y[*nnzy + j] = local_colidx_y[j];
            }
            *nnzy += local_nnzy;
        }
    }
}
void copy_dense_y_to_sparse_x(const MASK_TYPE *mask_y,
                              int *colidx_y,
                              const int mask_y_size)
{
    int colidx_count = 0;
    int mask_type_size = sizeof(MASK_TYPE) * 8;
    for (int i = 0; i < mask_y_size; i++)
    {
        for (int bit = 0; bit < mask_type_size; bit++)
        {
            if (mask_y[i] & (((MASK_TYPE) 1) << (mask_type_size - 1 - bit)))
            {
                colidx_y[colidx_count] = i * mask_type_size + bit;
                (colidx_count)++;
            }
        }
    }
}

void copy_dense_y_to_sparse_x_par(const MASK_TYPE *mask_y,
                                  int *colidx_y,
                                  const int mask_y_size)
{
    int mask_type_size = sizeof(MASK_TYPE);
    int nthreads;
    int *counts;
#pragma omp parallel
    {
#pragma omp single
        {
            nthreads = omp_get_num_threads();
            counts = (int *)calloc(nthreads, sizeof(int));
        }

        int tid = omp_get_thread_num();
        int local_count = 0;

#pragma omp for
        for (int i = 0; i < mask_y_size; i++)
        {
            for (int bit = 0; bit < mask_type_size; bit++)
            {
                if (mask_y[i] & (((MASK_TYPE) 1) << (mask_type_size - 1 - bit)))
                {
                    local_count++;
                }
            }
        }
        counts[tid] = local_count;

#pragma omp barrier
#pragma omp single
        {
            for (int t = 1; t < nthreads; t++)
            {
                counts[t] += counts[t - 1];
            }
        }

        int start_idx = (tid == 0) ? 0 : counts[tid - 1];
        local_count = 0;

#pragma omp for
        for (int i = 0; i < mask_y_size; i++)
        {
            for (int bit = 0; bit < mask_type_size; bit++)
            {
                if (mask_y[i] & (((MASK_TYPE) 1) << (mask_type_size - 1 - bit)))
                {
                    colidx_y[start_idx + local_count] = i * mask_type_size + bit;
                    local_count++;
                }
            }
        }
    }

    free(counts);
}

#endif
