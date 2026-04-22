#ifndef BIT_SPMV_REF_H
#define BIT_SPMV_REF_H

#include "common.h"
#include "sparse_matrix.h"

int bit_verify(const SparseMatrixCSR *csr_matrix,
               const unsigned int *mask_x,
               const unsigned int *mask_y,
               const int mask_y_size,
               double *ref_time)
{
    struct timeval t1, t2;

    unsigned int *mask_y_ref = (unsigned int *)malloc(mask_y_size * sizeof(unsigned int));
    memset(mask_y_ref, 0, mask_y_size * sizeof(unsigned int));

    int mask_type_size = sizeof(MASK_TYPE) *8;

    gettimeofday(&t1, NULL);
    for (int i = 0; i < csr_matrix->nrows; i++)
    {
        for (int j = csr_matrix->row_pointers[i]; j < csr_matrix->row_pointers[i + 1]; j++)
        {
            int colidx = csr_matrix->column_indices[j];
            unsigned int x_bit = 1U << (mask_type_size - 1 - (colidx % mask_type_size));
            if ((mask_x[colidx / mask_type_size] & x_bit) >> (mask_type_size - 1 - (colidx % mask_type_size)) == 1)
            {
                mask_y_ref[i / mask_type_size] |= 1U << (mask_type_size - 1 - (i % mask_type_size));
            }
        }
    }
    gettimeofday(&t2, NULL);
    (*ref_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    // Verify the results
    int errcnt = 0;
    for (int i = 0; i < mask_y_size; i++)
    {
        if (mask_y[i] != mask_y_ref[i])
        {
            errcnt++;
            printf("%i, mask_y = %u, mask_y_ref = %u\n", i, mask_y[i], mask_y_ref[i]);
            return 0;
        }
    }
    if (errcnt == 0)
    {
        free(mask_y_ref);
        return 1;
    }
}

int bit_char_verify(const SparseMatrixCSR *csr_matrix,
                    const X_TYPE *mask_x,
                    const X_TYPE *mask_y,
                    const int mask_y_size,
                    double *ref_time)
{
    struct timeval t1, t2;

    X_TYPE *mask_y_ref = (X_TYPE *)malloc(mask_y_size * sizeof(X_TYPE));
    memset(mask_y_ref, 0, mask_y_size * sizeof(X_TYPE));
    int type_size = sizeof(X_TYPE) * 8;

    gettimeofday(&t1, NULL);
    for (int i = 0; i < csr_matrix->nrows; i++)
    {
        for (int j = csr_matrix->row_pointers[i]; j < csr_matrix->row_pointers[i + 1]; j++)
        {
            int colidx = csr_matrix->column_indices[j];
            X_TYPE x_bit = (X_TYPE)(1) << (type_size - 1 - (colidx % type_size));
            if ((mask_x[colidx / type_size] & x_bit) >> (type_size - 1 - (colidx % type_size)) == 1)
            {
                mask_y_ref[i / type_size] |= ((X_TYPE)(1)) << (type_size - 1 - (i % type_size));
            }
        }
    }
    gettimeofday(&t2, NULL);
    (*ref_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    // Verify the results
    int errcnt = 0;
    for (int i = 0; i < mask_y_size; i++)
    {
        if (mask_y[i] != mask_y_ref[i])
        {
            errcnt++;
            printf("%i, mask_y = %u, mask_y_ref = %u\n", i, mask_y[i], mask_y_ref[i]);
            return 0;
        }
    }
    if (errcnt == 0)
    {
        free(mask_y_ref);
        return 1;
    }
}


int bit_short_verify(const SparseMatrixCSR *csr_matrix,
                    const MASK_TYPE *mask_x,
                    const MASK_TYPE *mask_y,
                    const int mask_y_size,
                    double *ref_time)
{
    struct timeval t1, t2;

    MASK_TYPE *mask_y_ref = (MASK_TYPE *)malloc(mask_y_size * sizeof(MASK_TYPE));
    memset(mask_y_ref, 0, mask_y_size * sizeof(MASK_TYPE));
    int type_size = sizeof(MASK_TYPE) * 8;

    gettimeofday(&t1, NULL);
    for (int i = 0; i < csr_matrix->nrows; i++)
    {
        for (int j = csr_matrix->row_pointers[i]; j < csr_matrix->row_pointers[i + 1]; j++)
        {
            int colidx = csr_matrix->column_indices[j];
            MASK_TYPE x_bit = (MASK_TYPE)(1) << (type_size - 1 - (colidx % type_size));
            if ((mask_x[colidx / type_size] & x_bit) >> (type_size - 1 - (colidx % type_size)) == 1)
            {
                mask_y_ref[i / type_size] |= ((MASK_TYPE)(1)) << (type_size - 1 - (i % type_size));
            }
        }
    }
    gettimeofday(&t2, NULL);
    (*ref_time) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    // Verify the results
    int errcnt = 0;
    for (int i = 0; i < mask_y_size; i++)
    {
        if (mask_y[i] != mask_y_ref[i])
        {
            errcnt++;
            printf("%i, mask_y = %u, mask_y_ref = %u\n", i, mask_y[i], mask_y_ref[i]);
            return 0;
        }
    }
    if (errcnt == 0)
    {
        free(mask_y_ref);
        return 1;
    }
}


#endif