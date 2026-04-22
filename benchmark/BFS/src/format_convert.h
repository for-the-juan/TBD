#include "common.h"
#include "sparse_matrix.h"


void convert_csr_to_sellp(SparseMatrixCSR *csr_matrix,
                          SparseMatrixSELLP *sellp_matrix,
                          size_t *storage)

{
    sellp_matrix->nrows = csr_matrix->nrows;
    sellp_matrix->ncolumns = csr_matrix->ncolumns;
    
    sellp_matrix->slice_size = 64;
    // Calculate number of slices
    int num_slices = (csr_matrix->nrows + sellp_matrix->slice_size - 1) / sellp_matrix->slice_size;
    sellp_matrix->nslices = num_slices;
    
    // Calculate maximum number of non-zeros in a slice
    int *max_nnz_per_slice = (int *)malloc(num_slices * sizeof(int));
    memset(max_nnz_per_slice, 0, num_slices * sizeof(int));

    sellp_matrix->slice_length = (size_t *)malloc(num_slices * sizeof(size_t));
    memset(sellp_matrix->slice_length, 0, num_slices * sizeof(size_t));

    
    for (int i = 0; i < csr_matrix->nrows; i++) {
        int slice_idx = i / sellp_matrix->slice_size;
        int nnz = csr_matrix->row_pointers[i + 1] - csr_matrix->row_pointers[i];
        if (nnz > sellp_matrix->slice_length[slice_idx]) {
            sellp_matrix->slice_length[slice_idx] = nnz;
        }
    }
    
    // Calculate slice pointer
    sellp_matrix->slice_sets = (size_t *)malloc((num_slices + 1) * sizeof(size_t));
    sellp_matrix->slice_sets[0] = 0;
    for (int i = 0; i < num_slices; i++) {
        sellp_matrix->slice_sets[i + 1] = sellp_matrix->slice_sets[i] + sellp_matrix->slice_length[i];
    }
    
    // Allocate SELL-P arrays
    int total_nnz = sellp_matrix->slice_sets[num_slices] * sellp_matrix->slice_size;
    sellp_matrix->column_indices = (int *)malloc(total_nnz * sizeof(int));
    sellp_matrix->values = (elem_t *)malloc(total_nnz * sizeof(elem_t));
    
    // Initialize SELL-P arrays to zero (or some sentinel value)
    for (int i = 0; i < total_nnz; i++) {
        sellp_matrix->column_indices[i] = -1;
        sellp_matrix->values[i] = 0;
    }
    
    // Fill SELL-P arrays
    for (int i = 0; i < csr_matrix->nrows; i++) {
        int slice_idx = i / sellp_matrix->slice_size;
        int local_row = i % sellp_matrix->slice_size;
        int row_start = csr_matrix->row_pointers[i];
        int row_end = csr_matrix->row_pointers[i + 1];
        int slice_begin = sellp_matrix->slice_sets[slice_idx];
        int slice_end = sellp_matrix->slice_sets[slice_idx + 1];
        int slice_length = slice_end - slice_begin;

        int out_idx = slice_begin * sellp_matrix->slice_size + local_row;

        for (int j = row_start; j < row_start + slice_length; j++) {
                sellp_matrix->column_indices[out_idx] =
                    j < row_end ? csr_matrix->column_indices[j] : -1;
                sellp_matrix->values[out_idx] =
                    j < row_end ? csr_matrix->values[j] : 0;
                out_idx += sellp_matrix->slice_size;
            }
    }

    (*storage) += (num_slices + 1) * sizeof(size_t) + 
                   total_nnz * sizeof(int) +
                   total_nnz * sizeof(elem_t) + 
                   num_slices * sizeof(size_t);
                
    // Clean up
    free(max_nnz_per_slice);

}