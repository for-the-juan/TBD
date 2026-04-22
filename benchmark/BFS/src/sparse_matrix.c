#ifndef SPARSE_MATRIX_C
#define SPARSE_MATRIX_C

#include "common.h"
#include "sparse_matrix.h"
#include "macros.h"
#include "mytimer.h"
#include "utils.h"

void order_coo_by_column(const SparseMatrixCOO *coo_matrix, SparseMatrixCOO *ordered_coo_matrix)
{
    size_t align_size = 2048;
    int *histogram_columns = (int *)aligned_alloc(align_size, coo_matrix->ncolumns * sizeof(int));

    ordered_coo_matrix->nnz = coo_matrix->nnz;
    ordered_coo_matrix->nrows = coo_matrix->nrows;
    ordered_coo_matrix->ncolumns = coo_matrix->ncolumns;

    for (int i = 0; i < coo_matrix->nnz; i++)
    {
        histogram_columns[coo_matrix->columns[i]]++;
    }

    int accum = 0;
    int tmp;
    for (int i = 0; i < coo_matrix->ncolumns; i++)
    {
        tmp = histogram_columns[i];
        histogram_columns[i] = accum;
        accum += tmp;
    }

    for (int i = 0; i < coo_matrix->nnz; i++)
    {
        int insert_index = histogram_columns[coo_matrix->columns[i]];

        ordered_coo_matrix->values[insert_index] = coo_matrix->values[i];
        ordered_coo_matrix->columns[insert_index] = coo_matrix->columns[i];
        ordered_coo_matrix->rows[insert_index] = coo_matrix->rows[i];

        histogram_columns[coo_matrix->columns[i]]++;
    }

    free(coo_matrix->rows);
    free(coo_matrix->columns);
    free(coo_matrix->values);
}

int check_column_order(const SparseMatrixCOO *matrix)
{
    int is_ordered = 1;
    for (int i = 1; i < matrix->nnz; i++)
    {
        if (matrix->columns[i] < matrix->columns[i - 1])
        {
            // fprintf(stderr, "WARNING: Matrix is NOT ordered @ element: %lu, row: %lu, col: %lu\n", i, matrix->rows[i], matrix->columns[i]);
            is_ordered = 0;
            break;
        }
    }

    return is_ordered;
}

// void convert_coo_to_csc(const SparseMatrixCOO *coo_matrix, SparseMatrixCSC *csc_matrix)
// {
//     size_t align_size = 2048;

//     int col_nnz, cum_sum;

// #ifdef DEBUG
//     double start, elapsed;
//     start = mytimer();
// #endif

//     /* Allocate CSR Matrix data structure */

//     csc_matrix->column_pointers = (int *)aligned_alloc(align_size, (coo_matrix->ncolumns + 1) * sizeof(int));
//     check_mem_alloc(csc_matrix->column_pointers, "SparseMatrixCSC.column_pointers");
//     memset(csc_matrix->column_pointers, 0, (coo_matrix->ncolumns + 1) * sizeof(int));

//     csc_matrix->row_indices = (int *)aligned_alloc(align_size, coo_matrix->nnz * sizeof(int));
//     check_mem_alloc(csc_matrix->row_indices, "SparseMatrixCSC.row_indices");

//     csc_matrix->values = (elem_t *)aligned_alloc(align_size, coo_matrix->nnz * sizeof(elem_t));
//     check_mem_alloc(csc_matrix->values, "SparseMatrixCSC.values");

//     csc_matrix->name = coo_matrix->name;
//     csc_matrix->nrows = coo_matrix->nrows;
//     csc_matrix->ncolumns = coo_matrix->ncolumns;
//     csc_matrix->nnz = coo_matrix->nnz;

//     // Store the number of Non-Zero elements in each column (histogram)
//     for (int i = 0; i < coo_matrix->nnz; i++)
//         csc_matrix->column_pointers[coo_matrix->columns[i]]++;

//     /*
//         Pre: Array containing the number of nnz in each column.
//         Post: csc_matrix->column_pointers constains the (nnz) index to the first element of each column.
//     */
//     cum_sum = 0;
//     for (int i = 0; i < coo_matrix->ncolumns; i++)
//     {
//         col_nnz = csc_matrix->column_pointers[i];
//         csc_matrix->column_pointers[i] = cum_sum;
//         cum_sum += col_nnz;
//     }
//     csc_matrix->column_pointers[csc_matrix->ncolumns] = csc_matrix->nnz;

//     int *tmp_col_index = (int *)calloc(coo_matrix->ncolumns, sizeof(int));
//     check_mem_alloc(tmp_col_index, "tmp_col_index");

//     for (int c = 0; c < csc_matrix->ncolumns; c++)
//         tmp_col_index[c] = csc_matrix->column_pointers[c];

//     for (int i = 0; i < coo_matrix->nnz; i++)
//     {
//         int nnz_idx = tmp_col_index[coo_matrix->columns[i]]++;

//         csc_matrix->row_indices[nnz_idx] = coo_matrix->rows[i];
//         csc_matrix->values[nnz_idx] = coo_matrix->values[i];
//     }

//     free(tmp_col_index);

// #ifdef DEBUG
//     elapsed = mytimer() - start;
//     fprintf(stderr, "Elapsed time converting COO to CSR =\t %g milliseconds\n", elapsed);
// #endif
// }

// void convert_coo_to_csr(const SparseMatrixCOO *coo_matrix, SparseMatrixCSR *csr_matrix, int free_coo)
// {
//     size_t align_size = 2048;

// #ifdef SPMV_DEBUG
//     double start, elapsed;
//     start = mytimer();
// #endif

//     /* Allocate CSR Matrix data structure in memory */
//     csr_matrix->row_pointers = (int *)aligned_alloc(align_size, (coo_matrix->nrows + 1) * sizeof(int));
//     check_mem_alloc(csr_matrix->row_pointers, "SparseMatrixCSR.row_pointers");
//     memset(csr_matrix->row_pointers, 0, (coo_matrix->nrows + 1) * sizeof(int));

//     csr_matrix->column_indices = (int *)aligned_alloc(align_size, coo_matrix->nnz * sizeof(int));
//     check_mem_alloc(csr_matrix->column_indices, "SparseMatrixCSR.column_indices");

//     csr_matrix->values = (elem_t *)aligned_alloc(align_size, coo_matrix->nnz * sizeof(elem_t));
//     check_mem_alloc(csr_matrix->values, "SparseMatrixCSR.values");

//     // Store the number of Non-Zero elements in each Row
//     for (int i = 0; i < coo_matrix->nnz; i++)
//         csr_matrix->row_pointers[coo_matrix->rows[i]]++;

//     // Update Row Pointers so they consider the previous pointer offset
//     // (using accumulative sum).
//     int cum_sum = 0;
//     for (int i = 0; i < coo_matrix->nrows; i++)
//     {
//         int row_nnz = csr_matrix->row_pointers[i];
//         csr_matrix->row_pointers[i] = cum_sum;
//         cum_sum += row_nnz;
//     }

//     /*  Adds COO values to CSR

//         Note: Next block of code reuses csr->row_pointers[] to keep track of the values added from
//         the COO matrix.
//         This way is able to create the CSR matrix even if the COO matrix is not ordered by row.
//         In the process, it 'trashes' the row pointers by shifting them one position up.
//         At the end, each csr->row_pointers[i+1] should be in csr->row_pointers[i] */

//     for (int i = 0; i < coo_matrix->nnz; i++)
//     {
//         int row_index = coo_matrix->rows[i];
//         int column_index = coo_matrix->columns[i];
//         elem_t value = coo_matrix->values[i];

//         int j = csr_matrix->row_pointers[row_index];
//         csr_matrix->column_indices[j] = column_index;
//         csr_matrix->values[j] = value;
//         csr_matrix->row_pointers[row_index]++;
//     }

//     // Restore the correct row_pointers
//     for (int i = coo_matrix->nrows - 1; i > 0; i--)
//     {
//         csr_matrix->row_pointers[i] = csr_matrix->row_pointers[i - 1];
//     }
//     csr_matrix->row_pointers[0] = 0;
//     csr_matrix->row_pointers[coo_matrix->nrows] = coo_matrix->nnz;

//     csr_matrix->nnz = coo_matrix->nnz;
//     csr_matrix->nrows = coo_matrix->nrows;
//     csr_matrix->ncolumns = coo_matrix->ncolumns;
//     csr_matrix->name = coo_matrix->name;

//     /*  For each row, sort the corresponding arrasy csr.column_indices and csr.values

//         TODO: We should check if this step makes sense or can be optimized
//         1) If the .mtx format by definition is ordered
//         2) If we force the COO Matrix to be ordered first, we can avoid this
//         3) Test speed of standard library sorting vs current sorting approach. */

//     // for (int i = 0; i < csr_matrix->nrows; i++)
//     // {
//     //     // print_arr_uint(csr_matrix->row_pointers[i+1]- csr_matrix->row_pointers[i], "before", &csr_matrix->column_indices[csr_matrix->row_pointers[i]]);

//     //     // This could be optimized
//     //     // sort_paired_vectors(csr_matrix->row_pointers[i], csr_matrix->row_pointers[i + 1],
//     //     //                     csr_matrix->column_indices, csr_matrix->values);

//     //     // fprintf(stderr, "Sorting from: [%" PRIu64 "] to [%" PRIu64 "]\n", csr_matrix->row_pointers[i],  csr_matrix->row_pointers[i + 1]);

//     //     // radix_sort_paired_vectors(csr_matrix->column_indices, csr_matrix->values, csr_matrix->row_pointers[i], csr_matrix->row_pointers[i + 1]);
//     //     // print_arr_uint(csr_matrix->row_pointers[i+1]- csr_matrix->row_pointers[i], "after", &csr_matrix->column_indices[csr_matrix->row_pointers[i]]);
//     //     // exit(0);
//     // }

// #ifdef SPMV_DEBUG
//     elapsed = mytimer() - start;
//     fprintf(stderr, "Elapsed time converting COO to CSR =\t %g seconds\n", elapsed);
// #endif

//     if (free_coo)
//     {
//         free(coo_matrix->values);
//         free(coo_matrix->rows);
//         free(coo_matrix->columns);
//     }
// }
void convert_csr_to_csc(const SparseMatrixCSR *csr_matrix, SparseMatrixCSC *csc_matrix)
{
    size_t align_size = 2048;

#ifdef SPMV_DEBUG
    double start, elapsed;
    start = mytimer();
#endif
    /* Allocate CSC Matrix data structure */
    csc_matrix->column_pointers = (EDGE_TYPE *)aligned_alloc(align_size, (csr_matrix->ncolumns + 1) * sizeof(EDGE_TYPE));
    check_mem_alloc(csc_matrix->column_pointers, "SparseMatrixCSC.column_pointers");
    memset(csc_matrix->column_pointers, 0, (csr_matrix->ncolumns + 1) * sizeof(int));

    csc_matrix->row_indices = (int *)aligned_alloc(align_size, csr_matrix->nnz * sizeof(int));
    check_mem_alloc(csc_matrix->row_indices, "SparseMatrixCSC.row_indices");

    csc_matrix->values = (elem_t *)aligned_alloc(align_size, csr_matrix->nnz * sizeof(elem_t));
    check_mem_alloc(csc_matrix->values, "SparseMatrixCSC.values");

    csc_matrix->name = csr_matrix->name;
    csc_matrix->nrows = csr_matrix->nrows;
    csc_matrix->ncolumns = csr_matrix->ncolumns;
    csc_matrix->nnz = csr_matrix->nnz;

    for (EDGE_TYPE i = 0; i < csr_matrix->nnz; i++)
    {
        csc_matrix->column_pointers[csr_matrix->column_indices[i]]++;
    }

    // prefix sum of csc column pointers
    EDGE_TYPE old_val, new_val;
    old_val = csc_matrix->column_pointers[0];
    csc_matrix->column_pointers[0] = 0;
    for (int i = 1; i < csc_matrix->ncolumns + 1; i++)
    {
        new_val = csc_matrix->column_pointers[i];
        csc_matrix->column_pointers[i] = old_val + csc_matrix->column_pointers[i - 1];
        old_val = new_val;
    }

    EDGE_TYPE *cscColIncr = (EDGE_TYPE *)aligned_alloc(align_size, sizeof(EDGE_TYPE) * (csr_matrix->ncolumns + 1));
    memcpy(cscColIncr, csc_matrix->column_pointers, sizeof(EDGE_TYPE) * (csr_matrix->ncolumns + 1));

    // insert nnz to csc
    for (int i = 0; i < csr_matrix->nrows; i++)
    {
        for (EDGE_TYPE j = csr_matrix->row_pointers[i]; j < csr_matrix->row_pointers[i + 1]; j++)
        {
            int col = csr_matrix->column_indices[j];
            csc_matrix->row_indices[cscColIncr[col]] = i;
            csc_matrix->values[cscColIncr[col]] = csr_matrix->values[j];
            cscColIncr[col]++;
        }
    }
    free(cscColIncr);

#ifdef DEBUG
    elapsed = mytimer() - start;
    fprintf(stderr, "Elapsed time converting CSR to CSC =\t %g milliseconds\n", elapsed);
#endif
}

void convert_csr_to_ellpack(const SparseMatrixCSR *csr_matrix, SparseMatrixELLPACK *ellpack_matrix,
                            uint32_t order_by_row_size, const int *__restrict row_order)
{
    size_t align_size = 2048;

#ifdef DEBUG
    double start, elapsed;
    start = mytimer();
#endif

    /* Allocate ELLPACK Matrix data structure in memory */
    ellpack_matrix->column_indices = (int *)aligned_alloc(align_size, ellpack_matrix->max_row_size * csr_matrix->nrows * sizeof(int));
    check_mem_alloc(ellpack_matrix->column_indices, "SparseMatrixELLPACK.column_indices");
    memset(ellpack_matrix->column_indices, 0, ellpack_matrix->max_row_size * csr_matrix->nrows * sizeof(int));

    ellpack_matrix->values = (elem_t *)aligned_alloc(align_size, ellpack_matrix->max_row_size * csr_matrix->nrows * sizeof(elem_t));
    check_mem_alloc(ellpack_matrix->values, "SparseMatrixELLPACK.values");
    memset(ellpack_matrix->values, 0, ellpack_matrix->max_row_size * csr_matrix->nrows * sizeof(int));

    if (order_by_row_size)
    {
        /*  Adds CSR values and column indices to ELLPACK */
        for (int r = 0; r < csr_matrix->nrows; r++)
        {
            int ell_elem_idx = r * ellpack_matrix->max_row_size;
            int nnz_start = csr_matrix->row_pointers[row_order[r]];
            int nnz_end = csr_matrix->row_pointers[row_order[r] + 1];

            for (int i = nnz_start; i < nnz_end; i++)
            {
                ellpack_matrix->values[ell_elem_idx] = csr_matrix->values[i];
                ellpack_matrix->column_indices[ell_elem_idx] = csr_matrix->column_indices[i];

                ell_elem_idx++;
            }
        }
    }
    else
    {
        /*  Adds CSR values and column indices to ELLPACK */
        for (int r = 0; r < csr_matrix->nrows; r++)
        {
            int ell_elem_idx = r * ellpack_matrix->max_row_size;
            for (int i = csr_matrix->row_pointers[r]; i < csr_matrix->row_pointers[r + 1]; i++)
            {
                ellpack_matrix->values[ell_elem_idx] = csr_matrix->values[i];
                ellpack_matrix->column_indices[ell_elem_idx] = csr_matrix->column_indices[i];

                ell_elem_idx++;
            }
        }
    }

    ellpack_matrix->nnz = csr_matrix->nnz;
    ellpack_matrix->nrows = csr_matrix->nrows;
    ellpack_matrix->ncolumns = csr_matrix->ncolumns;
    ellpack_matrix->name = csr_matrix->name;

    /*  FREE CSR STRUCTURES  */
    free(csr_matrix->values);
    free(csr_matrix->column_indices);
    free(csr_matrix->row_pointers);
}

void convert_csr_to_ell_c_sigma(const SparseMatrixCSR *csr_matrix, SparseMatrixELLPACK *ellpack_matrix,
                                const int *__restrict row_size, const int *__restrict row_order)
{
    size_t align_size = 2048;

#ifdef DEBUG
    double start, elapsed;
    start = mytimer();
#endif

    size_t size_of_matrix = 0;
    for (int i = 0; i < csr_matrix->nrows; i += 256)
    {
        size_of_matrix += row_size[i] * 256;
    }
    int size_of_mvalues = size_of_matrix * sizeof(elem_t);
    int size_of_mcolidx = size_of_matrix * sizeof(int);

    // printf("Size allocated: [%" PRIu64 "] of [%" PRIu64 "] minimum needed (nnz:[%" PRIu64 "]). \n", size_of_mvalues, csr_matrix->nnz * sizeof(elem_t),  csr_matrix->nnz); // INSUFICIENT! check why

    /* Allocate ELLPACK Matrix data structure in memory */
    ellpack_matrix->column_indices = (int *)aligned_alloc(align_size, (size_of_mcolidx));
    check_mem_alloc(ellpack_matrix->column_indices, "SparseMatrixELLPACK.column_indices");
    memset(ellpack_matrix->column_indices, 0, size_of_mcolidx);

    ellpack_matrix->values = (elem_t *)aligned_alloc(align_size, (size_of_mvalues)); // as long as elem_t == int
    check_mem_alloc(ellpack_matrix->values, "SparseMatrixELLPACK.values");
    memset(ellpack_matrix->values, 0, size_of_mvalues);

    /* establish row_pointers */
    int *ell_row_ptrs = (int *)aligned_alloc(align_size, ((csr_matrix->nrows) * sizeof(int)));
    check_mem_alloc(ell_row_ptrs, "SparseMatrixELLPACK.ell_row_ptrs");

    int row_offset = 0;
    int block_offset = 0;
    for (int i = 0; i < csr_matrix->nrows; i++)
    {
        int row_block = i / 256;
        int block_size = row_size[row_block * 256];

        row_offset = i % 256;
        ell_row_ptrs[i] = block_offset + row_offset;
        // fprintf(stderr, "element [%" PRIu64 "] @ row [%" PRIu64 "] @ row_block [%" PRIu64 "] @ row size  [%" PRIu64 "]  \n", rpt, i, row_block, block_size);

        if (i % 256 == 255)
        {
            block_offset = block_offset + block_size * 256;
        }
    }

    /*  Adds CSR values and column indices to ELLPACK */

    // print_arr_uint(csr_matrix->nrows, "ellrow", ell_row_ptrs);

    for (int r = 0; r < csr_matrix->nrows; r++)
    {
        int ell_elem_idx = ell_row_ptrs[r];
        int nnz_start = csr_matrix->row_pointers[row_order[r]];
        int nnz_end = csr_matrix->row_pointers[row_order[r] + 1];

        // fprintf(stderr, "start [%" PRIu64 "] to end [%" PRIu64 "] @ row [%" PRIu64 "] @ row order  [%" PRIu64 "]  \n", nnz_start, nnz_end, r, row_order_by_block[r]);
        for (int i = nnz_start; i < nnz_end; i++)
        {
            ellpack_matrix->values[ell_elem_idx] = csr_matrix->values[i];
            ellpack_matrix->column_indices[ell_elem_idx] = csr_matrix->column_indices[i];

            ell_elem_idx += 256;
        }
    }

    ellpack_matrix->nnz = csr_matrix->nnz;
    ellpack_matrix->nrows = csr_matrix->nrows;
    ellpack_matrix->ncolumns = csr_matrix->ncolumns;
    ellpack_matrix->name = csr_matrix->name;

    /*  FREE CSR STRUCTURES  */
    free(csr_matrix->values);
    free(csr_matrix->column_indices);
    free(csr_matrix->row_pointers);
}

void convert_csr_to_sellcs(const SparseMatrixCSR *csr_matrix, SparseMatrixSELLCS *sellcs_matrix,
                           const int *__restrict rows_size, const int *__restrict rows_order, const int freecsr,
                           size_t *matrix_size, int *vop_size, size_t *sellcs_mem)
{

    size_t align_size = 2048;

#ifdef DEBUG
    double start, elapsed;
    start = mytimer();
#endif

    /* Compute slice widths and number of vop (vertical operations) */
    sellcs_matrix->nslices = (csr_matrix->nrows + sellcs_matrix->C - 1) / sellcs_matrix->C;
    sellcs_matrix->slice_widths = (int *)aligned_alloc(align_size, (sellcs_matrix->nslices * sizeof(int)));
    check_mem_alloc(sellcs_matrix->slice_widths, " SparseMatrixSELLCS.slice_widths");
    sellcs_matrix->slice_widths_pointers = (int *)aligned_alloc(align_size, ((sellcs_matrix->nslices + 1) * sizeof(int)));
    check_mem_alloc(sellcs_matrix->slice_widths_pointers, " SparseMatrixSELLCS.slice_widths");

    (*sellcs_mem) += sellcs_matrix->nslices * sizeof(int) + (sellcs_matrix->nslices + 1) * sizeof(int);

    sellcs_matrix->slice_pointers = (int *)aligned_alloc(align_size, ((sellcs_matrix->nslices + 1) * sizeof(int)));
    check_mem_alloc(sellcs_matrix->slice_pointers, "SparseMatrixSELLCS.slice_pointers");

    (*sellcs_mem) += (sellcs_matrix->nslices + 1) * sizeof(int);

    int size_of_matrix = 0;
    int width_sum = 0;

    for (int s = 0; s < sellcs_matrix->nslices; s++)
    {
        int slice_size = s == sellcs_matrix->nslices - 1 ? csr_matrix->nrows - s * sellcs_matrix->C : sellcs_matrix->C;
        int rsize = rows_size[s * sellcs_matrix->C];
        sellcs_matrix->slice_pointers[s] = size_of_matrix;
        sellcs_matrix->slice_widths[s] = rsize;
        sellcs_matrix->slice_widths_pointers[s] = width_sum;
        width_sum += rsize;
        size_of_matrix += rsize * slice_size;
        // size_of_matrix += rsize * sellcs_matrix->C;
    }
    sellcs_matrix->slice_pointers[sellcs_matrix->nslices] = size_of_matrix;
    sellcs_matrix->slice_widths_pointers[sellcs_matrix->nslices] = width_sum;
    size_t size_of_mvalues = size_of_matrix * sizeof(elem_t);
    size_t size_of_mcolidx = size_of_matrix * sizeof(int);

    /* Allocate ELLPACK Matrix data structure in memory */
    sellcs_matrix->column_indices = (int *)aligned_alloc(align_size, size_of_matrix * sizeof(int));
    check_mem_alloc(sellcs_matrix->column_indices, "SparseMatrixSELLCS.column_indices");
    memset(sellcs_matrix->column_indices, -1, size_of_matrix * sizeof(int));

    sellcs_matrix->values = (elem_t *)aligned_alloc(align_size, size_of_matrix * sizeof(elem_t)); // as long as elem_t == int
    check_mem_alloc(sellcs_matrix->values, "SparseMatrixSELLCS.values");
    memset(sellcs_matrix->values, 0, size_of_matrix * sizeof(elem_t));

    (*sellcs_mem) += size_of_matrix * sizeof(int) + size_of_matrix * sizeof(elem_t);

    (*matrix_size) = size_of_matrix;
    (*vop_size) = width_sum;

    int size_of_mask = sellcs_matrix->C / 64 * width_sum;

    sellcs_matrix->vop_max_index = (int *)aligned_alloc(align_size, width_sum * sizeof(int));
    memset(sellcs_matrix->vop_max_index, 0, width_sum * sizeof(int));
    sellcs_matrix->vop_min_index = (int *)aligned_alloc(align_size, width_sum * sizeof(int));
    memset(sellcs_matrix->vop_min_index, 0, width_sum * sizeof(int));

    // (*sellcs_mem) += width_sum * sizeof(int) * 2;

    /*  Adds CSR values and column indices to SELLCS */
    for (int r = 0; r < csr_matrix->nrows; r++)
    {
        int sidx = r / sellcs_matrix->C;
        int slice_size = (sidx + 1) * sellcs_matrix->C > csr_matrix->nrows ? csr_matrix->nrows - sidx * sellcs_matrix->C : sellcs_matrix->C;
        // int slice_size = sellcs_matrix->C;
        int ell_elem_idx = sellcs_matrix->slice_pointers[sidx] + (r % sellcs_matrix->C);
        int mask_idx = sellcs_matrix->slice_pointers[sidx] + (r % sellcs_matrix->C);
        int nnz_start = csr_matrix->row_pointers[rows_order[r]];
        int nnz_end = csr_matrix->row_pointers[rows_order[r] + 1];

        // fprintf(stderr, "start [%" PRIu64 "] to end [%" PRIu64 "] @ row [%" PRIu64 "] @ row order  [%" PRIu64 "]  \n", nnz_start, nnz_end, r, row_order_by_block[r]);
        for (int i = nnz_start; i < nnz_end; i++)
        {
            sellcs_matrix->values[ell_elem_idx] = csr_matrix->values[i];
            sellcs_matrix->column_indices[ell_elem_idx] = csr_matrix->column_indices[i];
            ell_elem_idx += slice_size;
        }
    }
    sellcs_matrix->nnz = csr_matrix->nnz;
    sellcs_matrix->nrows = csr_matrix->nrows;
    sellcs_matrix->ncolumns = csr_matrix->ncolumns;
    sellcs_matrix->name = csr_matrix->name;

    for (int i = 0; i < sellcs_matrix->nslices; i++)
    {
        int slice_size = i == sellcs_matrix->nslices - 1 ? (sellcs_matrix->nrows - i * sellcs_matrix->C) : sellcs_matrix->C;
        // int slice_size = sellcs_matrix->C;
        int offset = sellcs_matrix->slice_pointers[i];
        int swidth = sellcs_matrix->slice_widths[i];
        int vop_id = sellcs_matrix->slice_widths_pointers[i];
        for (int j = 0; j < swidth; j++)
        {
            int max = 0;
            int min = sellcs_matrix->nrows;
            for (int r = 0; r < slice_size; r++)
            {
                max = (sellcs_matrix->column_indices[offset + r] >= 0) && (max < sellcs_matrix->column_indices[offset + r]) ? sellcs_matrix->column_indices[offset + r] : max;
                min = (sellcs_matrix->column_indices[offset + r] >= 0) && (min > sellcs_matrix->column_indices[offset + r]) ? sellcs_matrix->column_indices[offset + r] : min;
            }
            offset += slice_size;
            sellcs_matrix->vop_max_index[vop_id + j] = max;
            sellcs_matrix->vop_min_index[vop_id + j] = min;
        }
    }

    sellcs_matrix->slice_max_index = (int *)aligned_alloc(align_size, sellcs_matrix->nslices * sizeof(int));
    memset(sellcs_matrix->slice_max_index, 0, sellcs_matrix->nslices * sizeof(int));
    sellcs_matrix->slice_min_index = (int *)aligned_alloc(align_size, sellcs_matrix->nslices * sizeof(int));
    memset(sellcs_matrix->slice_min_index, 0, sellcs_matrix->nslices * sizeof(int));

    // (*sellcs_mem) += sellcs_matrix->nslices * sizeof(int) * 2;

    for (int i = 0; i < sellcs_matrix->nslices; i++)
    {
        int max = 0;
        int min = sellcs_matrix->ncolumns;
        for (int j = sellcs_matrix->slice_widths_pointers[i]; j < sellcs_matrix->slice_widths_pointers[i + 1]; j++)
        {
            max = max < sellcs_matrix->vop_max_index[j] ? sellcs_matrix->vop_max_index[j] : max;
            min = min > sellcs_matrix->vop_min_index[j] ? sellcs_matrix->vop_min_index[j] : min;
        }
        sellcs_matrix->slice_max_index[i] = max;
        sellcs_matrix->slice_min_index[i] = min;
    }

    /*  FREE CSR STRUCTURES  */
    if (freecsr)
    {
        free(csr_matrix->values);
        free(csr_matrix->column_indices);
        free(csr_matrix->row_pointers);
    }
}

void convert_csr_to_sellcs_dfc(const SparseMatrixCSR *csr_matrix, SparseMatrixSELLCS *sellcs_matrix,
                               const int *__restrict rows_size, const int *__restrict rows_order, const int freecsr,
                               size_t *matrix_size, int *vop_size)
{
    size_t align_size = 2048;
#ifdef DEBUG
    double start, elapsed;
    start = mytimer();
#endif

    /* Compute slice widths and number of vop (vertical operations) */
    sellcs_matrix->nslices = (csr_matrix->nrows + sellcs_matrix->C - 1) / sellcs_matrix->C;
    sellcs_matrix->slice_widths = (int *)aligned_alloc(align_size, sellcs_matrix->nslices * sizeof(int));
    check_mem_alloc(sellcs_matrix->slice_widths, " SparseMatrixSELLCS.slice_widths");
    sellcs_matrix->vop_pointers = (int *)aligned_alloc(align_size, (sellcs_matrix->nslices + 1) * sizeof(int) + 1);
    check_mem_alloc(sellcs_matrix->vop_pointers, " SparseMatrixSELLCS.vop_pointers");
    int slice_idx = 0;
    int vop_count = 0; // number of columns
    for (int r = 0; r < csr_matrix->nrows; r += sellcs_matrix->C)
    {
        sellcs_matrix->slice_widths[slice_idx] = rows_size[r];
        sellcs_matrix->vop_pointers[slice_idx] = vop_count;
        vop_count += rows_size[r];
        slice_idx++;
    }
    sellcs_matrix->vop_pointers[slice_idx] = vop_count;

    /* Compute the vop lengths and the size of column_indices and values data structures */
    sellcs_matrix->vop_lengths = (uint8_t *)aligned_alloc(align_size, vop_count * sizeof(uint8_t));
    check_mem_alloc(sellcs_matrix->vop_lengths, "SparseMatrixSELLCS.vop_lengths");
    set_active_lanes(rows_size, csr_matrix->nrows, sellcs_matrix->C, sellcs_matrix->vop_lengths);

    sellcs_matrix->slice_pointers = (int *)aligned_alloc(align_size, (sellcs_matrix->nslices + 1) * sizeof(int));
    check_mem_alloc(sellcs_matrix->slice_pointers, "SparseMatrixSELLCS.slice_pointers");

    sellcs_matrix->vop_max_index = (int *)aligned_alloc(align_size, vop_count * sizeof(int));
    memset(sellcs_matrix->vop_max_index, 0, vop_count * sizeof(int));
    sellcs_matrix->vop_min_index = (int *)aligned_alloc(align_size, vop_count * sizeof(int));
    memset(sellcs_matrix->vop_min_index, 0, vop_count * sizeof(int));

    (*vop_size) = vop_count;

    int vop_idx = 0;
    int size_of_matrix = 0;

    for (int s = 0; s < sellcs_matrix->nslices; s++)
    {
        sellcs_matrix->slice_pointers[s] = size_of_matrix;
        for (int v = 0; v < sellcs_matrix->slice_widths[s]; v++)
            size_of_matrix += sellcs_matrix->vop_lengths[vop_idx++] + 1;
    }
    sellcs_matrix->slice_pointers[sellcs_matrix->nslices] = size_of_matrix;
    size_t size_of_values = size_of_matrix * sizeof(elem_t);
    size_t size_of_colidx = size_of_matrix * sizeof(int);

    /* Allocate SELLCS NNZ data structures in memory */
    sellcs_matrix->column_indices = (int *)aligned_alloc(align_size, size_of_colidx);
    check_mem_alloc(sellcs_matrix->column_indices, "SparseMatrixSELLCS.column_indices");

    sellcs_matrix->values = (elem_t *)aligned_alloc(align_size, (size_of_values));
    check_mem_alloc(sellcs_matrix->values, "SparseMatrixSELLCS.values");

    (*matrix_size) = size_of_matrix;

/* Copy values and column indices from CSR to SELLCS */
// int insert_idx = 0;
#pragma omp parallel for schedule(dynamic, 32)
    for (int s = 0; s < sellcs_matrix->nslices; s++)
    {
        // int sptr = sellcs_matrix->slice_pointers[slice_idx];
        int swidth = sellcs_matrix->slice_widths[s];
        int base_row = s * sellcs_matrix->C;
        int insert_idx = sellcs_matrix->slice_pointers[s];
        int vop_id = sellcs_matrix->vop_pointers[s];

        for (int vop = 0; vop < swidth; vop++)
        {
            int max = 0;
            int min = csr_matrix->nrows;
            for (int r = 0; r < sellcs_matrix->vop_lengths[vop_id] + 1; r++) // Note:  vop length must be + 1
            {
                int csr_nnz_idx = csr_matrix->row_pointers[rows_order[base_row + r]] + vop;
                sellcs_matrix->values[insert_idx] = csr_matrix->values[csr_nnz_idx];
                sellcs_matrix->column_indices[insert_idx] = csr_matrix->column_indices[csr_nnz_idx];
                max = max < sellcs_matrix->column_indices[insert_idx] ? sellcs_matrix->column_indices[insert_idx] : max;
                min = min > sellcs_matrix->column_indices[insert_idx] ? sellcs_matrix->column_indices[insert_idx] : min;
                insert_idx++;
            }
            sellcs_matrix->vop_max_index[vop_id] = max;
            sellcs_matrix->vop_min_index[vop_id] = min;
            vop_id++;
        }
    }

    sellcs_matrix->nnz = csr_matrix->nnz;
    sellcs_matrix->nrows = csr_matrix->nrows;
    sellcs_matrix->ncolumns = csr_matrix->ncolumns;
    sellcs_matrix->name = csr_matrix->name;

    /*  FREE CSR STRUCTURES  */
    if (freecsr)
    {
        free(csr_matrix->values);
        free(csr_matrix->column_indices);
        free(csr_matrix->row_pointers);
    }
}

void convert_csc_to_bit(SparseMatrixCSC *csc_matrix,
                        SparseMatrixBIT *bit_matrix,
                        size_t *bit_storage)
{
    bit_matrix->slice_size = SLICE_SIZE;
    bit_matrix->nrows = csc_matrix->nrows;
    bit_matrix->ncolumns = csc_matrix->ncolumns;
    bit_matrix->nnz = csc_matrix->nnz;
    bit_matrix->nslices = (bit_matrix->ncolumns + bit_matrix->slice_size - 1) / bit_matrix->slice_size;
    EDGE_TYPE sum_row = 0;
    bit_matrix->slice_length_offset = (EDGE_TYPE *)malloc((bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->slice_length_offset, 0, (bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));
    bit_matrix->slice_idx = (int *)malloc(bit_matrix->nslices * sizeof(int));

// count the overall row
#pragma omp parallel for
    for (int sid = 0; sid < bit_matrix->nslices; sid++)
    {
        bit_matrix->slice_idx[sid] = sid;
        int *rows = NULL;
        int row_count = 0;
        int slice_start = sid * bit_matrix->slice_size;
        int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;
        for (int cid = slice_start; cid < slice_end; cid++)
        {
            for (int j = csc_matrix->column_pointers[cid]; j < csc_matrix->column_pointers[cid + 1]; j++)
            {
                int rowidx = csc_matrix->row_indices[j];
                // if (get_bit(row_bit_private, rowidx) == 0)
                // {
                //     row_count++;
                //     set_bit(row_bit_private, rowidx);
                // }
                merge_rows(&rows, &row_count, rowidx);
            }
        }
        bit_matrix->slice_length_offset[sid] = row_count;
    }
    exclusive_scan<EDGE_TYPE>(bit_matrix->slice_length_offset, bit_matrix->nslices + 1);

    sum_row = bit_matrix->slice_length_offset[bit_matrix->nslices];

    // allocate the memory space for row id and mask
    bit_matrix->row_id = (int *)malloc(sum_row * sizeof(int));
    memset(bit_matrix->row_id, 0, sum_row * sizeof(int));
    bit_matrix->slice_mask = (MASK_TYPE *)malloc(sum_row * sizeof(MASK_TYPE));
    memset(bit_matrix->slice_mask, 0, sum_row * sizeof(MASK_TYPE));

    int mask_type_size = sizeof(MASK_TYPE) * 8;

    int batch_size = 1000; // Define a batch size to limit memory usage
#pragma omp parallel for
    for (int sid = 0; sid < bit_matrix->nslices; sid++)
    {
        int *rows = NULL;
        MASK_TYPE *masks = NULL;
        int row_count = 0;
        int slice_start = sid * bit_matrix->slice_size;
        int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;

        for (int batch_start = slice_start; batch_start < slice_end; batch_start += batch_size)
        {
            int batch_end = batch_start + batch_size < slice_end ? batch_start + batch_size : slice_end;

            for (int cid = batch_start; cid < batch_end; cid++)
            {
                for (int j = csc_matrix->column_pointers[cid]; j < csc_matrix->column_pointers[cid + 1]; j++)
                {
                    int rowidx = csc_matrix->row_indices[j];
                    MASK_TYPE mask = ((MASK_TYPE)1) << (mask_type_size - 1 - (cid - slice_start));
                    // printf("mask, rowidx = %i, pos = %i, mask = %zu\n", rowidx, mask_type_size - 1 - (cid - slice_start), mask);
                    merge_row_masks<MASK_TYPE>(&rows, &masks, &row_count, rowidx, mask);
                }
            }
        }

        EDGE_TYPE offset = bit_matrix->slice_length_offset[sid];
        for (int i = 0; i < row_count; i++)
        {
            int rid = rows[i];
            bit_matrix->row_id[offset + i] = rid;
            bit_matrix->slice_mask[offset + i] = masks[i];
        }

        free(rows);
        free(masks);
    }

    (*bit_storage) += (bit_matrix->nslices + 1) * sizeof(EDGE_TYPE) +
                      sum_row * sizeof(int) +
                      sum_row * sizeof(MASK_TYPE);
    // printf("pointer: %zu\n", (bit_matrix->nslices + 1) * sizeof(int));
    // printf("row id: %zu\n", sum_row * sizeof(int));
    // printf("mask: %zu\n", sum_row * sizeof(MASK_TYPE));
}

void convert_csc_to_bit_balanced(SparseMatrixCSC *csc_matrix,
                                SparseMatrixBIT *bit_matrix,
                                size_t *bit_storage)
{
    bit_matrix->slice_size = SLICE_SIZE;
    bit_matrix->nrows = csc_matrix->nrows;
    bit_matrix->ncolumns = csc_matrix->ncolumns;
    bit_matrix->nnz = csc_matrix->nnz;
    int nslices_tmp = (bit_matrix->ncolumns + bit_matrix->slice_size - 1) / bit_matrix->slice_size;
    EDGE_TYPE sum_row = 0;

    EDGE_TYPE *slice_length_offset_tmp = (EDGE_TYPE *)malloc((nslices_tmp + 1) * sizeof(EDGE_TYPE));
    memset(slice_length_offset_tmp, 0, (nslices_tmp + 1) * sizeof(EDGE_TYPE));
    int *divide_slice_offset = (int *)malloc((nslices_tmp + 1) * sizeof(int));
    memset(divide_slice_offset, 0, (nslices_tmp + 1) * sizeof(int));

// Step1: count the overall row
#pragma omp parallel for
    for (int sid = 0; sid < nslices_tmp; sid++)
    {
        int *rows = NULL;
        int row_count = 0;
        int slice_start = sid * bit_matrix->slice_size;
        int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;
        for (int cid = slice_start; cid < slice_end; cid++)
        {
            for (EDGE_TYPE j = csc_matrix->column_pointers[cid]; j < csc_matrix->column_pointers[cid + 1]; j++)
            {
                int rowidx = csc_matrix->row_indices[j];
                merge_rows(&rows, &row_count, rowidx);
            }
        }
        slice_length_offset_tmp[sid] = row_count;
        divide_slice_offset[sid] = (row_count + MAX_ROWS_PER_SLICE - 1) / MAX_ROWS_PER_SLICE;
    }
    exclusive_scan<EDGE_TYPE>(slice_length_offset_tmp, nslices_tmp + 1);
    exclusive_scan<int>(divide_slice_offset, nslices_tmp + 1);

//Step 2: adjust the nslices and allocate the slice offset for matrix

    int new_nslices = divide_slice_offset[nslices_tmp];

    bit_matrix->slice_length_offset = (EDGE_TYPE *)malloc((new_nslices + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->slice_length_offset, 0, (new_nslices + 1) * sizeof(int));
    bit_matrix->slice_idx = (int *)malloc(new_nslices * sizeof(int));
    memset(bit_matrix->slice_idx, 0, new_nslices * sizeof(int));

#pragma omp parallel for
    for (int sid = 0; sid < nslices_tmp; sid ++)
    {
        int long_slice = divide_slice_offset[sid];
        EDGE_TYPE length = slice_length_offset_tmp[sid + 1] - slice_length_offset_tmp[sid];
        int num_slice = (length + MAX_ROWS_PER_SLICE - 1) / MAX_ROWS_PER_SLICE;
        for (int i = 0; i < num_slice; i ++)
        {
            bit_matrix->slice_length_offset[long_slice + i] = (i == num_slice - 1) ? length - (num_slice - 1) * MAX_ROWS_PER_SLICE : MAX_ROWS_PER_SLICE;
            bit_matrix->slice_idx[long_slice + i] = sid;
        }
    }
    exclusive_scan<EDGE_TYPE>(bit_matrix->slice_length_offset, new_nslices + 1);
    bit_matrix->nslices = new_nslices;
    sum_row = bit_matrix->slice_length_offset[bit_matrix->nslices];
    
    // allocate the memory space for row id and mask
    bit_matrix->row_id = (int *)malloc(sum_row * sizeof(int));
    memset(bit_matrix->row_id, 0, sum_row * sizeof(int));
    bit_matrix->slice_mask = (MASK_TYPE *)malloc(sum_row * sizeof(MASK_TYPE));
    memset(bit_matrix->slice_mask, 0, sum_row * sizeof(MASK_TYPE));

    int mask_type_size = sizeof(MASK_TYPE) * 8;
    int batch_size = 1000; // Define a batch size to limit memory usage
#pragma omp parallel for
    for (int sid = 0; sid < nslices_tmp; sid++)
    {
        int *rows = NULL;
        MASK_TYPE *masks = NULL;
        int row_count = 0;
        int slice_start = sid * bit_matrix->slice_size;
        int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;

        for (int batch_start = slice_start; batch_start < slice_end; batch_start += batch_size)
        {
            int batch_end = batch_start + batch_size < slice_end ? batch_start + batch_size : slice_end;

            for (int cid = batch_start; cid < batch_end; cid++)
            {
                for (EDGE_TYPE j = csc_matrix->column_pointers[cid]; j < csc_matrix->column_pointers[cid + 1]; j++)
                {
                    int rowidx = csc_matrix->row_indices[j];
                    MASK_TYPE mask = ((MASK_TYPE)1) << (mask_type_size - 1 - (cid - slice_start));
                    // printf("mask, rowidx = %i, pos = %i, mask = %zu\n", rowidx, mask_type_size - 1 - (cid - slice_start), mask);
                    merge_row_masks<MASK_TYPE>(&rows, &masks, &row_count, rowidx, mask);
                }
            }
        }

        EDGE_TYPE offset = slice_length_offset_tmp[sid];
        for (int i = 0; i < row_count; i++)
        {
            int rid = rows[i];
            bit_matrix->row_id[offset + i] = rid;
            bit_matrix->slice_mask[offset + i] = masks[i];
        }

        free(rows);
        free(masks);
    }

    (*bit_storage) += (bit_matrix->nslices + 1) * sizeof(EDGE_TYPE) +
                      sum_row * sizeof(int) +
                      sum_row * sizeof(MASK_TYPE) +
                      bit_matrix->nslices * sizeof(int);

    // printf("pointer: %zu\n", (bit_matrix->nslices + 1) * sizeof(int));
    // printf("row id: %zu\n", sum_row * sizeof(int));
    // printf("mask: %zu\n", sum_row * sizeof(MASK_TYPE));

    free(slice_length_offset_tmp);
    free(divide_slice_offset);
}


void convert_csc_to_group_bit(const SparseMatrixCSC *csc_matrix,
                                 SparseMatrixBIT *bit_matrix,
                                 size_t *bit_storage)
{
    bit_matrix->slice_size = SLICE_SIZE;
    bit_matrix->nrows = csc_matrix->nrows;
    bit_matrix->ncolumns = csc_matrix->ncolumns;
    bit_matrix->nnz = csc_matrix->nnz;
    bit_matrix->nslices = (bit_matrix->ncolumns + bit_matrix->slice_size - 1) / bit_matrix->slice_size;
    EDGE_TYPE sum_row = 0;
    bit_matrix->slice_length_offset = (EDGE_TYPE *)malloc((bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->slice_length_offset, 0, (bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));

    int *appro_slice_length = (int *)malloc(bit_matrix->nslices * sizeof(int));

// count the overall row
#pragma omp parallel for
    for (int sid = 0; sid < bit_matrix->nslices; sid++)
    {
        int *rows = NULL;
        int row_count = 0;
        int slice_start = sid * bit_matrix->slice_size;
        int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;
        for (int cid = slice_start; cid < slice_end; cid++)
        {
            for (EDGE_TYPE j = csc_matrix->column_pointers[cid]; j < csc_matrix->column_pointers[cid + 1]; j++)
            {
                int rowidx = csc_matrix->row_indices[j];
                merge_rows(&rows, &row_count, rowidx);
            }
        }
        bit_matrix->slice_length_offset[sid] = row_count;
        appro_slice_length[sid] = (int)ceil(row_count / 10.0) * 10;
    }

    bit_matrix->reordered_slice_idx = (int *)malloc(bit_matrix->nslices * sizeof(int));
    // get_reordered_slice_idx(bit_matrix, appro_slice_length);
    for (int i = 0; i < bit_matrix->nslices; i ++)
    {
        bit_matrix->reordered_slice_idx[i] = i;
    }

    exclusive_scan<EDGE_TYPE>(bit_matrix->slice_length_offset, bit_matrix->nslices + 1);

    EDGE_TYPE slice_mask_size = 0;

    int slice_per_group = sizeof(unsigned int) * 8 / SLICE_SIZE;
    int num_group = (bit_matrix->nslices + slice_per_group - 1) / slice_per_group;
    bit_matrix->ngroups = num_group;
    bit_matrix->group_size_offset = (EDGE_TYPE *)malloc((num_group + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->group_size_offset, 0, (num_group + 1) * sizeof(EDGE_TYPE));

    for (int group_id = 0; group_id < num_group; group_id++)
    {
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        int max_size = 0;
        for (int j = 0; j < num_slice_in_group; j++)
        {
            int sid = group_id * slice_per_group > bit_matrix->nslices ? bit_matrix->nslices : group_id * slice_per_group + j;
            EDGE_TYPE length = bit_matrix->slice_length_offset[sid + 1] - bit_matrix->slice_length_offset[sid];
            max_size = max_size < length ? length : max_size;
        }
        bit_matrix->group_size_offset[group_id] = max_size;
    }

    exclusive_scan<EDGE_TYPE>(bit_matrix->group_size_offset, num_group + 1);
    slice_mask_size = bit_matrix->group_size_offset[num_group];
    sum_row = bit_matrix->slice_length_offset[bit_matrix->nslices];

    // allocate the memory space for row id and mask
    bit_matrix->row_id = (int *)malloc(sum_row * sizeof(int));
    memset(bit_matrix->row_id, 0, sum_row * sizeof(int));
    bit_matrix->group_slice_mask = (unsigned int *)malloc(slice_mask_size * sizeof(unsigned int));
    memset(bit_matrix->slice_mask, 0, slice_mask_size * sizeof(unsigned int));

    int mask_type_size = sizeof(unsigned int) * 8;
#pragma omp parallel for
    for (int group_id = 0; group_id < num_group; group_id++)
    {
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        for (int j = 0; j < num_slice_in_group; j++)
        {
            int *rows = NULL;
            unsigned int *masks = NULL;
            int row_count = 0;
            int sid = group_id * slice_per_group + j > bit_matrix->nslices ? bit_matrix->nslices : group_id * slice_per_group + j;
            int slice_idx = bit_matrix->reordered_slice_idx[sid];
            int offset_in_group = mask_type_size - j * SLICE_SIZE;
            int slice_start = slice_idx * bit_matrix->slice_size;
            int slice_end = (slice_idx + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (slice_idx + 1) * bit_matrix->slice_size;
            for (int cid = slice_start; cid < slice_end; cid++)
            {
                for (EDGE_TYPE rid = csc_matrix->column_pointers[cid]; rid < csc_matrix->column_pointers[cid + 1]; rid++)
                {
                    int rowid = csc_matrix->row_indices[rid];
                    unsigned int mask = ((unsigned int)1) << (offset_in_group - 1 - (cid - slice_start));
                    // printf("mask, rowidx = %i, pos = %i, mask = %zu\n", rowid, offset_in_group - 1 - (cid - slice_start), mask);
                    merge_row_masks<unsigned int>(&rows, &masks, &row_count, rowid, mask);
                }
            }
            EDGE_TYPE offset = bit_matrix->slice_length_offset[sid];
            EDGE_TYPE mask_offset = bit_matrix->group_size_offset[group_id];
            for (int i = 0; i < row_count; i++)
            {
                int rid = rows[i];
                bit_matrix->row_id[offset + i] = rid;
                bit_matrix->group_slice_mask[mask_offset + i] |= masks[i];
            }
        }
    }
    (*bit_storage) = (bit_matrix->nslices + 1) * sizeof(int) +
                      sum_row * sizeof(int) +
                      slice_mask_size * sizeof(unsigned int) +
                      bit_matrix->nslices * sizeof(int) +
                      (num_group + 1) * sizeof(int);
    // bit_matrix->ncolumns * sizeof(int) +
    // (num_group + 1) * sizeof(int);

    free(appro_slice_length);
}


void convert_csc_to_group_bit_v2(const SparseMatrixCSC *csc_matrix,
                                    SparseMatrixBIT *bit_matrix,
                                    size_t *bit_storage)
{
    bit_matrix->slice_size = SLICE_SIZE;
    bit_matrix->nrows = csc_matrix->nrows;
    bit_matrix->ncolumns = csc_matrix->ncolumns;
    bit_matrix->nnz = csc_matrix->nnz;
    bit_matrix->nslices = (bit_matrix->ncolumns + bit_matrix->slice_size - 1) / bit_matrix->slice_size;
    int sum_row = 0;
    bit_matrix->slice_length_offset = (EDGE_TYPE *)malloc((bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->slice_length_offset, 0, (bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));

    int *appro_slice_length = (int *)malloc(bit_matrix->nslices * sizeof(int));

// count the overall row
#pragma omp parallel for
    for (int sid = 0; sid < bit_matrix->nslices; sid++)
    {
        int *rows = NULL;
        int row_count = 0;
        int slice_start = sid * bit_matrix->slice_size;
        int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;
        for (int cid = slice_start; cid < slice_end; cid++)
        {
            for (int j = csc_matrix->column_pointers[cid]; j < csc_matrix->column_pointers[cid + 1]; j++)
            {
                int rowidx = csc_matrix->row_indices[j];
                merge_rows(&rows, &row_count, rowidx);
            }
        }
        bit_matrix->slice_length_offset[sid] = row_count;
        appro_slice_length[sid] = (int)ceil(row_count / 10.0) * 10;
    }

    bit_matrix->reordered_slice_idx = (int *)malloc(bit_matrix->nslices * sizeof(int));
    // get_reordered_slice_idx(bit_matrix, appro_slice_length);
    for (int i = 0; i < bit_matrix->nslices; i ++)
    {
        bit_matrix->reordered_slice_idx[i] = i;
    }

    exclusive_scan<EDGE_TYPE>(bit_matrix->slice_length_offset, bit_matrix->nslices + 1);

    EDGE_TYPE slice_mask_size = 0;
    EDGE_TYPE row_id_size = 0;

    int slice_per_group = sizeof(unsigned int) * 8 / SLICE_SIZE;
    int num_group = (bit_matrix->nslices + slice_per_group - 1) / slice_per_group;
    bit_matrix->ngroups = num_group;
    bit_matrix->group_size_offset = (EDGE_TYPE *)malloc((num_group + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->group_size_offset, 0, (num_group + 1) * sizeof(EDGE_TYPE));

#pragma omp parallel for
    for (int group_id = 0; group_id < num_group; group_id++)
    {
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        int max_size = 0;
        for (int j = 0; j < num_slice_in_group; j++)
        {
            int sid = group_id * slice_per_group > bit_matrix->nslices ? bit_matrix->nslices : group_id * slice_per_group + j;
            EDGE_TYPE length = bit_matrix->slice_length_offset[sid + 1] - bit_matrix->slice_length_offset[sid];
            max_size = max_size < length ? length : max_size;
        }
        bit_matrix->group_size_offset[group_id] = max_size;
        // row_id_size += max_size * num_slice_in_group;
    }

    exclusive_scan<EDGE_TYPE>(bit_matrix->group_size_offset, num_group + 1);
    slice_mask_size = bit_matrix->group_size_offset[num_group];
    sum_row = bit_matrix->slice_length_offset[bit_matrix->nslices];
    row_id_size = slice_mask_size * slice_per_group;

    // allocate the memory space for row id and mask
    bit_matrix->row_id = (int *)malloc(row_id_size * sizeof(int));
    memset(bit_matrix->row_id, -1, row_id_size * sizeof(int));
    bit_matrix->group_slice_mask = (unsigned int *)malloc(slice_mask_size * sizeof(unsigned int));
    memset(bit_matrix->group_slice_mask, 0, slice_mask_size * sizeof(unsigned int));

    int mask_type_size = sizeof(unsigned int) * 8;
#pragma omp parallel for
    for (int group_id = 0; group_id < num_group; group_id++)
    {
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        for (int j = 0; j < num_slice_in_group; j++)
        {
            int *rows = NULL;
            unsigned int *masks = NULL;
            int row_count = 0;
            int sid = group_id * slice_per_group + j > bit_matrix->nslices ? bit_matrix->nslices : group_id * slice_per_group + j;
            int slice_idx = bit_matrix->reordered_slice_idx[sid];
            int offset_in_group = mask_type_size - j * SLICE_SIZE;
            int slice_start = slice_idx * bit_matrix->slice_size;
            int slice_end = (slice_idx + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (slice_idx + 1) * bit_matrix->slice_size;
            for (int cid = slice_start; cid < slice_end; cid++)
            {
                for (int rid = csc_matrix->column_pointers[cid]; rid < csc_matrix->column_pointers[cid + 1]; rid++)
                {
                    int rowid = csc_matrix->row_indices[rid];
                    unsigned int mask = ((unsigned int)1) << (offset_in_group - 1 - (cid - slice_start));
                    // printf("mask, rowidx = %i, pos = %i, mask = %zu\n", rowid, offset_in_group - 1 - (cid - slice_start), mask);
                    merge_row_masks<unsigned int>(&rows, &masks, &row_count, rowid, mask);
                }
            }
            EDGE_TYPE offset = bit_matrix->slice_length_offset[sid];
            EDGE_TYPE mask_offset = bit_matrix->group_size_offset[group_id];
            EDGE_TYPE curr_length = bit_matrix->group_size_offset[group_id + 1] - bit_matrix->group_size_offset[group_id];
            EDGE_TYPE idx_offset = mask_offset * slice_per_group + j * curr_length;
            for (int i = 0; i < row_count; i++)
            {
                int rid = rows[i];
                bit_matrix->row_id[idx_offset + i] = rid;
                bit_matrix->group_slice_mask[mask_offset + i] |= masks[i];
            }
        }
    }
    (*bit_storage) = (num_group + 1) * sizeof(EDGE_TYPE) +               // group offset
                      row_id_size * sizeof(int) +                   // row_id
                      slice_mask_size * sizeof(unsigned int) +         // slice_mask
                      bit_matrix->nslices * sizeof(int);            // reordered column blick index
    
    free(appro_slice_length);
}


void convert_csc_to_group_bit_v3(const SparseMatrixCSC *csc_matrix,
                                    SparseMatrixBIT *bit_matrix,
                                    size_t *bit_storage)
{
    bit_matrix->slice_size = SLICE_SIZE;
    bit_matrix->nrows = csc_matrix->nrows;
    bit_matrix->ncolumns = csc_matrix->ncolumns;
    bit_matrix->nnz = csc_matrix->nnz;
    bit_matrix->nslices = (bit_matrix->ncolumns + bit_matrix->slice_size - 1) / bit_matrix->slice_size;
    int sum_row = 0;
    bit_matrix->slice_length_offset = (EDGE_TYPE *)malloc((bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->slice_length_offset, 0, (bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));

    int *appro_slice_length = (int *)malloc(bit_matrix->nslices * sizeof(int));

// count the overall row
#pragma omp parallel for
    for (int sid = 0; sid < bit_matrix->nslices; sid++)
    {
        int *rows = NULL;
        int row_count = 0;
        int slice_start = sid * bit_matrix->slice_size;
        int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;
        for (int cid = slice_start; cid < slice_end; cid++)
        {
            for (EDGE_TYPE j = csc_matrix->column_pointers[cid]; j < csc_matrix->column_pointers[cid + 1]; j++)
            {
                int rowidx = csc_matrix->row_indices[j];
                merge_rows(&rows, &row_count, rowidx);
            }
        }
        bit_matrix->slice_length_offset[sid] = row_count;
        appro_slice_length[sid] = (int)ceil(row_count / 10.0) * 10;
    }

    bit_matrix->reordered_slice_idx = (int *)malloc(bit_matrix->nslices * sizeof(int));
    // get_reordered_slice_idx(bit_matrix, appro_slice_length);
    for (int i = 0; i < bit_matrix->nslices; i ++)
    {
        bit_matrix->reordered_slice_idx[i] = i;
    }

    exclusive_scan<EDGE_TYPE>(bit_matrix->slice_length_offset, bit_matrix->nslices + 1);

    EDGE_TYPE slice_mask_size = 0;
    EDGE_TYPE row_id_size = 0;

    int slice_per_group = sizeof(unsigned int) * 8 / SLICE_SIZE;
    int num_group = (bit_matrix->nslices + slice_per_group - 1) / slice_per_group;
    bit_matrix->ngroups = num_group;
    bit_matrix->group_size_offset = (EDGE_TYPE *)malloc((num_group + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->group_size_offset, 0, (num_group + 1) * sizeof(EDGE_TYPE));
    bit_matrix->group_idx = (int *)malloc(num_group * sizeof(int));

#pragma omp parallel for
    for (int group_id = 0; group_id < num_group; group_id++)
    {
        bit_matrix->group_idx[group_id] = group_id;
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        int max_size = 0;
        for (int j = 0; j < num_slice_in_group; j++)
        {
            int sid = group_id * slice_per_group > bit_matrix->nslices ? bit_matrix->nslices : group_id * slice_per_group + j;
            EDGE_TYPE length = bit_matrix->slice_length_offset[sid + 1] - bit_matrix->slice_length_offset[sid];
            max_size = max_size < length ? length : max_size;
        }
        bit_matrix->group_size_offset[group_id] = max_size;
        // row_id_size += max_size * num_slice_in_group;
    }

    exclusive_scan<EDGE_TYPE>(bit_matrix->group_size_offset, num_group + 1);
    slice_mask_size = bit_matrix->group_size_offset[num_group];
    sum_row = bit_matrix->slice_length_offset[bit_matrix->nslices];
    row_id_size = slice_mask_size * slice_per_group;

    // printf("sum row = %zu, sum mask = %zu\n", slice_mask_size, row_id_size);

    // allocate the memory space for row id and mask
    bit_matrix->row_id = (int *)malloc(row_id_size * sizeof(int));
    memset(bit_matrix->row_id, -1, row_id_size * sizeof(int));
    bit_matrix->group_slice_mask = (unsigned int *)malloc(slice_mask_size * sizeof(unsigned int));
    memset(bit_matrix->group_slice_mask, 0, slice_mask_size * sizeof(unsigned int));

    int mask_type_size = sizeof(unsigned int) * 8;
#pragma omp parallel for
    for (int group_id = 0; group_id < num_group; group_id++)
    {
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        for (int j = 0; j < num_slice_in_group; j++)
        {
            int *rows = NULL;
            unsigned int *masks = NULL;
            int row_count = 0;
            int sid = group_id * slice_per_group + j > bit_matrix->nslices ? bit_matrix->nslices : group_id * slice_per_group + j;
            int slice_idx = bit_matrix->reordered_slice_idx[sid];
            int offset_in_group = mask_type_size - j * SLICE_SIZE;
            int slice_start = slice_idx * bit_matrix->slice_size;
            int slice_end = (slice_idx + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (slice_idx + 1) * bit_matrix->slice_size;
            for (int cid = slice_start; cid < slice_end; cid++)
            {
                for (EDGE_TYPE rid = csc_matrix->column_pointers[cid]; rid < csc_matrix->column_pointers[cid + 1]; rid++)
                {
                    int rowid = csc_matrix->row_indices[rid];
                    unsigned int mask = ((unsigned int)1) << (offset_in_group - 1 - (cid - slice_start));
                    // printf("mask, rowidx = %i, pos = %i, mask = %zu\n", rowid, offset_in_group - 1 - (cid - slice_start), mask);
                    merge_row_masks<unsigned int>(&rows, &masks, &row_count, rowid, mask);
                }
            }
            EDGE_TYPE offset = bit_matrix->slice_length_offset[sid];
            EDGE_TYPE mask_offset = bit_matrix->group_size_offset[group_id];
            EDGE_TYPE idx_offset = mask_offset * slice_per_group;// + j * curr_length;
            for (int i = 0; i < row_count; i++)
            {
                int rid = rows[i];
                bit_matrix->row_id[idx_offset + i * slice_per_group + j] = rid;
                bit_matrix->group_slice_mask[mask_offset + i] |= masks[i];
            }
        }
    }
    (*bit_storage) = (num_group + 1) * sizeof(int) +               // group offset
                      row_id_size * sizeof(int) +                   // row_id
                      slice_mask_size * sizeof(unsigned int);        // slice_mask
                      // bit_matrix->nslices * sizeof(int);            // reordered column blick index
    
    free(appro_slice_length);
}

void convert_csc_to_group_bit_v4(const SparseMatrixCSC *csc_matrix,
                                    SparseMatrixBIT *bit_matrix,
                                    size_t *bit_storage)
{
    bit_matrix->slice_size = SLICE_SIZE;
    bit_matrix->nrows = csc_matrix->nrows;
    bit_matrix->ncolumns = csc_matrix->ncolumns;
    bit_matrix->nnz = csc_matrix->nnz;
    bit_matrix->nslices = (bit_matrix->ncolumns + bit_matrix->slice_size - 1) / bit_matrix->slice_size;
    bit_matrix->slice_length_offset = (EDGE_TYPE *)malloc((bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));

    memset(bit_matrix->slice_length_offset, 0, (bit_matrix->nslices + 1) * sizeof(EDGE_TYPE));
    // int *appro_slice_length = (int *)malloc(bit_matrix->nslices * sizeof(int));

// Step1: Count the overall row
// #pragma omp parallel for
    for (int sid = 0; sid < bit_matrix->nslices; sid++)
    {
        int *rows = NULL;
        int row_count = 0;
        int slice_start = sid * bit_matrix->slice_size;
        int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;
        for (int cid = slice_start; cid < slice_end; cid++)
        {
            for (EDGE_TYPE j = csc_matrix->column_pointers[cid]; j < csc_matrix->column_pointers[cid + 1]; j++)
            {
                int rowidx = csc_matrix->row_indices[j];
                merge_rows(&rows, &row_count, rowidx);
            }
        }
        bit_matrix->slice_length_offset[sid] = row_count;
        // appro_slice_length[sid] = (int)ceil(row_count / 10.0) * 10;
    }
    bit_matrix->reordered_slice_idx = (int *)malloc(bit_matrix->nslices * sizeof(int));
    // get_reordered_slice_idx(bit_matrix, appro_slice_length);
    for (int i = 0; i < bit_matrix->nslices; i ++)
    {
        bit_matrix->reordered_slice_idx[i] = i;
    }

    exclusive_scan<EDGE_TYPE>(bit_matrix->slice_length_offset, bit_matrix->nslices + 1);

    int slice_per_group = sizeof(unsigned int) * 8 / SLICE_SIZE;
    int num_group = (bit_matrix->nslices + slice_per_group - 1) / slice_per_group;

    EDGE_TYPE *group_offset_tmp = (EDGE_TYPE *)malloc((num_group + 1) * sizeof(EDGE_TYPE));
    memset(group_offset_tmp, 0, (num_group + 1) * sizeof(EDGE_TYPE));
    // bit_matrix->group_size_offset = (int *)malloc((num_group + 1) * sizeof(int));
    // memset(bit_matrix->group_size_offset, 0, (num_group + 1) * sizeof(int));

    bit_matrix->long_group_offset = (int *)malloc((num_group + 1) * sizeof(int));
    memset(bit_matrix->long_group_offset, 0, (num_group + 1) * sizeof(int));

    // Step 2: Calculate the group sizes and identify groups that need splitting
    int total_new_groups = 0;

    #pragma omp parallel for
    for (int group_id = 0; group_id < num_group; group_id++) 
    {
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        int max_size = 0;
        for (int j = 0; j < num_slice_in_group; j++) 
        {
            int sid = group_id * slice_per_group > bit_matrix->nslices ? bit_matrix->nslices : group_id * slice_per_group + j;
            EDGE_TYPE length = bit_matrix->slice_length_offset[sid + 1] - bit_matrix->slice_length_offset[sid];
            max_size = max_size < length ? length : max_size;
        }
        group_offset_tmp[group_id] = max_size;
        bit_matrix->long_group_offset[group_id] = (max_size + MAX_ROWS_PER_SLICE - 1) / MAX_ROWS_PER_SLICE;
        // total_new_groups += (max_size + MAX_ROWS_PER_SLICE - 1) / MAX_ROWS_PER_SLICE;
    }
    exclusive_scan<EDGE_TYPE>(group_offset_tmp, num_group + 1);
    exclusive_scan<int>(bit_matrix->long_group_offset, num_group + 1);
    total_new_groups = bit_matrix->long_group_offset[num_group];

    // printf("num group old = %i, total groups new = %i\n", num_group, total_new_groups);

    // Allocate new arrays based on the new group size
    bit_matrix->group_size_offset = (EDGE_TYPE *)malloc((total_new_groups + 1) * sizeof(EDGE_TYPE));
    memset(bit_matrix->group_size_offset, 0, (total_new_groups + 1) * sizeof(EDGE_TYPE));
    bit_matrix->group_idx = (int *)malloc(total_new_groups * sizeof(int));
    // Step 3: Adjust group sizes and allocate arrays to store adjusted group sizes and original IDs
    int new_group_index = 0;

    #pragma omp parallel for  
    for (int group_id = 0; group_id < num_group; group_id++) 
    {
        int long_group = bit_matrix->long_group_offset[group_id];
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        EDGE_TYPE max_size = group_offset_tmp[group_id + 1] - group_offset_tmp[group_id];
        int num_new_groups = (max_size + MAX_ROWS_PER_SLICE - 1) / MAX_ROWS_PER_SLICE;
        for (int i = 0; i < num_new_groups; i++) 
        {
            bit_matrix->group_size_offset[long_group + i] = (i == num_new_groups - 1) ? max_size - (num_new_groups - 1) * MAX_ROWS_PER_SLICE : MAX_ROWS_PER_SLICE;
            bit_matrix->group_idx[long_group + i] = group_id;
        }
    }

    exclusive_scan<EDGE_TYPE>(bit_matrix->group_size_offset, total_new_groups + 1);


    EDGE_TYPE new_slice_mask_size = bit_matrix->group_size_offset[total_new_groups];
    bit_matrix->ngroups = total_new_groups;

    EDGE_TYPE new_row_id_size = new_slice_mask_size * slice_per_group;

    // printf("new mask size = %zu, new id size = %zu\n", new_slice_mask_size, new_row_id_size);

    // allocate the memory space for row id and mask
    bit_matrix->row_id = (int *)malloc(new_row_id_size * sizeof(int));
    memset(bit_matrix->row_id, -1, new_row_id_size * sizeof(int));
    bit_matrix->group_slice_mask = (unsigned int *)malloc(new_slice_mask_size * sizeof(unsigned int));
    memset(bit_matrix->group_slice_mask, 0, new_slice_mask_size * sizeof(unsigned int));


    int mask_type_size = sizeof(unsigned int) * 8;
    #pragma omp parallel for
    for (int group_id = 0; group_id < num_group; group_id++) 
    {
        int num_slice_in_group = group_id == num_group - 1 ? bit_matrix->nslices - group_id * slice_per_group : slice_per_group;
        for (int j = 0; j < num_slice_in_group; j++) 
        {
            int *rows = NULL;
            unsigned int *masks = NULL;
            int row_count = 0;
            int sid = group_id * slice_per_group + j > bit_matrix->nslices ? bit_matrix->nslices : group_id * slice_per_group + j;
            // int slice_idx = bit_matrix->reordered_slice_idx[sid];
            int offset_in_group = mask_type_size - j * SLICE_SIZE;
            int slice_start = sid * bit_matrix->slice_size;
            int slice_end = (sid + 1) * bit_matrix->slice_size >= bit_matrix->ncolumns ? bit_matrix->ncolumns : (sid + 1) * bit_matrix->slice_size;
            for (int cid = slice_start; cid < slice_end; cid++) 
            {
                for (EDGE_TYPE rid = csc_matrix->column_pointers[cid]; rid < csc_matrix->column_pointers[cid + 1]; rid++) 
                {
                    int rowid = csc_matrix->row_indices[rid];
                    unsigned int mask = ((unsigned int)1) << (offset_in_group - 1 - (cid - slice_start));
                    merge_row_masks(&rows, &masks, &row_count, rowid, mask);
                }
            }
            EDGE_TYPE mask_offset = group_offset_tmp[group_id];
            EDGE_TYPE idx_offset = mask_offset * slice_per_group;
            for (int i = 0; i < row_count; i++) 
            {
                int rid = rows[i];
                bit_matrix->row_id[idx_offset + i * slice_per_group + j] = rid;
                bit_matrix->group_slice_mask[mask_offset + i] |= masks[i];
            }
        }

    }

    (*bit_storage) = (total_new_groups + 1) * sizeof(EDGE_TYPE) +               // group offset
                      new_row_id_size * sizeof(int) +                   // row_id
                      new_slice_mask_size * sizeof(unsigned int) +         // slice_mask
                      total_new_groups * sizeof(int) +                      // balanced group_id
                      (num_group + 1)* sizeof(int);                     //long group offset
                    //   bit_matrix->nslices * sizeof(int);            // reordered column block index

    // free(appro_slice_length);
    free(group_offset_tmp);
}



void convert_matrix_to_bit(const SparseMatrixCSR *csr_matrix,
                           SparseMatrixBIT *bit_matrix,
                           size_t *csr_storage,
                           size_t *bit_storage,
                           double *t_convert,
                           const int freecsr,
                           bool *balanced,
                           bool grouped)
{
    SparseMatrixCSC csc_matrix;
    struct timeval t1, t2;

    gettimeofday(&t1, NULL);
    // convert_csr_to_csc(csr_matrix, &csc_matrix);
      csc_matrix.column_pointers = csr_matrix->row_pointers;
      csc_matrix.row_indices = csr_matrix->column_indices;
      csc_matrix.values = csr_matrix->values;
      csc_matrix.nrows = csr_matrix->nrows;
      csc_matrix.ncolumns = csr_matrix->ncolumns;
      csc_matrix.nnz = csr_matrix->nnz;

    // gettimeofday(&t2, NULL);
    // double t_convert ;//= (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    (*csr_storage) = (csr_matrix->nrows + 1) * sizeof(EDGE_TYPE) +
                   //   csr_matrix->nnz * sizeof(elem_t) +
                   csr_matrix->nnz * sizeof(int);

    // printf("csr_storage = %.2f GB\n", ((*csr_storage) * 1.0)/1e9);


    double variation = get_variation(csc_matrix.column_pointers, csc_matrix.ncolumns);
    int ave_length = csc_matrix.nnz / csc_matrix.ncolumns;
    if ((variation > 1.0 && ave_length > 40) || ave_length > 50 || variation > 5)
    {
        *balanced = true;
    }
    if (*balanced)
    {
        if (grouped)
        {
            gettimeofday(&t1, NULL);
            convert_csc_to_group_bit_v4(&csc_matrix, bit_matrix, bit_storage);
            gettimeofday(&t2, NULL);
            (*t_convert) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
            int slice_per_group = sizeof(unsigned int) * 8 / SLICE_SIZE;
            int sum_row = bit_matrix->group_size_offset[bit_matrix->ngroups] * slice_per_group;
            // printf("convert matrix to balanced-grouped bit, conversion time = %.2f ms, memory overhead = %zu\n", t_convert, *bit_storage);
        }
        else{
            gettimeofday(&t1, NULL);
            convert_csc_to_bit_balanced(&csc_matrix, bit_matrix, bit_storage);
            gettimeofday(&t2, NULL);
            (*t_convert) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
            // printf("convert matrix to balanced bit, conversion time = %.2f ms, memory overhead = %zu\n", t_convert, *bit_storage);
        }
    }
    else{
        if (grouped)
        {
            gettimeofday(&t1, NULL);
            convert_csc_to_group_bit_v3(&csc_matrix, bit_matrix, bit_storage);
            gettimeofday(&t2, NULL);
            (*t_convert) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
            int slice_per_group = sizeof(unsigned int) * 8 / SLICE_SIZE;
            int sum_row = bit_matrix->group_size_offset[bit_matrix->ngroups] * slice_per_group;
            // printf("convert matrix to grouped bit, conversion time = %.2f ms, memory overhead = %zu\n", t_convert, *bit_storage);
        }
        else{
            gettimeofday(&t1, NULL);
            convert_csc_to_bit(&csc_matrix, bit_matrix, bit_storage);
            gettimeofday(&t2, NULL);
            (*t_convert) = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
            // printf("convert matrix to bit, conversion time = %.2f ms, memory overhead = %zu\n", t_convert, *bit_storage);
        }
    }
    // free(csc_matrix.column_pointers);
    // free(csc_matrix.row_indices);
    // free(csc_matrix.values);
}


void free_sellcs_struct(SparseMatrixSELLCS *sellcs)
{
    free(sellcs->values);
    free(sellcs->column_indices);
    free(sellcs->slice_pointers);
    free(sellcs->slice_widths);
    free(sellcs->row_order);

#if defined(ENABLE_DFC)
    free(sellcs->vop_lengths);
    free(sellcs->vop_pointers);
#endif
}
#endif
