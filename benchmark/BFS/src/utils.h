#ifndef UTILS_H
#define UTILS_H
#include "common.h"
#include "sparse_matrix.h"
#include "sorting_utils.h"
inline void time_log(const char *filename)
{
  char file_path[256];
  snprintf(file_path, sizeof(file_path), "%s.txt", filename);

  FILE *time_file = fopen(file_path, "a");
  if (time_file == NULL)
  {
    fprintf(stderr, "Failed to open time log file: %s\n", file_path);
    return;
  }

  struct timeval tv;
  gettimeofday(&tv, NULL);
  time_t rawtime = tv.tv_sec;
  struct tm *timeinfo = localtime(&rawtime);
  char time_buffer[64];
  strftime(time_buffer, sizeof(time_buffer), "%Y-%m-%d %H:%M:%S", timeinfo);

  fprintf(time_file, "[%s.%06ld]\n", time_buffer, tv.tv_usec);
  fclose(time_file);
}

int validate_vector(const elem_t *y, const elem_t *y_ref, const int size);
void init_x(elem_t *x, int n, int test_case);
void memset_float(elem_t *vec, float value, int n);
void print_arr_float(int N, char *name, elem_t *vector);
void print_arr_uint(int N, char *name, int *vector);
void check_mem_alloc(void * ptr, const char * err_msg);


int *get_rows_size(const int *__restrict row_ptrs, const int nrows, int * padded_size);
int *get_rows_size_sorted(const int *row_order, const int *__restrict row_ptrs, const int nrows, int * padded_size);
int **get_rows_size_perblock(const SparseMatrixCSR *csr_matrix, const uint64_t num_blocks);

int get_multiple_of_align_size(int size);
int get_num_verticalops(const int *__restrict vrows_size, const int nrows, const int vlen, int *__restrict vblock_size);
int get_num_verticalops_blocked(int **__restrict vrows_size, const int nrows, const int vlen, int *__restrict vblock_size, const int num_blocks);

void set_active_lanes(const int *__restrict vrows_size, const int nrows, const uint32_t vlen, uint8_t *__restrict vactive_lanes);
void set_slice_vop_length(const int *__restrict rows_size, const int slice_height, uint8_t *__restrict vop_lengths);

bool spmspv_check(bool *mask, int *colidx_y, elem_t *y, int *nnzy, int *colidx_x, elem_t *x, int *nnzx);
bool spmv_check(bool *mask, elem_t *y, elem_t *x, int nrows, int *nnzx);

template<typename TYPE>
void exclusive_scan(TYPE *input, int length)
{
  if (length == 0 || length == 1)
    return;
  TYPE old_value, new_value;
  old_value = input[0];
  input[0] = 0;
  for (int i = 1; i < length; i++)
  {
    new_value = input[i];
    input[i] = old_value + input[i - 1];
    old_value = new_value;
  }
}
int MergeArr(int* a, int alen, int* b, int blen, int* c);
void init_bfs(int *colidx_x, int start_vertex, int *nnzx, 
              int *num_iter, int *num_vex, EDGE_TYPE *visited_edges,
              int *frontier, 
              double *bfs_time,
              double *iter_times,
              int nrows);

void merge_arr(int *arr_a, int *arr_b, int *res,
               int size_a, int size_b, int *res_size,
               size_t *mask, int *merge_row_order, int vlen);
void set_bit(MASK_TYPE *array, int index);
int get_bit(const MASK_TYPE *array, int index);

void merge_rows(int **rows, int *row_count, int new_row) ;

//template<typename mT>
//void merge_row_masks(int **rows, mT **masks, int *row_count, int new_row, mT new_mask);

template<typename mT>
void merge_row_masks(int **rows, mT **masks, int *row_count, int new_row, mT new_mask) {
    int left = 0, right = *row_count - 1, mid;
    while (left <= right) {
        mid = (left + right) / 2;
        if ((*rows)[mid] == new_row) {
            (*masks)[mid] |= new_mask; // Combine the mask
            return;
        } 
        else if ((*rows)[mid] < new_row) {
            left = mid + 1;
        } 
        else {
            right = mid - 1;
        }
    }
    *rows = (int *)realloc(*rows, (*row_count + 1) * sizeof(int));
    *masks = (mT *)realloc(*masks, (*row_count + 1) * sizeof(mT));
    memmove(&(*rows)[left + 1], &(*rows)[left], (*row_count - left) * sizeof(int));
    memmove(&(*masks)[left + 1], &(*masks)[left], (*row_count - left) * sizeof(mT));
    (*rows)[left] = new_row;
    (*masks)[left] = new_mask;
    (*row_count)++;
}

double get_variation(const EDGE_TYPE *offset_array, const int size);

void get_reordered_slice_idx(SparseMatrixBIT *bit_matrix, int *slice_length);

void get_source_set(char *filename, int *source_set, int num_iterations, char *group, char *name);

EDGE_TYPE get_visit_edges(SparseMatrixCSR *csr_matrix, unsigned int *mask_res, int mask_y_size);


#endif // UTILS_H
