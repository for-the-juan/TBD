#if !defined(BIIO_H_)
#define BIIO_H_

#define PRINT_INFO

#ifdef PRINT_INFO
#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "", ##args)
#else
#define INFO_LOG(fmt, args...)
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/mman.h>
#include <fcntl.h>

#include "mmio_highlevel.h"
#include "mmio_lowlevel.h"

template <
    typename offset_t,
    typename index_t,
    typename value_t>
int binary_read_csr(int *row, int *col, int *nnz, int **row_ptr, int **col_idx, value_t **val, const char *filename)
{
    FILE *fp = NULL;
    fp = fopen(filename, "r+");
    if (fp == NULL)
    {
        INFO_LOG("binary file %s don't exit\n", filename);
        return -1;
    }
    if (1 != fread(row, sizeof(int), 1, fp))
    {
        INFO_LOG("read row error\n");
        return -1;
    }

    if (1 != fread(col, sizeof(int), 1, fp))
    {
        INFO_LOG("read col error\n");
        return -1;
    }
    if (1 != fread(nnz, sizeof(int), 1, fp))
    {
        INFO_LOG("read nnz error\n");
        return -1;
    }

    *row_ptr = (int *)malloc(sizeof(int) * (*row + 1));
    if ((*row + 1) != fread(*row_ptr, sizeof(int), *row + 1, fp))
    {
        INFO_LOG("read row_ptr error\n");
        return -1;
    }

    *col_idx = (int *)malloc(sizeof(int) * (*nnz));
    if ((*nnz) != fread(*col_idx, sizeof(int), (*nnz), fp))
    {
        INFO_LOG("read col_idx error\n");
        return -1;
    }

    *val = (value_t *)malloc(sizeof(value_t) * (*nnz));
    if ((*nnz) != fread(*val, sizeof(value_t), (*nnz), fp))
    {
        INFO_LOG("read val error\n");
        return -1;
    }

    fclose(fp);

    return 0;
}

template <
    typename offset_t,
    typename index_t,
    typename value_t>
void binary_write_csr(int row, int col, int nnz, int *row_ptr, int *col_idx, value_t *val, const char *filename)
{

    INFO_LOG("write binary file %s\n", filename);
    FILE *fp = fopen(filename, "w+");
    if (fp != NULL)
    {
        INFO_LOG("write row is %d col is %d nnz is %d\n", row, col, nnz);
        fwrite(&row, sizeof(int), 1, fp);
        fwrite(&col, sizeof(int), 1, fp);
        fwrite(&nnz, sizeof(int), 1, fp);
        fwrite(row_ptr, sizeof(int), row + 1, fp);
        fwrite(col_idx, sizeof(int), nnz, fp);
        fwrite(val, sizeof(value_t), nnz, fp);
    }
    else
    {
        INFO_LOG("open error\n");
        return;
    }

    fclose(fp);
    return;
}
template <
    typename offset_t,
    typename index_t,
    typename value_t>
void read_Dmatrix_convert(int *row, int *col, int *nnz, int **row_ptr, int **col_idx, value_t **val, int *isSymmeticeR, const char *filename)
{
    char binary_name[512];
    int file_length = strlen(filename);
    strcpy(binary_name, filename);
    binary_name[file_length - 1] = 'd';
    binary_name[file_length - 2] = 'b';
    binary_name[file_length - 3] = 'c';
    bool is_directed;
    bool is_pattern;
    int flag = binary_read_csr<offset_t, index_t, value_t>(row, col, nnz, row_ptr, col_idx, val, binary_name);
    if (flag == -1)
    {
        INFO_LOG("read file name is %s\n", filename);
        mmio_info<offset_t, index_t, value_t>(row, col, nnz, isSymmeticeR, filename, is_pattern, is_directed);
        INFO_LOG("row %d, col %d, nnz %d\n", *row, *col, *nnz);
        *row_ptr = (int *)malloc(sizeof(int) * (*row + 1));
        *col_idx = (int *)malloc(sizeof(int) * (*nnz));
        *val = (value_t *)malloc(sizeof(value_t) * (*nnz));
        mmio_data<offset_t, index_t, value_t>(*row_ptr, *col_idx, *val, filename, is_pattern, is_directed);
        INFO_LOG("begin write binary file\n");
        binary_write_csr<offset_t, index_t, value_t>(*row, *col, *nnz, *row_ptr, *col_idx, *val, binary_name);
        INFO_LOG("end write binary file\n");
    }
    else
    {
        INFO_LOG("read binary file %s\n", binary_name);
    }
    return;
}
template <
    typename offset_t,
    typename index_t,
    typename value_t>
void read_Dmatrix(int *row, int *col, int *nnz, int **row_ptr, int **col_idx, value_t **val, int *isSymmeticeR, const char *filename, bool is_pattern, bool is_directed)
{
    MM_typecode matcode;
    FILE *f;
    if ((f = fopen(filename, "r")) == NULL)
        return ;

    if (mm_read_banner_binary(f, &matcode) != 0)
    {
        printf("Could not process Matrix Market banner.\n");
        return ;
    }
    if ( mm_is_symmetric( matcode ) || mm_is_hermitian( matcode ) )
    {
        *isSymmeticeR = 1;
    }


    int name_len = strlen(filename);
    if (filename[name_len - 3] == 'c' && filename[name_len - 2] == 'b' && filename[name_len - 1] == 'd')
    {
        printf("read binary file %s\n", filename);
        binary_read_csr<offset_t, index_t, value_t>(row, col, nnz, row_ptr, col_idx, val, filename);
    }
    else if (filename[name_len - 3] == 'm' && filename[name_len - 2] == 't' && filename[name_len - 1] == 'x')
    {
        printf("read regular file %s\n", filename);
        mmio_info<offset_t, index_t, value_t>(row, col, nnz, isSymmeticeR, filename, is_pattern, is_directed);
        *row_ptr = (int *)malloc(sizeof(int) * (*row + 1));
        *col_idx = (int *)malloc(sizeof(int) * (*nnz));
        *val = (value_t *)malloc(sizeof(value_t) * (*nnz));
        mmio_data<offset_t, index_t, value_t>(*row_ptr, *col_idx, *val, filename, is_pattern, is_directed);
    }
    else
    {
        INFO_LOG("File type unsupport\n");
    }
    return;
}

#endif // BIIO_H_