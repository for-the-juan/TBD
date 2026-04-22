#include "common.h"
#include "sparse_matrix.h"

void merge_path(SparseMatrixCSR *csr_matrix,
                int *colidx_x,
                int *nnzx)
{



}

void merge_bfs(SparseMatrixCSR *csr_matrix,
               int *colidx_x,
               int *nnzx)
{

    SparseMatrixCSC csc_matrix;
    convert_csr_to_csc(csr_matrix, &csc_matrix);

    while ((*nnzx) > 0)
    {
        for (int i = 0; i < (*nnzx); i ++)
        {
            int idx = colidx_x[i];
            
            
        }
    }




}