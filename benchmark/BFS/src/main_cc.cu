#include "common.h"
#include "sparse_matrix.h"
#include "utils.h"
#include "report_results.h"
#include "mytimer.h"
#include "biio.h"
#include "run_bit_bfs_cc.h"
#include "bit_bfs_cpu.h"
#include "bit_bfs_tensor_cc.h"

// #include "bit_bfs_gpu.h"
// #include "group_bit_bfs.h"

void print_usage()
{
    printf("Usage: ./bfs -m <mtx filepath>]\n");
}


int main(int argc, char **argv)
{
    char *mtx_filepath = "";
    int opt, verification;
    int num_iterations = 10;
    SparseMatrixCSR csr_matrix;
    
    int perf_analysis = 0;
    int verify = 0;
    int bypass_record = 0;

    size_t align_size = 2048;

    int directed = 1;
    int start_vertex = -1;
    int *source_set;


    while ((opt = getopt(argc, argv, ":n:m:r:s:v:p:d:")) != -1)
    {
        switch (opt)
        {
        case 'n':
            num_iterations = atoi(optarg);
            break;
        case 'm':
            mtx_filepath = optarg;
            break;
        case 'r':
            start_vertex = atoi(optarg);
            break;
        case 'v':
            verify = atoi(optarg);
            break;
        case 'p':
            perf_analysis = atoi(optarg);
            break;
        case 'd':
            directed = atoi(optarg);
            break;
        case ':':
            printf("Missing value in option \'%c\'\n", optopt);
            print_usage();
            exit(1);
        case '?':
            printf("Unknown option \'%c\'\n", optopt);
            break;
        }
    }
    // printf("num_iter = %d\n", num_iterations);
    struct timeval t1, t2;

    //Loading matrix in CSR format
    gettimeofday(&t1, NULL);
    if (strcmp(mtx_filepath, ""))
    {
        csr_matrix.name = mtx_filepath;
        read_Dmatrix(&csr_matrix.nrows, &csr_matrix.ncolumns, &csr_matrix.nnz, 
                    &csr_matrix.row_pointers, &csr_matrix.column_indices, &csr_matrix.values, 
                    &csr_matrix.isSymmetric, csr_matrix.name, directed);
    }
    else
    {
        printf("You must specify a valid input method\n");
        print_usage();
        exit(1);
    }
    gettimeofday(&t2, NULL);
    double time_loadmat  = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    printf("input matrix A: ( %i, %i ) nnz = %zu\n loadfile time    = %4.5f sec\n", csr_matrix.nrows, csr_matrix.ncolumns, csr_matrix.nnz, time_loadmat/1000.0);
  

    
    size_t bit_storage = 0;
    size_t csr_storage = 0;
    double t_convert = 0;

    SparseMatrixBIT bit_matrix;
    bool balanced;
    bool grouped = SLICE_SIZE == 32 ? 0 : 1;

    convert_matrix_to_bit(&csr_matrix, &bit_matrix, &csr_storage, &bit_storage, &t_convert, 0, &balanced, grouped);

    //initialize bfs_x 
    int *colidx_x = (int *)aligned_alloc(align_size, csr_matrix.nrows * sizeof(int));
    int nnzx;

    char group[256],name[256];
    source_set = (int *)malloc(num_iterations * sizeof(int));
    if (start_vertex == -1)
    {
      get_source_set(csr_matrix.name, source_set, num_iterations, group, name);
    }
    else{
      memset(source_set, 0, num_iterations * sizeof(int));
    }


    int num_iter = 0;
    int num_vex = 1;
    int *frontier = (int *)aligned_alloc(align_size, csr_matrix.nrows * sizeof(int));

    double *iter_times = (double *)aligned_alloc(align_size, csr_matrix.nrows * sizeof(double));
    double ave_runtime;
    EDGE_TYPE ave_edges;
    double meps;

    printf("slice size = %i\n", bit_matrix.slice_size);
    run_bit_bfs(&csr_matrix, &bit_matrix, source_set, 
                colidx_x, &nnzx, &num_iter, &num_vex, frontier, iter_times, 
                balanced, grouped, 
                num_iterations,
                &ave_runtime,
                &ave_edges,
                &meps);

    BFS_ReportResults(&csr_matrix, group, name, 
                      csr_storage, bit_storage, t_convert,
                      ave_runtime, ave_edges, meps,
                      perf_analysis);

    printf("BFS CC version, average runtime = %.2f ms, perf = %.2f MEPS\n", ave_runtime, meps);


    // if (verify)
    // {
    //     int num_iter_cpu = 0;
    //     double bfs_time_cpu = 0;
    //     init_bfs(bfs_x, colidx_x, &nnzx, &num_iter_cpu, &num_vex, frontier, &bfs_time_cpu, iter_times, csr_matrix.nrows);
    //     run_bit_bfs_cpu(&csr_matrix, &bit_matrix, colidx_x, &nnzx, &num_iter_cpu, &bfs_time_cpu);

    //     if (num_iter == num_iter_cpu)
    //     {
    //         printf("Result Check...Pass!\n");
    //     }
    //     else{
    //         printf("Result Check...Fail! GPU Iter = %i, CPU Iter = %i\n", num_iter, num_iter_cpu);
    //     }
    // }


    // free(frontier);
    // free(iter_times);
    // free(colidx_x);
    // free(source_set);
}
