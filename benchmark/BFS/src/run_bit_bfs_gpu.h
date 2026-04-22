#ifndef RUN_BIT_BFS_H
#define RUN_BIT_BFS_H
#include "common.h"
#include "sparse_matrix.h"
#include "utils.h"
#include "bit_bfs_gpu.h"
// #include "bit_bfs_tensor_cc.h"
#include "group_bit_bfs.h"
// #include "group_bit_tensor.h"

void run_bit_bfs(SparseMatrixCSR *csr_matrix,
                 SparseMatrixBIT *bit_matrix,
                 int *source_set,
                 int *colidx_x,
                 int *nnzx,
                 int *num_iter,
                 int *num_vex,
                 int *frontier,
                 double *iter_times,
                 bool balanced,
                 bool grouped,
                 const int num_iterations,
                 double *ave_time,
                 EDGE_TYPE *ave_edges,
                 double *meps)
{
  double bfs_time = 0;
  EDGE_TYPE visited_edges = 0;
  long long edges_sum = 0;
  double time_sum = 0;
  double meps_tmp;
  EDGE_TYPE edges_avg = 0;

  int mma_count = 0;

  if (grouped)
  {
    // warm up
    for (int i = 0; i < 5; i++)
    {
      int start_vertex = source_set[i];

      init_bfs(colidx_x, start_vertex, nnzx, num_iter, num_vex, &visited_edges, frontier, &bfs_time, iter_times, bit_matrix->nrows);
      run_group_bit_bfs_gpu(csr_matrix, bit_matrix, colidx_x, nnzx, num_iter, &bfs_time, &visited_edges, frontier, iter_times, 0, balanced, 1);
      // sleep(1);
      // run_group_bit_bfs_tensor_cc(csr_matrix, bit_matrix, colidx_x, nnzx, num_iter, &bfs_time, &visited_edges, frontier, iter_times, 0, balanced, &mma_count);
    }
    //  run GPU BFS
    time_sum = 0;

    for (int i = 0; i < num_iterations; i++)
    {
      int start_vertex = source_set[i];
      // printf("source = %i\n", start_vertex);
      init_bfs(colidx_x, start_vertex, nnzx, num_iter, num_vex, &visited_edges, frontier, &bfs_time, iter_times, bit_matrix->nrows);
      run_group_bit_bfs_gpu(csr_matrix, bit_matrix, colidx_x, nnzx, num_iter, &bfs_time, &visited_edges, frontier, iter_times, 1, balanced, i);
      // sleep(1);
      // run_group_bit_bfs_tensor_cc(csr_matrix, bit_matrix, colidx_x, nnzx, num_iter, &bfs_time, &visited_edges, frontier, iter_times, 1, balanced, &mma_count);

      time_sum += bfs_time;
      edges_sum += visited_edges;
      meps_tmp = visited_edges / bfs_time / 1e3;
    }

    (*ave_time) = time_sum / num_iterations;
    (*meps) = edges_sum / time_sum / 1e3;
    (*ave_edges) = edges_sum / num_iterations;

    // printf("mma_count = %d\n", mma_count);
  }
  else
  {
    // warm up
    for (int i = 0; i < 5; i++)
    {
      int start_vertex = source_set[i];
      init_bfs(colidx_x, start_vertex, nnzx, num_iter, num_vex, &visited_edges, frontier, &bfs_time, iter_times, bit_matrix->nrows);
      run_bit_bfs_gpu(csr_matrix, bit_matrix, colidx_x, nnzx, num_iter, &bfs_time, &visited_edges, frontier, iter_times, 0, balanced, 1);
      // sleep(1);
      // run_bit_bfs_tensor_cc(csr_matrix, bit_matrix, colidx_x, nnzx, num_iter, &bfs_time, &visited_edges, frontier, iter_times, 0, balanced);
    }
    // run GPU BFS
    time_sum = 0;

    for (int i = 0; i < num_iterations; i++)
    {
      int start_vertex = source_set[i];
      // printf("source = %i\n", start_vertex);
      init_bfs(colidx_x, start_vertex, nnzx, num_iter, num_vex, &visited_edges, frontier, &bfs_time, iter_times, bit_matrix->nrows);
      run_bit_bfs_gpu(csr_matrix, bit_matrix, colidx_x, nnzx, num_iter, &bfs_time, &visited_edges, frontier, iter_times, 1, balanced, i);
      // sleep(1);
      // run_bit_bfs_tensor_cc(csr_matrix, bit_matrix, colidx_x, nnzx, num_iter, &bfs_time, &visited_edges, frontier, iter_times, 1, balanced);
      printf("visited edges = %zu\n", visited_edges);
      time_sum += bfs_time;
      edges_sum += visited_edges;

      meps_tmp = visited_edges / bfs_time / 1e3;
    }

    (*ave_time) = time_sum / num_iterations;
    (*meps) = edges_sum / time_sum / 1e3;
    (*ave_edges) = edges_sum / num_iterations;
  }
}

#endif