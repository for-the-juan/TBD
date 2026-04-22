
#ifndef _REPORT_RESULTS_H_
#define _REPORT_RESULTS_H_

#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "sparse_matrix.h"

// extern char algorithm_version[30];
// extern size_t align_size;
// extern int perf_analysis;
// extern int verify;
// extern int bypass_record;


void BFS_ReportResults(const SparseMatrixCSR *matrix, 
                       const char *group,
                       const char *name,
                       const size_t csr_storage,
                       const size_t bit_storage,
                       const double t_convert,
                       const double ave_time,
                       const EDGE_TYPE ave_edges,
                       const double mteps,
                       int perf_analysis);


void BFS_verifyReports(const SparseMatrixCSR *matrix, 
                  int num_iter,
                  int *frontier_ref);


#endif /* _REPORT_RESULTS_H_ */
