
#include "report_results.h"
#include <stdio.h>
#include <time.h>
#include "bfs.h"

#if defined(USE_OMP)
#include <omp.h> // enables use of get_num_cpus
#endif


void BFS_ReportResults(const SparseMatrixCSR *matrix, 
                       const char *group,
                       const char *name,
                       const size_t csr_storage,
                       const size_t bit_storage,
                       const double t_convert,
                       const double ave_runtime,
                       const EDGE_TYPE ave_edges,
                       const double mteps,
                       int perf_analysis)
{
    if (perf_analysis)
    {
        printf("    \"Problem summary\": {\n");
        printf("        \"Input name\": \"%s\",\n", matrix->name);
        printf("        \"Graph Num. Vertices\": %i,\n", matrix->nrows);
        printf("        \"Graph Num. Edges\": %i,\n", matrix->nnz);
        printf("    },\n");

        printf("    \"Performance statistics\": { \n");
        printf("        \"CSR storage = %.2f GB, BRS stroage = %.2f GB\n", csr_storage * 1.0 /1e9, bit_storage * 1.0/1e9);
        printf("        \"BRS / (CSR + CSC) = %.2f\n", bit_storage * 1.0 / csr_storage / 2);
        printf("        \"Time converting to BRS format [ms]\": %f,\n", t_convert);
        printf("        \"BerryBees average execution time [ms]\": %f,\n", ave_runtime);
        printf("        \"BerryBees average GTEPS\": %.2f\n", mteps / 1e3);
        printf("    },\n");
    }
    char alg_filename[200];

    char *version;

#ifdef TC
    version = "tc";
#elif defined(CC)
    version = "cc";
#elif defined(CCE)
    version = "cce";
#endif
    sprintf(alg_filename, "%s%s", "./data/", "perf_bfs.csv");

    FILE *filename = fopen(alg_filename, "a");
    fprintf(filename, "%s,%s,%i,%i,%zu,%s,%.2f,%.4f,%zu\n", 
                      group, name, matrix->nrows, matrix->ncolumns, matrix->nnz, version,
                      ave_runtime, ave_edges / ave_runtime / 1000, ave_edges);
    // Close the file
    fclose(filename);
}