// #ifndef _SPGEMM_CUDA_CUSPARSE_
// #define _SPGEMM_CUDA_CUSPARSE_

#include "common.h"
// #include "utils.h"
// #include <cuda_runtime.h>
// #include <cusparse.h>

// #include "utils_cuda_sort.h"
// #include "utils_cuda_spgemm_subfunc.h"
// #include "utils_cuda_scan.h"
// #include "utils_cuda_segmerge.h"
// #include "utils_cuda_segsum.h"
//  #define BENCH_REPEAT 10
//  #define
#define CU_WARMUP 5
#define CU_SPGM 10

void time_log(const char *filename)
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

int spgemm_cusparse_executor(cusparseHandle_t handle, cusparseSpMatDescr_t matA,
                             const int mA,
                             const int nA,
                             const int nnzA,
                             const int *d_csrRowPtrA,
                             const int *d_csrColIdxA,
                             const MAT_VAL_TYPE *d_csrValA,
                             cusparseSpMatDescr_t matB,
                             const int mB,
                             const int nB,
                             const int nnzB,
                             const int *d_csrRowPtrB,
                             const int *d_csrColIdxB,
                             const MAT_VAL_TYPE *d_csrValB,
                             cusparseSpMatDescr_t matC,
                             const int mC,
                             const int nC,
                             unsigned long long int *nnzC,
                             int **d_csrRowPtrC,
                             int **d_csrColIdxC,
                             MAT_VAL_TYPE **d_csrValC,
                             double *run_time)
{
    struct timeval t1, t2;
    double tmp_runtime = 0;

    cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cudaDataType computeType = CUDA_R_64F;
    void *dBuffer1 = NULL, *dBuffer2 = NULL;
    size_t bufferSize1 = 0, bufferSize2 = 0;

    double alpha = 1.0f;
    double beta = 0.0f;

    cudaMalloc((void **)d_csrRowPtrC, (mC + 1) * sizeof(int));

    //--------------------------------------------------------------------------
    // SpGEMM Computation
    cusparseSpGEMMDescr_t spgemmDesc;
    cusparseSpGEMM_createDescr(&spgemmDesc);

    // ask bufferSize1 bytes for external memory
    gettimeofday(&t1, NULL);
    cusparseSpGEMM_workEstimation(handle, opA, opB,
                                  &alpha, matA, matB, &beta, matC,
                                  computeType, CUSPARSE_SPGEMM_DEFAULT,
                                  spgemmDesc, &bufferSize1, NULL);
    // cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    cudaMalloc((void **)&dBuffer1, bufferSize1);
    // inspect the matrices A and B to understand the memory requiremnent for
    // the next step
    gettimeofday(&t1, NULL);
    cusparseSpGEMM_workEstimation(handle, opA, opB,
                                  &alpha, matA, matB, &beta, matC,
                                  computeType, CUSPARSE_SPGEMM_DEFAULT,
                                  spgemmDesc, &bufferSize1, dBuffer1);
    // cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    gettimeofday(&t1, NULL);
    cusparseSpGEMM_compute(handle, opA, opB,
                           &alpha, matA, matB, &beta, matC,
                           computeType, CUSPARSE_SPGEMM_DEFAULT,
                           spgemmDesc, &bufferSize2, NULL);
    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    cudaMalloc((void **)&dBuffer2, bufferSize2);
    // ask bufferSize2 bytes for external memory

#ifdef POWER
    for (int i = 0; i < 10; i++)
    {

        cusparseSpGEMM_compute(handle, opA, opB,
                               &alpha, matA, matB, &beta, matC,
                               computeType, CUSPARSE_SPGEMM_DEFAULT,
                               spgemmDesc, &bufferSize2, dBuffer2);

        cudaDeviceSynchronize();
    }
    time_log("../../power/SpGEMM/time");
    for (int i = 0; i < 5000; i++)
    {

        cusparseSpGEMM_compute(handle, opA, opB,
                               &alpha, matA, matB, &beta, matC,
                               computeType, CUSPARSE_SPGEMM_DEFAULT,
                               spgemmDesc, &bufferSize2, dBuffer2);

        cudaDeviceSynchronize();
    }
    sleep(5);
    time_log("../../power/SpGEMM/time");
#else

    // cudaDeviceSynchronize();
    // cudaFuncSetCacheConfig(cusparseSpGEMM_compute, cudaFuncCachePreferNone);
    // cudaDeviceSynchronize();

    // compute the intermediate product of A * B
    gettimeofday(&t1, NULL);
    cusparseSpGEMM_compute(handle, opA, opB,
                           &alpha, matA, matB, &beta, matC,
                           computeType, CUSPARSE_SPGEMM_DEFAULT,
                           spgemmDesc, &bufferSize2, dBuffer2);
    // cudaDeviceSynchronize();

    // get matrix C non-zero entries C_num_nnz1

    // cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
#endif
    gettimeofday(&t1, NULL);
    int64_t C_num_rows1, C_num_cols1, C_num_nnz1;
    cusparseSpMatGetSize(matC, &C_num_rows1, &C_num_cols1, &C_num_nnz1);
    gettimeofday(&t2, NULL);
    // allocate matrix C
    cudaMalloc((void **)d_csrColIdxC, C_num_nnz1 * sizeof(int));
    cudaMalloc((void **)d_csrValC, C_num_nnz1 * sizeof(MAT_VAL_TYPE));
    // update matC with the new pointers
    gettimeofday(&t1, NULL);
    cusparseCsrSetPointers(matC, *d_csrRowPtrC, *d_csrColIdxC, *d_csrValC);
    cudaDeviceSynchronize();

    // copy the final products to the matrix C
    cusparseSpGEMM_copy(handle, opA, opB,
                        &alpha, matA, matB, &beta, matC,
                        computeType, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc);
    // cudaDeviceSynchronize();

    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    *nnzC = C_num_nnz1;
    *run_time += tmp_runtime;

    cusparseSpGEMM_destroyDescr(spgemmDesc);

    cudaFree(dBuffer1);
    cudaFree(dBuffer2);

    return 0;
}

int spgemm_cusparse_executor_warm(cusparseHandle_t handle, cusparseSpMatDescr_t matA,
                                  const int mA,
                                  const int nA,
                                  const int nnzA,
                                  const int *d_csrRowPtrA,
                                  const int *d_csrColIdxA,
                                  const MAT_VAL_TYPE *d_csrValA,
                                  cusparseSpMatDescr_t matB,
                                  const int mB,
                                  const int nB,
                                  const int nnzB,
                                  const int *d_csrRowPtrB,
                                  const int *d_csrColIdxB,
                                  const MAT_VAL_TYPE *d_csrValB,
                                  cusparseSpMatDescr_t matC,
                                  const int mC,
                                  const int nC,
                                  unsigned long long int *nnzC,
                                  int **d_csrRowPtrC,
                                  int **d_csrColIdxC,
                                  MAT_VAL_TYPE **d_csrValC,
                                  double *run_time)
{
    struct timeval t1, t2;
    double tmp_runtime = 0;

    cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cudaDataType computeType = CUDA_R_64F;
    void *dBuffer1 = NULL, *dBuffer2 = NULL;
    size_t bufferSize1 = 0, bufferSize2 = 0;

    double alpha = 1.0f;
    double beta = 0.0f;

    cudaMalloc((void **)d_csrRowPtrC, (mC + 1) * sizeof(int));

    //--------------------------------------------------------------------------
    // SpGEMM Computation
    cusparseSpGEMMDescr_t spgemmDesc;
    cusparseSpGEMM_createDescr(&spgemmDesc);

    // ask bufferSize1 bytes for external memory
    gettimeofday(&t1, NULL);
    cusparseSpGEMM_workEstimation(handle, opA, opB,
                                  &alpha, matA, matB, &beta, matC,
                                  computeType, CUSPARSE_SPGEMM_DEFAULT,
                                  spgemmDesc, &bufferSize1, NULL);
    // cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    cudaMalloc((void **)&dBuffer1, bufferSize1);
    // inspect the matrices A and B to understand the memory requiremnent for
    // the next step
    gettimeofday(&t1, NULL);
    cusparseSpGEMM_workEstimation(handle, opA, opB,
                                  &alpha, matA, matB, &beta, matC,
                                  computeType, CUSPARSE_SPGEMM_DEFAULT,
                                  spgemmDesc, &bufferSize1, dBuffer1);
    // cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    // ask bufferSize2 bytes for external memory
    gettimeofday(&t1, NULL);
    cusparseSpGEMM_compute(handle, opA, opB,
                           &alpha, matA, matB, &beta, matC,
                           computeType, CUSPARSE_SPGEMM_DEFAULT,
                           spgemmDesc, &bufferSize2, NULL);
    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    cudaMalloc((void **)&dBuffer2, bufferSize2);

    // cudaDeviceSynchronize();
    // cudaFuncSetCacheConfig(cusparseSpGEMM_compute, cudaFuncCachePreferNone);
    // cudaDeviceSynchronize();

    // compute the intermediate product of A * B
    gettimeofday(&t1, NULL);
    cusparseSpGEMM_compute(handle, opA, opB,
                           &alpha, matA, matB, &beta, matC,
                           computeType, CUSPARSE_SPGEMM_DEFAULT,
                           spgemmDesc, &bufferSize2, dBuffer2);
    // cudaDeviceSynchronize();

    // get matrix C non-zero entries C_num_nnz1
    int64_t C_num_rows1, C_num_cols1, C_num_nnz1;
    cusparseSpMatGetSize(matC, &C_num_rows1, &C_num_cols1, &C_num_nnz1);
    // cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    // allocate matrix C
    cudaMalloc((void **)d_csrColIdxC, C_num_nnz1 * sizeof(int));
    cudaMalloc((void **)d_csrValC, C_num_nnz1 * sizeof(MAT_VAL_TYPE));
    // update matC with the new pointers
    gettimeofday(&t1, NULL);
    cusparseCsrSetPointers(matC, *d_csrRowPtrC, *d_csrColIdxC, *d_csrValC);
    cudaDeviceSynchronize();

    // copy the final products to the matrix C
    cusparseSpGEMM_copy(handle, opA, opB,
                        &alpha, matA, matB, &beta, matC,
                        computeType, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc);
    // cudaDeviceSynchronize();

    gettimeofday(&t2, NULL);
    tmp_runtime += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;

    *nnzC = C_num_nnz1;
    *run_time += tmp_runtime;

    cusparseSpGEMM_destroyDescr(spgemmDesc);

    cudaFree(dBuffer1);
    cudaFree(dBuffer2);

    return 0;
}

int spgemm_cusparse(const int mA,
                    const int nA,
                    const int nnzA,
                    const int *h_csrRowPtrA,
                    const int *h_csrColIdxA,
                    const MAT_VAL_TYPE *h_csrValA,
                    const int mB,
                    const int nB,
                    const int nnzB,
                    const int *h_csrRowPtrB,
                    const int *h_csrColIdxB,
                    const MAT_VAL_TYPE *h_csrValB,
                    const int mC,
                    const int nC,
                    unsigned long long int *nnzC,
                    int **h_csrRowPtrC,
                    int **h_csrColIdxC,
                    MAT_VAL_TYPE **h_csrValC,
                    double *time_segmerge)

{
    // transfer host mem to device mem
    int *d_csrRowPtrA;
    int *d_csrColIdxA;
    MAT_VAL_TYPE *d_csrValA;
    int *d_csrRowPtrB;
    int *d_csrColIdxB;
    MAT_VAL_TYPE *d_csrValB;
    // unsigned long long int nnzC = 0;
    int *d_csrRowPtrC;
    int *d_csrColIdxC;
    MAT_VAL_TYPE *d_csrValC;

    // Matrix A in CSR
    cudaMalloc((void **)&d_csrRowPtrA, (mA + 1) * sizeof(int));
    cudaMalloc((void **)&d_csrColIdxA, nnzA * sizeof(int));
    cudaMalloc((void **)&d_csrValA, nnzA * sizeof(MAT_VAL_TYPE));

    cudaMemcpy(d_csrRowPtrA, h_csrRowPtrA, (mA + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csrColIdxA, h_csrColIdxA, nnzA * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csrValA, h_csrValA, nnzA * sizeof(MAT_VAL_TYPE), cudaMemcpyHostToDevice);

    // Matrix B in CSR
    cudaMalloc((void **)&d_csrRowPtrB, (mB + 1) * sizeof(int));
    cudaMalloc((void **)&d_csrColIdxB, nnzB * sizeof(int));
    cudaMalloc((void **)&d_csrValB, nnzB * sizeof(MAT_VAL_TYPE));

    cudaMemcpy(d_csrRowPtrB, h_csrRowPtrB, (mB + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csrColIdxB, h_csrColIdxB, nnzB * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_csrValB, h_csrValB, nnzB * sizeof(MAT_VAL_TYPE), cudaMemcpyHostToDevice);

    //--------------------------------------------------------------------------
    // CUSPARSE APIs
    cusparseHandle_t handle = NULL;
    cusparseSpMatDescr_t matA, matB, matC;

    cusparseCreate(&handle);
    // Create sparse matrix A in CSR format
    cusparseCreateCsr(&matA, mA, nA, nnzA,
                      d_csrRowPtrA, d_csrColIdxA, d_csrValA,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
    cusparseCreateCsr(&matB, mB, nB, nnzB,
                      d_csrRowPtrB, d_csrColIdxB, d_csrValB,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
    cusparseCreateCsr(&matC, mA, nB, 0,
                      NULL, NULL, NULL,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
    //--------------------------------------------------------------------------

    //  - cuda SpGEMM start!
    printf(" - cuda SpGEMM start! Benchmark runs %i times.\n", CU_SPGM);

    // if (check_result && BENCH_REPEAT > 1)
    // {
    //     printf("If check_result, Set BENCH_REPEAT to 1.\n");
    //     return -1;
    // }
    // unsigned long long int nnzCub = 0;

    // struct timeval t1, t2;
    double warm_time = 0;
    double run_time = 0;

    unsigned long long tmp_nnzC = 0;

    cudaDeviceSynchronize();

    for (int i = 0; i < CU_WARMUP; i++)
    {
        spgemm_cusparse_executor_warm(handle, matA, mA, nA, nnzA, d_csrRowPtrA, d_csrColIdxA, d_csrValA,
                                      matB, mB, nB, nnzB, d_csrRowPtrB, d_csrColIdxB, d_csrValB,
                                      matC, mC, nC, &tmp_nnzC, &d_csrRowPtrC, &d_csrColIdxC, &d_csrValC, &warm_time);
        // printf("wrm time %lf ms\n", warm_time);
    }
    cudaDeviceSynchronize();
#ifdef POWER
    spgemm_cusparse_executor(handle, matA, mA, nA, nnzA, d_csrRowPtrA, d_csrColIdxA, d_csrValA,
                             matB, mB, nB, nnzB, d_csrRowPtrB, d_csrColIdxB, d_csrValB,
                             matC, mC, nC, &tmp_nnzC, &d_csrRowPtrC, &d_csrColIdxC, &d_csrValC, &run_time);
#else
    for (int i = 0; i < CU_SPGM; i++)
    {
        spgemm_cusparse_executor_warm(handle, matA, mA, nA, nnzA, d_csrRowPtrA, d_csrColIdxA, d_csrValA,
                                 matB, mB, nB, nnzB, d_csrRowPtrB, d_csrColIdxB, d_csrValB,
                                 matC, mC, nC, &tmp_nnzC, &d_csrRowPtrC, &d_csrColIdxC, &d_csrValC, &run_time);
        // printf("run time %lf ms\n", run_time);
    }
#endif
    printf(" - cuda SpGEMM completed!\n");

    *nnzC = tmp_nnzC;
    run_time /= CU_SPGM;
    *time_segmerge = run_time;

    *h_csrRowPtrC = (int *)malloc(sizeof(int) * (mA + 1));
    *h_csrColIdxC = (int *)malloc(*nnzC * sizeof(int));
    *h_csrValC = (MAT_VAL_TYPE *)malloc(*nnzC * sizeof(MAT_VAL_TYPE));
    cudaMemcpy(*h_csrRowPtrC, d_csrRowPtrC, (mA + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(*h_csrColIdxC, d_csrColIdxC, *nnzC * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(*h_csrValC, d_csrValC, *nnzC * sizeof(MAT_VAL_TYPE), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    cudaFree(d_csrRowPtrA);
    cudaFree(d_csrColIdxA);
    cudaFree(d_csrValA);
    cudaFree(d_csrRowPtrB);
    cudaFree(d_csrColIdxB);
    cudaFree(d_csrValB);

    cudaFree(d_csrRowPtrC);
    cudaFree(d_csrColIdxC);
    cudaFree(d_csrValC);

    cusparseDestroySpMat(matA);
    cusparseDestroySpMat(matB);
    cusparseDestroySpMat(matC);
    cusparseDestroy(handle);

    return 0;
}

// #endif
