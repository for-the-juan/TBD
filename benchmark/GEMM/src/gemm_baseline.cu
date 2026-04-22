/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/**
 * Matrix multiplication: C = A * B.
 * Host code.
 *
 * This sample implements matrix multiplication which makes use of shared memory
 * to ensure data reuse, the matrix multiplication is done using tiling approach.
 * It has been written for clarity of exposition to illustrate various CUDA programming
 * principles, not with the goal of providing the most performant generic kernel for matrix multiplication.
 * See also:
 * V. Volkov and J. Demmel, "Benchmarking GPUs to tune dense linear algebra,"
 * in Proc. 2008 ACM/IEEE Conf. on Supercomputing (SC '08),
 * Piscataway, NJ: IEEE Press, 2008, pp. Art. 31:1-11.
 */

// System includes
#include <stdio.h>
#include <assert.h>

// CUDA runtime
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

// Helper functions and utilities to work with CUDA
#include <helper_functions.h>
#include <helper_cuda.h>
#include <sys/time.h>
#include <unistd.h>

#include <omp.h>

#define ERROR
/**
 * Matrix multiplication (CUDA Kernel) on the device: C = A * B
 * wA is A's width and wB is B's width
 */

void initVec(double *a, int m, int n)
{
  int init = 1325;
  for (int i = 0; i < m; i++)
  {
    for (int j = 0; j < n; j++)
    {
      init = 3125 * init % 65536;
      a[i * n + j] = (init - 32768.0) / (16384 - 1);
    }
  }
}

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

void calculate_errors(const double *result, const double *accurate, size_t n, double *max_er, double *avg_er)
{
  if (result == NULL || accurate == NULL)
  {
    printf("Error: Input arrays must not be NULL.\n");
    return;
  }
  if (n == 0)
  {
    printf("Error: Array length must be greater than 0.\n");
    return;
  }

  double max_error = -1.0;
  double sum_relative_error = 0.0;
  double relative_error = 0.0;
  int len = 0;
  for (size_t i = 0; i < n; i++)
  {
    if (accurate[i] == 0)
      continue;
    len++;
    relative_error = result[i] - accurate[i];
    if (relative_error < 0.0)
      relative_error = -relative_error;
    if (relative_error > max_error)
      max_error = relative_error;
    sum_relative_error += relative_error;
  }

  double avg_relative_error = sum_relative_error / len;
  *max_er = max_error;
  *avg_er = avg_relative_error;
  // printf("\nMaximum Absolute Error: %.17g\n", max_error);
  // printf("Average Relative Error: %.17g\n", avg_relative_error);
  // FILE *fout;
  // fout = fopen("../error.csv", "a");
  // fprintf(fout, "%.17g,%.17g\n", max_error, avg_relative_error);
  // fclose(fout);
}

/**
 * Matrix multiplication (CUDA Kernel) on the device: C = A * B
 * wA is A's width and wB is B's width
 */
void MatrixMulCPU(double *C, const double *A, const double *B,
                  int hA, int wA, int wB, double alpha, double beta)
{
  // 遍历矩阵 C 的每一行
  #pragma omp parallel for
  for (int i = 0; i < hA; ++i)
  {
    // 遍历矩阵 C 的每一列
    for (int j = 0; j < wB; ++j)
    {
      double sum = 0;
      // 内循环计算 A 的第 i 行和 B 的第 j 列的点积
      for (int k = 0; k < wA; ++k)
      {
        sum += A[i * wA + k] * B[k * wB + j];
      }
      // 按照公式更新 C 中对应的元素
      C[i * wB + j] = alpha * sum + beta * C[i * wB + j];
    }
  }
}

template <int BLOCK_SIZE>
__global__ void MatrixMulCUDA(double *C, double *A, double *B, int wA, int wB, double alpha, double beta)
{
  // Block index
  int bx = blockIdx.x;
  int by = blockIdx.y;

  // Thread index
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  // Index of the first sub-matrix of A processed by the block
  int aBegin = wA * BLOCK_SIZE * by;

  // Index of the last sub-matrix of A processed by the block
  int aEnd = aBegin + wA - 1;

  // Step size used to iterate through the sub-matrices of A
  int aStep = BLOCK_SIZE;

  // Index of the first sub-matrix of B processed by the block
  int bBegin = BLOCK_SIZE * bx;

  // Step size used to iterate through the sub-matrices of B
  int bStep = BLOCK_SIZE * wB;

  // Csub is used to store the element of the block sub-matrix
  // that is computed by the thread
  double Csub = 0;

  // Loop over all the sub-matrices of A and B
  // required to compute the block sub-matrix
  for (int a = aBegin, b = bBegin;
       a <= aEnd;
       a += aStep, b += bStep)
  {
    // Declaration of the shared memory array As used to
    // store the sub-matrix of A
    __shared__ double As[BLOCK_SIZE][BLOCK_SIZE];

    // Declaration of the shared memory array Bs used to
    // store the sub-matrix of B
    __shared__ double Bs[BLOCK_SIZE][BLOCK_SIZE];

    // Load the matrices from device memory
    // to shared memory; each thread loads
    // one element of each matrix
    As[ty][tx] = A[a + wA * ty + tx];
    Bs[ty][tx] = B[b + wB * ty + tx];

    // Synchronize to make sure the matrices are loaded
    __syncthreads();

    // Multiply the two matrices together;
    // each thread computes one element
    // of the block sub-matrix
#pragma unroll

    for (int k = 0; k < BLOCK_SIZE; ++k)
    {
      Csub += As[ty][k] * Bs[k][tx];
    }

    // Synchronize to make sure that the preceding
    // computation is done before loading two new
    // sub-matrices of A and B in the next iteration
    __syncthreads();
  }

  // Write the block sub-matrix to device memory;
  // each thread writes one element
  int c = wB * BLOCK_SIZE * by + BLOCK_SIZE * bx;
  C[c + wB * ty + tx] = alpha * Csub + beta * C[c + wB * ty + tx];
}

void ConstantInit(double *data, int size, double val)
{
  for (int i = 0; i < size; ++i)
  {
    data[i] = val;
  }
}

/**
 * Run a simple test of matrix multiplication using CUDA
 */
int MatrixMultiply(int argc, char **argv,
                   int block_size, const dim3 &dimsA,
                   const dim3 &dimsB)
{
  // Allocate host memory for matrices A and B
  unsigned int size_A = dimsA.x * dimsA.y;
  unsigned int mem_size_A = sizeof(double) * size_A;
  double *h_A;
  checkCudaErrors(cudaMallocHost(&h_A, mem_size_A));
  unsigned int size_B = dimsB.x * dimsB.y;
  unsigned int mem_size_B = sizeof(double) * size_B;
  double *h_B;
  checkCudaErrors(cudaMallocHost(&h_B, mem_size_B));
  cudaStream_t stream;
  double *result_host;
  // Initialize host memory
  // const double valB = 0.01f;
  // ConstantInit(h_A, size_A, 1.0f);
  // ConstantInit(h_B, size_B, valB);
  initVec(h_A, dimsA.x, dimsA.y);
  initVec(h_B, dimsB.x, dimsB.y);

  // Allocate device memory
  const double alpha = 1.1f;
  const double beta = 1.2f;
  double *d_A, *d_B, *d_C;

  // Allocate host matrix C
  dim3 dimsC(dimsB.x, dimsA.y, 1);
  unsigned int mem_size_C = dimsC.x * dimsC.y * sizeof(double);
  double *h_C;
  checkCudaErrors(cudaMallocHost(&h_C, mem_size_C));
  checkCudaErrors(cudaMallocHost(&result_host, mem_size_C));

  if (h_C == NULL)
  {
    fprintf(stderr, "Failed to allocate host matrix C!\n");
    exit(EXIT_FAILURE);
  }

  checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_A), mem_size_A));
  checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_B), mem_size_B));
  checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&d_C), mem_size_C));
  // Allocate CUDA events that we'll use for timing
  cudaEvent_t start, stop;
  checkCudaErrors(cudaEventCreate(&start));
  checkCudaErrors(cudaEventCreate(&stop));

  checkCudaErrors(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // copy host memory to device
  checkCudaErrors(
      cudaMemcpyAsync(d_A, h_A, mem_size_A, cudaMemcpyHostToDevice, stream));
  checkCudaErrors(
      cudaMemcpyAsync(d_B, h_B, mem_size_B, cudaMemcpyHostToDevice, stream));

  // Setup execution parameters
  dim3 threads(block_size, block_size);
  dim3 grid(dimsB.x / threads.x, dimsA.y / threads.y);
#ifdef PRECISION
  MatrixMulCUDA<32><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x, alpha, beta);
  checkCudaErrors(cudaMemcpyAsync(h_C, d_C, mem_size_C, cudaMemcpyDeviceToHost, stream));
  checkCudaErrors(cudaStreamSynchronize(stream));
  MatrixMulCPU(result_host, h_A, h_B, dimsA.x, dimsB.x, dimsB.y, alpha, beta);
  double max_error, avg_relative_error;
  calculate_errors(h_C, result_host, dimsB.x * dimsA.y, &max_error, &avg_relative_error);
  printf("Maximum Absolute Error: %.17g\n", max_error);
  printf("Average Relative Error: %.17g\n", avg_relative_error);
  FILE *ft;
  ft = fopen("./data/error_gemm.csv", "a");
  fprintf(ft, "%d,%d,%d,%s,%.17g,%.17g\n", dimsA.x, dimsA.y, dimsB.x, "baseline", max_error, avg_relative_error);
  fclose(ft);
#endif
  // Create and start timer
  printf("Computing result using CUDA Kernel...\n");
  int warmp_time = 100;
  int excution_time = 1000;
#ifdef POWER
  warmp_time = 1;
  excution_time = 500;
#endif
  // Performs warmup operation using matrixMul CUDA kernel
  for (int j = 0; j < warmp_time; j++)
  {
    if (block_size == 16)
    {
      MatrixMulCUDA<16><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x, alpha, beta);
    }
    else
    {
      MatrixMulCUDA<32><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x, alpha, beta);
    }
  }
  printf("done\n");
  // checkCudaErrors(cudaStreamSynchronize(stream));

  // // Record the start event
  // checkCudaErrors(cudaEventRecord(start, stream));

  // Execute the kernel
  // int nIter = 300;
  struct timeval t1, t2;
  gettimeofday(&t1, NULL);
#ifdef POWER
  time_log("../../power/GEMM/time");
#endif
  for (int j = 0; j < excution_time; j++)
  {
    if (block_size == 16)
    {
      MatrixMulCUDA<16><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x, alpha, beta);
    }
    else
    {
      MatrixMulCUDA<32><<<grid, threads, 0, stream>>>(d_C, d_A, d_B, dimsA.x, dimsB.x, alpha, beta);
    }
  }
  cudaDeviceSynchronize();
  gettimeofday(&t2, NULL);
  // Record the stop event
  // checkCudaErrors(cudaEventRecord(stop, stream));

  // // Wait for the stop event to complete
  // checkCudaErrors(cudaEventSynchronize(stop));

  // double msecTotal = 0.0f;
  // checkCudaErrors(cudaEventElapsedTime(&msecTotal, start, stop));
#ifdef POWER
  sleep(5);
  time_log("../../power/GEMM/time");
#endif

  // Compute and print the performance
  double msecTotal = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / excution_time;
  double flopsPerMatrixMul = 2.0 * static_cast<double>(dimsA.x) *
                             static_cast<double>(dimsA.y) *
                             static_cast<double>(dimsB.x);
  double gigaFlops = (flopsPerMatrixMul * 1.0e-9f) / (msecTotal / 1000.0f);
  printf(
      "Performance= %.2f GFlop/s, Time= %.3f msec, Size= %.0f Ops,"
      " WorkgroupSize= %u threads/block\n",
      gigaFlops, msecTotal, flopsPerMatrixMul, threads.x * threads.y);
  FILE *fout = fopen("./data/perf_gemm.csv", "a");
  fprintf(fout, "%d,%d,%d,%s,%f,%f\n", dimsA.x, dimsA.y, dimsB.x, "baseline", msecTotal, gigaFlops);
  fclose(fout);
  // Copy result from device to host
  checkCudaErrors(
      cudaMemcpyAsync(h_C, d_C, mem_size_C, cudaMemcpyDeviceToHost, stream));
  checkCudaErrors(cudaStreamSynchronize(stream));

  // printf("Checking computed result for correctness: ");
  // bool correct = true;

  // // test relative error by the formula
  // //     |<x, y>_cpu - <x,y>_gpu|/<|x|, |y|>  < eps
  // double eps = 1.e-6; // machine zero

  // for (int i = 0; i < static_cast<int>(dimsC.x * dimsC.y); i++)
  // {
  //   double abs_err = fabs(h_C[i] - (dimsA.x * valB));
  //   double dot_length = dimsA.x;
  //   double abs_val = fabs(h_C[i]);
  //   double rel_err = abs_err / abs_val / dot_length;

  //   if (rel_err > eps)
  //   {
  //     printf("Error! Matrix[%05d]=%.8f, ref=%.8f error term is > %E\n",
  //            i, h_C[i], dimsA.x * valB, eps);
  //     correct = false;
  //   }
  // }

  // printf("%s\n", correct ? "Result = PASS" : "Result = FAIL");

  // Clean up memory
  checkCudaErrors(cudaFreeHost(h_A));
  checkCudaErrors(cudaFreeHost(h_B));
  checkCudaErrors(cudaFreeHost(h_C));
  checkCudaErrors(cudaFree(d_A));
  checkCudaErrors(cudaFree(d_B));
  checkCudaErrors(cudaFree(d_C));
  checkCudaErrors(cudaEventDestroy(start));
  checkCudaErrors(cudaEventDestroy(stop));
  // printf(
  //     "\nNOTE: The CUDA Samples are not meant for performance "
  //     "measurements. Results may vary when GPU Boost is enabled.\n");

  // if (correct)
  // {
  //   return EXIT_SUCCESS;
  // }
  // else
  // {
  //   return EXIT_FAILURE;
  // }
  return 0;
}

/**
 * Program main
 */
int main(int argc, char **argv)
{
  printf("[Matrix Multiply Using CUDA] - Starting...\n");

  printf("[Matrix Multiply Using CUDA] - Starting...\n");

  if (argc < 4)
  {
    printf("Usage: %s <M> <N> <K>\n", argv[0]);
    printf("Example: %s 128 256 512\n", argv[0]);
    exit(EXIT_FAILURE);
  }

  // 从命令行参数获取矩阵尺寸
  int m = atoi(argv[1]);
  int n = atoi(argv[2]);
  int k = atoi(argv[3]);

  printf("MatrixA(%d,%d), MatrixB(%d,%d)\n", m, k, k, n);

  int dev = findCudaDevice(argc, (const char **)argv);

  int block_size = 32;

  dim3 dimsA(m, k, 1); // 设置矩阵A的尺寸
  dim3 dimsB(k, n, 1); // 设置矩阵B的尺寸

  checkCudaErrors(cudaProfilerStart());
  int matrix_result = MatrixMultiply(argc, argv, block_size, dimsA, dimsB);
  checkCudaErrors(cudaProfilerStop());

  exit(matrix_result);
}
