/*
 * Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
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
#include "half.hpp"
#include "header.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cuda_runtime_api.h>
#include <iostream>

// #define Npar 32
// #define Npar 51200
#define datatype double

double delt = 0.001;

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
  // printf("Maximum Absolute Error: %.17g\n", max_error);
  // printf("Average Relative Error: %.17g\n", avg_relative_error);
  // FILE *fout;
  // fout = fopen("data/error_spmv.csv", "a");
  // fprintf(fout, "%.17g,%.17g\n", max_error, avg_relative_error);
  // fclose(fout);
}
void cpu_calculate_scale(double px, double py, double pz,
                         double minx, double miny, double minz,
                         double maxx, double maxy, double maxz,
                         double &alpha, double &beta, double &gamma)
{
  // 采用线性比例：alpha = (maxx - px) / (maxx - minx) 等
  alpha = (maxx - px) / (maxx - minx);
  beta = (maxy - py) / (maxy - miny);
  gamma = (maxz - pz) / (maxz - minz);
  return;
}

// 用于填充矩阵 Pmat，过程与 GPU 中 fillpmat 一致
void cpu_fillpmat(double *Pmat, double vx, double vy, double vz, int tid,
                  double alpha, double beta)
{
  // tid 用于取余，模拟 GPU 中每个粒子线程的“lane id”
  int colid = tid % 32;
  double scale = (1 - alpha) * (1 - beta);
  Pmat[colid] = scale * vx;
  Pmat[colid + 32] = scale * vy;
  Pmat[colid + 64] = scale * vz;

  colid += 96;
  scale = alpha * (1 - beta);
  Pmat[colid] = scale * vx;
  Pmat[colid + 32] = scale * vy;
  Pmat[colid + 64] = scale * vz;

  colid += 96;
  scale = alpha * beta;
  Pmat[colid] = scale * vx;
  Pmat[colid + 32] = scale * vy;
  Pmat[colid + 64] = scale * vz;

  colid += 96;
  scale = (1 - alpha) * beta;
  Pmat[colid] = scale * vx;
  Pmat[colid + 32] = scale * vy;
  Pmat[colid + 64] = scale * vz;

  colid += 96;
  Pmat[colid] = 0.0;
  Pmat[colid + 32] = 0.0;
  Pmat[colid + 64] = 0.0;
  Pmat[colid + 96] = 0.0;
  return;
}

// 矩阵乘法：将 8x16 矩阵 A 与 16x32 矩阵 B 相乘，存入 8x32 矩阵 C
// 与 GPU 版 matmultid 保持相同（注意矩阵均以列主序存储）
void cpu_gemm(double *A, double *B, double *C)
{
  for (int i = 0; i < 8; i++)
  {
    for (int j = 0; j < 32; j++)
    {
      double sum = 0.0;
      for (int k = 0; k < 16; k++)
      {
        sum += A[i + k * 8] * B[k * 32 + j];
      }
      C[i * 32 + j] = sum;
    }
  }
}

// 从结果矩阵中提取更新向量，与 GPU 版本 dumpaccmat 相同
void cpu_dumpaccmat(double *accmat, double &vx, double &vy, double &vz, int tid, double gamma)
{
  int colid = tid % 32;
  vx = (1 - gamma) * accmat[colid] + gamma * accmat[colid + 96];
  vy = (1 - gamma) * accmat[colid + 16] + gamma * accmat[colid + 96 + 16];
  vz = (1 - gamma) * accmat[colid + 32] + gamma * accmat[colid + 96 + 32];
  return;
}

//------------------------------------------------------------------------------
// CPU 版本的 update_position_cpu
// 该函数逻辑与 GPU kernel 中循环的流程一致：
// 1. 调用 calculate_TmatSmat_cpu 得到 Tmat 与 Smat（均为 8x16 矩阵，以列主序存放）
// 2. 对每个粒子，循环 nsteps 次：
//    - 计算缩放因子 alpha, beta, gamma
//    - 用 fillpmat 填充一个局部缓冲区 Pmat（大小 16*32）
//    - 用 cpu_gemm 将 Tmat/Smat 与 Pmat 相乘，得到 8x32 的结果矩阵 accmat
//    - 用 dumpaccmat 提取出 tx, ty, tz，用于更新速度、位置

void calculate_TmatSmat_cpu(double *Tmat, double *Smat, Cell &cell, double delt)
{
  double tscal[3], tmag;
  double particlecharge = 1.0;
  double particlemass = 1.0;

  // ordering the matrices in column major
  for (int i = 0; i < 8; i++)
  {
    double fac = (particlecharge * delt * cell.Bmag[i]) / (2 * particlemass);
    tscal[0] = fac * cell.Bx[i];
    tscal[1] = fac * cell.By[i];
    tscal[2] = fac * cell.Bz[i];
    tmag =
        sqrt(tscal[0] * tscal[0] + tscal[1] * tscal[1] + tscal[2] * tscal[2]);
    tmag = tmag + 1;
    tmag = 2 / tmag;

    int off;
    if (i < 4)
    {
      off = i * 8 * 3;
    }
    else
    {
      off = 3 + (i - 4) * 8 * 3;
    }

    int idx = off;
    int dsz = 8;
    Tmat[idx] = (0.0);
    Tmat[idx + 1] = (tscal[2]);
    Tmat[idx + 2] = (-1 * tscal[1]);
    Tmat[off + dsz * 1] = (-1 * tscal[2]);
    Tmat[off + dsz * 1 + 1] = (0.0);
    Tmat[off + dsz * 1 + 2] = (tscal[0]);
    Tmat[off + dsz * 2] = (tscal[1]);
    Tmat[off + dsz * 2 + 1] = (-1 * tscal[0]);
    Tmat[off + dsz * 2 + 2] = (0.0);

    tscal[0] *= tmag;
    tscal[1] *= tmag;
    tscal[2] *= tmag;

    Smat[idx] = (0.0);
    Smat[idx + 1] = (tscal[2]);
    Smat[idx + 2] = (-1 * tscal[1]);
    Smat[off + dsz * 1] = (-1 * tscal[2]);
    Smat[off + dsz * 1 + 1] = (0.0);
    Smat[off + dsz * 1 + 2] = (tscal[0]);
    Smat[off + dsz * 2] = (tscal[1]);
    Smat[off + dsz * 2 + 1] = (-1 * tscal[0]);
    Smat[off + dsz * 2 + 2] = (0.0);
  }
  return;
}

void update_position_cpu(Cell *cell, particlearray &p, unsigned int particle,
                         double delt, int Nts)
{
  const int nsz = 8 * 16; // 矩阵尺寸
  double Tmat[nsz], Smat[nsz];
  memset((void *)Tmat, 0, nsz * sizeof(double));
  memset((void *)Smat, 0, nsz * sizeof(double));
  // 计算 Tmat 与 Smat，注意 calculate_TmatSmat_cpu 已在 GPU 版中使用，这里直接调用即可
  calculate_TmatSmat_cpu(Tmat, Smat, *cell, delt);

  // 取得单元格边界
  double minx = cell->minx, miny = cell->miny, minz = cell->minz;
  double maxx = cell->maxx, maxy = cell->maxy, maxz = cell->maxz;
  double alpha[32], beta[32], gamma[32];
  double vprimemag[32];
  double tx[32], ty[32], tz[32];
  double Pmat[16 * 32];
  double accmat[8 * 32];
  // 对每个粒子依次更新
  for (unsigned int j = 0; j < particle; j += 32)
  {
    // printf("j = %d, ", j);
    memset(alpha, 0, 32 * sizeof(double));
    memset(beta, 0, 32 * sizeof(double));
    memset(gamma, 0, 32 * sizeof(double));
    memset(vprimemag, 0, 32 * sizeof(double));
    memset(tx, 0, 32 * sizeof(double));
    memset(ty, 0, 32 * sizeof(double));
    memset(tz, 0, 32 * sizeof(double));
    memset(Pmat, 0, sizeof(Pmat));
    memset(accmat, 0, sizeof(accmat));
    for (int step = 0; step < Nts; step++)
    {
      // printf("%d, ",step);
      for (int i = j; i < j + 32; i++)
      {
        cpu_calculate_scale(p.x[i], p.y[i], p.z[i],
                            minx, miny, minz,
                            maxx, maxy, maxz,
                            alpha[i - j], beta[i - j], gamma[i - j]);
      }

      // 局部缓冲区：Pmat 尺寸为 16*32, accmat 尺寸为 8*32

      // 第一步：用原速度填充 Pmat，再用 Tmat 计算 tx,ty,tz
      for (int i = j; i < j + 32; i++)
      {
        cpu_fillpmat(Pmat, p.vx[i], p.vy[i], p.vz[i], i, alpha[i - j], beta[i - j]);
      }
      cpu_gemm(Tmat, Pmat, accmat);

      for (int i = j; i < j + 32; i++)
        cpu_dumpaccmat(accmat, tx[i - j], ty[i - j], tz[i - j], i, gamma[i - j]);

      for (int i = j; i < j + 32; i++)
      {
        tx[i - j] = -tx[i - j];
        ty[i - j] = -ty[i - j];
        tz[i - j] = -tz[i - j];
        tx[i - j] = p.vx[i] + tx[i - j] * p.vmag[i];
        ty[i - j] = p.vy[i] + ty[i - j] * p.vmag[i];
        tz[i - j] = p.vz[i] + tz[i - j] * p.vmag[i];
      }

      for (int i = j; i < j + 32; i++)
      {
        vprimemag[i - j] = sqrt(tx[i - j] * tx[i - j] + ty[i - j] * ty[i - j] + tz[i - j] * tz[i - j]);
      }
      for (int i = j; i < j + 32; i++)
      {
        tx[i - j] /= vprimemag[i - j];
        ty[i - j] /= vprimemag[i - j];
        tz[i - j] /= vprimemag[i - j];
      }

      // 第二步：用“更新后速度”填充 Pmat，再用 Smat 计算修正量
      // memset(Pmat, 0, sizeof(Pmat));
      // memset(accmat, 0, sizeof(accmat));
      for (int i = j; i < j + 32; i++)
        cpu_fillpmat(Pmat, tx[i - j], ty[i - j], tz[i - j], i, alpha[i - j], beta[i - j]);
      cpu_gemm(Smat, Pmat, accmat);
      for (int i = j; i < j + 32; i++)
        cpu_dumpaccmat(accmat, tx[i - j], ty[i - j], tz[i - j], i, gamma[i - j]);
      for (int i = j; i < j + 32; i++)
      {
        tx[i - j] = -tx[i - j];
        ty[i - j] = -ty[i - j];
        tz[i - j] = -tz[i - j];
        tx[i - j] = p.vx[i] + tx[i - j] * vprimemag[i - j];
        ty[i - j] = p.vy[i] + ty[i - j] * vprimemag[i - j];
        tz[i - j] = p.vz[i] + tz[i - j] * vprimemag[i - j];
      }
      for (int i = j; i < j + 32; i++)
        vprimemag[i - j] = sqrt(tx[i - j] * tx[i - j] + ty[i - j] * ty[i - j] + tz[i - j] * tz[i - j]);
      // 更新粒子速度（方向归一化）
      for (int i = j; i < j + 32; i++)
      {
        p.vmag[i] = vprimemag[i - j];
        p.vx[i] = tx[i - j] / vprimemag[i - j];
        p.vy[i] = ty[i - j] / vprimemag[i - j];
        p.vz[i] = tz[i - j] / vprimemag[i - j];
        // 更新粒子位置
        p.x[i] += tx[i - j] * delt;
        p.y[i] += ty[i - j] * delt;
        p.z[i] += tz[i - j] * delt;
      }

    } // end for step
  } // end for particle
}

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

int main(int argc, char *argv[])
{
  int Npar = (argc > 1) ? atoi(argv[1]) : 51200;
  particle *pp = (particle *)malloc(sizeof(particle) * Npar);
  particlearray h_p, d_p;
  int nsteps = 2000;
  particle &P1 = pp[0];
  magneticF B;
  particle *d_P;
  magneticF *d_b;
  double *outx, *outy, *outz;
  double *d_outx, *d_outy, *d_outz;
  Cell cell, *d_cell;
  Shape *d_s0, *d_s1;
  Deposition *d_depo;

  outx = (double *)malloc(nsteps * sizeof(double));
  outy = (double *)malloc(nsteps * sizeof(double));
  outz = (double *)malloc(nsteps * sizeof(double));
  h_p.x = (double *)malloc(Npar * sizeof(double));
  h_p.y = (double *)malloc(Npar * sizeof(double));
  h_p.z = (double *)malloc(Npar * sizeof(double));
  h_p.vx = (double *)malloc(Npar * sizeof(double));
  h_p.vy = (double *)malloc(Npar * sizeof(double));
  h_p.vz = (double *)malloc(Npar * sizeof(double));
  h_p.vmag = (double *)malloc(Npar * sizeof(double));

  int init = 1325;
  for (int i = 0; i < Npar; i++)
  {
    particle &P = pp[i];
    init_system(P, B);
    init = 3125 * init % 65536;
    P.x = (init - 32768.0) / (16384 - 1);
    init = 3125 * init % 65536;
    P.y = (init - 32768.0) / (16384 - 1);
    init = 3125 * init % 65536;
    P.z = (init - 32768.0) / (16384 - 1);
    h_p.x[i] = P.x;
    h_p.y[i] = P.y;
    h_p.z[i] = P.z;
    h_p.vx[i] = P.vx;
    h_p.vy[i] = P.vy;
    h_p.vz[i] = P.vz;
    h_p.vmag[i] = P.vmag;
  }
  init_cell(cell, B);

  cudaErrCheck(cudaDeviceReset());
  // cudaErrCheck(cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeFourByte));
  cudaErrCheck(cudaMalloc((void **)(&d_cell), sizeof(Cell)));
  cudaErrCheck(cudaMalloc((void **)(&(d_p.x)), Npar * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&(d_p.y)), Npar * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&(d_p.z)), Npar * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&(d_p.vx)), Npar * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&(d_p.vy)), Npar * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&(d_p.vz)), Npar * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&(d_p.vmag)), Npar * sizeof(double)));

  cudaErrCheck(cudaMalloc((void **)(&(d_s0)), Npar * sizeof(Shape)));
  cudaErrCheck(cudaMalloc((void **)(&(d_s1)), Npar * sizeof(Shape)));
  cudaErrCheck(cudaMalloc((void **)(&(d_depo)), Npar * sizeof(Deposition)));

  cudaErrCheck(cudaMalloc((void **)(&d_P), Npar * sizeof(particle)));
  cudaErrCheck(cudaMalloc((void **)(&d_b), sizeof(magneticF)));
  cudaErrCheck(cudaMalloc((void **)(&d_outx), nsteps * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&d_outy), nsteps * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&d_outz), nsteps * sizeof(double)));
  cudaErrCheck(cudaMemcpy(d_P, pp, Npar * sizeof(particle), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(d_b, &B, sizeof(magneticF), cudaMemcpyHostToDevice));

  cudaErrCheck(cudaMemcpy(d_cell, &cell, sizeof(Cell), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(d_p.x, h_p.x, Npar * sizeof(double), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(d_p.y, h_p.y, Npar * sizeof(double), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(d_p.z, h_p.z, Npar * sizeof(double), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(d_p.vx, h_p.vx, Npar * sizeof(double), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(d_p.vy, h_p.vy, Npar * sizeof(double), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(d_p.vz, h_p.vz, Npar * sizeof(double), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(d_p.vmag, h_p.vmag, Npar * sizeof(double), cudaMemcpyHostToDevice));

  update_position_gpu(d_cell, d_p, Npar, delt, nsteps, d_outx, d_outy, d_outz);
  double *gpu_x = (double *)malloc(Npar * sizeof(double));
  double *gpu_y = (double *)malloc(Npar * sizeof(double));
  double *gpu_z = (double *)malloc(Npar * sizeof(double));

  cudaErrCheck(cudaMemcpy(gpu_x, d_p.x, Npar * sizeof(double), cudaMemcpyDeviceToHost));
  cudaErrCheck(cudaMemcpy(gpu_y, d_p.y, Npar * sizeof(double), cudaMemcpyDeviceToHost));
  cudaErrCheck(cudaMemcpy(gpu_z, d_p.z, Npar * sizeof(double), cudaMemcpyDeviceToHost));

#ifdef PRECISION
  particlearray cpu_p;
  cpu_p.x = (double *)malloc(Npar * sizeof(double));
  cpu_p.y = (double *)malloc(Npar * sizeof(double));
  cpu_p.z = (double *)malloc(Npar * sizeof(double));
  cpu_p.vx = (double *)malloc(Npar * sizeof(double));
  cpu_p.vy = (double *)malloc(Npar * sizeof(double));
  cpu_p.vz = (double *)malloc(Npar * sizeof(double));
  cpu_p.vmag = (double *)malloc(Npar * sizeof(double));
  memcpy(cpu_p.x, h_p.x, Npar * sizeof(double));
  memcpy(cpu_p.y, h_p.y, Npar * sizeof(double));
  memcpy(cpu_p.z, h_p.z, Npar * sizeof(double));
  memcpy(cpu_p.vx, h_p.vx, Npar * sizeof(double));
  memcpy(cpu_p.vy, h_p.vy, Npar * sizeof(double));
  memcpy(cpu_p.vz, h_p.vz, Npar * sizeof(double));
  memcpy(cpu_p.vmag, h_p.vmag, Npar * sizeof(double));
  update_position_cpu(&cell, cpu_p, Npar, delt, nsteps);

  double *gpu_result = (double *)malloc(3 * Npar * sizeof(double));
  double *cpu_result = (double *)malloc(3 * Npar * sizeof(double));
  if (!gpu_result || !cpu_result)
  {
    fprintf(stderr, "Memory allocation failed.\n");
    return 1;
  }

  for (size_t i = 0; i < Npar; i++)
  {
    gpu_result[i] = gpu_x[i];
    gpu_result[i + Npar] = gpu_y[i];
    gpu_result[i + 2 * Npar] = gpu_z[i];
  }

  // 合并 cpu 数组到 cpu_result 中
  for (size_t i = 0; i < Npar; i++)
  {
    cpu_result[i] = cpu_p.x[i];
    cpu_result[i + Npar] = cpu_p.y[i];
    cpu_result[i + 2 * Npar] = cpu_p.z[i];
  }
  // for (int i = 0; i < 65536; i++)
  // {
  //   if (fabs(cpu_p.x[i] - gpu_x[i]) > 1e-6)
  //   {
  //     printf("%d, %.8lf, %.8lf\n", i, cpu_p.x[i], gpu_x[i]);
  //   }
  // }
  // for (int i = 0; i < 65536; i++)
  // {
  //   if (fabs(cpu_p.y[i] - gpu_y[i]) > 1e-6)
  //   {
  //     printf("%d, %.8lf, %.8lf\n", i, cpu_p.y[i], gpu_y[i]);
  //   }
  // }
  // for (int i = 0; i < 65536; i++)
  // {
  //   if (fabs(cpu_p.z[i] - gpu_z[i]) > 1e-6)
  //   {
  //     printf("%d, %.8lf, %.8lf\n", i, cpu_p.x[i], gpu_z[i]);
  //   }
  // }

  const char *kernelname;
#ifdef TENSORCORE
  kernelname = "tc";
#elif defined(CUDACORE)
  kernelname = "cc";
#elif defined(BASELINE)
  kernelname = "baseline";
#endif


  double max_error, avg_relative_error;
  calculate_errors(gpu_result, cpu_result, 3 * Npar, &max_error, &avg_relative_error);

  printf("Maximum Absolute Error: %.17g\n", max_error);
  printf("Average Relative Error: %.17g\n", avg_relative_error);
  FILE *fout;
  fout = fopen("data/error_pic.csv", "a");
  fprintf(fout, "%d,%s,%.17g,%.17g\n", Npar, kernelname, max_error, avg_relative_error);
  fclose(fout);
#endif

  return 0;
}

// CPU version of borris transport. Not used in main code. only serves as
// reference implementation
void update_position_borris(particle &p, magneticF &b)
{
  // The electric filed is put to zero. Edit the code to add it.
  datatype vminus[3], vprime[3], tvec[3], svec[3];
  double tscal[3];
  vminus[0] = (datatype)p.vx;
  vminus[1] = (datatype)p.vy;
  vminus[2] = (datatype)p.vz;

  double fac = (p.c * delt * b.mag) / (2 * p.m);
  tscal[0] = fac * b.x;
  tscal[1] = fac * b.y;
  tscal[2] = fac * b.z;
  double tmag =
      sqrt(tscal[0] * tscal[0] + tscal[1] * tscal[1] + tscal[2] * tscal[2]);
  tmag = tmag + 1;
  tmag = 2 / tmag;

  tvec[0] = (datatype)tscal[0];
  tvec[1] = (datatype)tscal[1];
  tvec[2] = (datatype)tscal[2];

  tscal[0] *= tmag;
  tscal[1] *= tmag;
  tscal[2] *= tmag;
  svec[0] = (datatype)tscal[0];
  svec[1] = (datatype)tscal[1];
  svec[2] = (datatype)tscal[2];

  datatype mat[9];
  mat[0] = (datatype)0;
  mat[4] = (datatype)0;
  mat[8] = (datatype)0;
  mat[1] = (datatype)(-1) * vminus[2];
  mat[2] = vminus[1];
  mat[3] = vminus[2];
  mat[5] = (datatype)(-1) * vminus[0];
  mat[6] = (datatype)(-1) * vminus[1];
  mat[7] = vminus[0];

  double acc[3];
  acc[0] = mat[0] * tvec[0] + mat[1] * tvec[1] + mat[2] * tvec[2];
  acc[1] = mat[3] * tvec[0] + mat[4] * tvec[1] + mat[5] * tvec[2];
  acc[2] = mat[6] * tvec[0] + mat[7] * tvec[1] + mat[8] * tvec[2];

  acc[0] = vminus[0] + acc[0] * p.vmag;
  acc[1] = vminus[1] + acc[1] * p.vmag;
  acc[2] = vminus[2] + acc[2] * p.vmag;
  double vprimemag = sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
  acc[0] /= vprimemag;
  acc[1] /= vprimemag;
  acc[2] /= vprimemag;

  vprime[0] = (datatype)acc[0];
  vprime[1] = (datatype)acc[1];
  vprime[2] = (datatype)acc[2];
  mat[1] = (datatype)(-1) * vprime[2];
  mat[2] = vprime[1];
  mat[3] = vprime[2];
  mat[5] = (datatype)(-1) * vprime[0];
  mat[6] = (datatype)(-1) * vprime[1];
  mat[7] = vprime[0];

  acc[0] = mat[0] * svec[0] + mat[1] * svec[1] + mat[2] * svec[2];
  acc[1] = mat[3] * svec[0] + mat[4] * svec[1] + mat[5] * svec[2];
  acc[2] = mat[6] * svec[0] + mat[7] * svec[1] + mat[8] * svec[2];
  acc[0] = vminus[0] + acc[0] * vprimemag;
  acc[1] = vminus[1] + acc[1] * vprimemag;
  acc[2] = vminus[2] + acc[2] * vprimemag;

  p.x += acc[0] * delt;
  p.y += acc[1] * delt;
  p.z += acc[2] * delt;

  p.vmag = sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
  p.vx = (acc[0] / p.vmag);
  p.vy = (acc[1] / p.vmag);
  p.vz = (acc[2] / p.vmag);

  return;
}

// CPU version of an implicit solver
void update_position_implicit(particle &p, magneticF &b)
{
  // There is no electric field in this solution
  double fac = (p.c * b.mag * delt) / (2 * p.m); // this is eps constant
  double bx = (fac * b.x) / b.mag;
  double by = (fac * b.y) / b.mag;
  double bz = (fac * b.z) / b.mag;

  // determinant & inverse of [I - R * eps]
  double detb = (1 + bx * bx) + bz * (bz - bx * by) + by * (bz * bx + by);
  datatype invmat[9];
  invmat[0] = (datatype)((1 + fac * fac * b.x * b.x) / detb);
  invmat[1] = (datatype)((fac * b.z + fac * fac * b.x * b.y) / detb);
  invmat[2] = (datatype)((-1 * fac * b.y + fac * fac * b.x * b.z) / detb);
  invmat[3] = (datatype)((-1 * fac * b.z + fac * fac * b.x * b.y) / detb);
  invmat[4] = (datatype)((1 + fac * fac * b.y * b.y) / detb);
  invmat[5] = (datatype)((fac * b.x + fac * fac * b.y * b.z) / detb);
  invmat[6] = (datatype)((fac * b.y + fac * fac * b.x * b.z) / detb);
  invmat[7] = (datatype)((-1 * fac * b.x + fac * fac * b.y * b.z) / detb);
  invmat[0] = (datatype)((1 + fac * fac * b.z * b.z) / detb);

  // matrix [I + R*eps]
  datatype mat[9];
  mat[0] = (datatype)(1.0);
  mat[1] = (datatype)(bz);
  mat[2] = (datatype)(-1 * by);
  mat[3] = (datatype)(-1 * bz);
  mat[4] = (datatype)(1.0);
  mat[5] = (datatype)(bx);
  mat[6] = (datatype)(by);
  mat[7] = (datatype)(-1 * bx);
  mat[8] = (datatype)(1);

  // Here we update the postion as per v(1) = inv([I - R*eps])*([I +
  // R*eps])*v[0]
  datatype vx, vy, vz;
  vx = mat[0] * p.vx + mat[1] * p.vy + mat[2] * p.vz;
  vy = mat[3] * p.vx + mat[4] * p.vy + mat[5] * p.vz;
  vz = mat[6] * p.vx + mat[7] * p.vy + mat[8] * p.vz;

  p.vx = invmat[0] * vx + invmat[1] * vy + invmat[2] * vz;
  p.vy = invmat[3] * vx + invmat[4] * vy + invmat[5] * vz;
  p.vz = invmat[6] * vx + invmat[7] * vy + invmat[8] * vz;

  double vxx, vyy, vzz;
  vxx = p.vmag * ((double)p.vx);
  vyy = p.vmag * ((double)p.vy);
  vzz = p.vmag * ((double)p.vz);
  p.x += vxx * delt;
  p.y += vyy * delt;
  p.z += vzz * delt;

  p.vmag = sqrt(vxx * vxx + vyy * vyy + vzz * vzz);
  vxx /= p.vmag;
  vyy /= p.vmag;
  vzz /= p.vmag;
  p.vx = (datatype)vxx;
  p.vy = (datatype)vyy;
  p.vz = (datatype)vzz;

  return;
}

void init_system(particle &P1, magneticF &B)
{
  // P1.x = 0.0;
  // P1.y = 0.0;
  // P1.z = 0.0;
  P1.c = 1.0;
  P1.m = 1.0;
  P1.vx = 0;
  P1.vy = 1.0;
  P1.vz = 0;
  P1.vmag = 1.0; // sqrt(P1.vx*P1.vx + P1.vy*P1.vy + P1.vz*P1.vz);
  B.mag = 10.0;
  B.x = 0;
  B.y = 0;
  B.z = 1;
  return;
}
void init_cell(Cell &cell, magneticF &field)
{
  cell.minx = -2;
  cell.miny = -2;
  cell.minz = -2;
  cell.maxx = 2;
  cell.maxy = 2;
  cell.maxz = 2;
  for (int i = 0; i < 8; i++)
  {
    cell.Bx[i] = field.x;
    cell.By[i] = field.y;
    cell.Bz[i] = field.z;
    cell.Bmag[i] = field.mag;
  }
  return;
}