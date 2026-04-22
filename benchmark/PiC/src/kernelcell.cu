#include "kernelcell.h"
#define SKEW 0
#define SKEW2 0
#define NWARPS 2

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

// Matrix vector product warp level using Tensor Core CUDA wmma API
__device__ __forceinline__ void matrixvec_tensor(nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 8, 8, 4, double, nvcuda::wmma::col_major> *a_frag,
                                                 double *b, double *c)
{
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 8, 8, 4, double, nvcuda::wmma::row_major> b_frag;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 8, 8, 4, double> acc_frag;

#pragma unroll
  for (int i = 0; i < 4; i++)
  {
    nvcuda::wmma::fill_fragment(acc_frag, 0.0f);
    nvcuda::wmma::load_matrix_sync(b_frag, b + i * 8, 32);
    nvcuda::wmma::mma_sync(acc_frag, a_frag[0], b_frag, acc_frag);

    nvcuda::wmma::load_matrix_sync(b_frag, b + 128 + i * 8, 32);
    nvcuda::wmma::mma_sync(acc_frag, a_frag[1], b_frag, acc_frag);

    nvcuda::wmma::load_matrix_sync(b_frag, b + 256 + i * 8, 32);
    nvcuda::wmma::mma_sync(acc_frag, a_frag[2], b_frag, acc_frag);

    nvcuda::wmma::load_matrix_sync(b_frag, b + 384 + i * 8, 32);
    nvcuda::wmma::mma_sync(acc_frag, a_frag[3], b_frag, acc_frag);

    nvcuda::wmma::store_matrix_sync(c + i * 8, acc_frag, 32, nvcuda::wmma::mem_row_major);
  }
}

__device__ __forceinline__ void fp64_cuda_gemm(double *acc, double &frag_a, double &frag_b, int x, int y)
{
  acc[0] += __shfl_sync(0xffffffff, frag_a, x * 4) * __shfl_sync(0xffffffff, frag_b, y * 4);
  acc[0] += __shfl_sync(0xffffffff, frag_a, x * 4 + 1) * __shfl_sync(0xffffffff, frag_b, y * 4 + 1);
  acc[0] += __shfl_sync(0xffffffff, frag_a, x * 4 + 2) * __shfl_sync(0xffffffff, frag_b, y * 4 + 2);
  acc[0] += __shfl_sync(0xffffffff, frag_a, x * 4 + 3) * __shfl_sync(0xffffffff, frag_b, y * 4 + 3);
  acc[1] += __shfl_sync(0xffffffff, frag_a, x * 4) * __shfl_sync(0xffffffff, frag_b, y * 4 + 4);
  acc[1] += __shfl_sync(0xffffffff, frag_a, x * 4 + 1) * __shfl_sync(0xffffffff, frag_b, y * 4 + 5);
  acc[1] += __shfl_sync(0xffffffff, frag_a, x * 4 + 2) * __shfl_sync(0xffffffff, frag_b, y * 4 + 6);
  acc[1] += __shfl_sync(0xffffffff, frag_a, x * 4 + 3) * __shfl_sync(0xffffffff, frag_b, y * 4 + 7);
}

__device__ __forceinline__ void matrixvec_cc(double *a_frag, double *b, double *c)
{
  int laneid = threadIdx.x % 32;
  int x = laneid / 4;
  int y = laneid % 4;
  double frag_b;
  double frag_c[2];
#pragma unroll
  for (int i = 0; i < 4; i++)
  {
    frag_c[0] = 0.0, frag_c[1] = 0.0;
    frag_b = b[i * 8 + y * 32 + x];
    fp64_cuda_gemm(frag_c, a_frag[0], frag_b, x, 2 * y);

    frag_b = b[i * 8 + 128 + y * 32 + x];
    fp64_cuda_gemm(frag_c, a_frag[1], frag_b, x, 2 * y);

    frag_b = b[i * 8 + 256 + y * 32 + x];
    fp64_cuda_gemm(frag_c, a_frag[2], frag_b, x, 2 * y);

    frag_b = b[i * 8 + 384 + y * 32 + x];
    fp64_cuda_gemm(frag_c, a_frag[3], frag_b, x, 2 * y);

    c[x * 32 + i * 8 + 2 * y] = frag_c[0];
    c[x * 32 + i * 8 + 2 * y + 1] = frag_c[1];
  }
}

__device__ __forceinline__ void matmultid(double *a, double *b, double *c)
{
  int id = (int)(threadIdx.x % 32);
#pragma unroll
  for (int i = 0; i < 8; i++)
  {
    double sum = 0.0;
#pragma unroll
    for (int k = 0; k < 16; k++)
    {
      sum += a[i + k * 8] * b[k * 32 + id];
    }
    c[i * 32 + id] = sum;
  }
}

__device__ __forceinline__ void
calculate_scale(double px, double py, double pz, double minx, double miny,
                double minz, double maxx, double maxy, double maxz, double &alpha,
                double &beta, double &gamma)
{
  // alpha*higher + (1-alpha)*lower
  alpha = (maxx - px) / (maxx - minx);
  beta = (maxy - py) / (maxy - miny);
  gamma = (maxz - pz) / (maxz - minz);
  return;
}

// Fills matrix in shared memory and down converts to double
__device__ __forceinline__ void fillpmat(double *Pmat, double vx, double vy,
                                         double vz, int tid, double alpha,
                                         double beta)
{
  int colid = (int)(tid % 32);
  double scale = (1 - alpha) * (1 - beta);
  Pmat[colid] = (scale * vx);
  Pmat[colid + 32] = (scale * vy);
  Pmat[colid + 64] = (scale * vz);

  colid += 96;
  scale = alpha * (1 - beta);
  Pmat[colid] = (scale * vx);
  Pmat[colid + 32] = (scale * vy);
  Pmat[colid + 64] = (scale * vz);

  colid += 96;
  scale = (alpha)*beta;
  Pmat[colid] = (scale * vx);
  Pmat[colid + 32] = (scale * vy);
  Pmat[colid + 64] = (scale * vz);

  colid += 96;
  scale = (1 - alpha) * beta;
  Pmat[colid] = (scale * vx);
  Pmat[colid + 32] = (scale * vy);
  Pmat[colid + 64] = (scale * vz);

  colid += 96;
  Pmat[colid] = (0.0);
  Pmat[colid + 32] = (0.0);
  Pmat[colid + 64] = (0.0);
  Pmat[colid + 96] = (0.0);
  return;
}

// Moves data to registers from Shared memory
__device__ __forceinline__ void dumpaccmat(double *accmat, double &vx, double &vy,
                                           double &vz, int tid, double gamma)
{
  int colid = (int)(tid % 32);
  vx = (1 - gamma) * accmat[colid] + gamma * accmat[colid + 96];
  vy = (1 - gamma) * accmat[colid + 16] + gamma * accmat[colid + 96 + 16];
  vz = (1 - gamma) * accmat[colid + 32] + gamma * accmat[colid + 96 + 32];
  return;
}

// Main driver function to call GPU kernels
void update_position_gpu(Cell *cell, particlearray &p, unsigned int Nparticles,
                         double delt, int Nts, double *outx, double *outy, double *outz)
{
  double *Tmat, *Smat;
  unsigned int nsz = 8 * 16;
  double *h_Tmat, *h_Smat;
  Cell h_cell;

  h_Tmat = (double *)malloc(nsz * sizeof(double));
  h_Smat = (double *)malloc(nsz * sizeof(double));
  memset((void *)h_Tmat, 0, nsz * sizeof(double));
  memset((void *)h_Smat, 0, nsz * sizeof(double));

  cudaErrCheck(cudaMemcpy(&h_cell, cell, sizeof(Cell), cudaMemcpyDeviceToHost));
  calculate_TmatSmat(h_Tmat, h_Smat, h_cell, delt);

  cudaErrCheck(cudaMalloc((void **)(&Tmat), nsz * sizeof(double)));
  cudaErrCheck(cudaMalloc((void **)(&Smat), nsz * sizeof(double)));
  cudaErrCheck(cudaMemcpy(Tmat, h_Tmat, nsz * sizeof(double), cudaMemcpyHostToDevice));
  cudaErrCheck(cudaMemcpy(Smat, h_Smat, nsz * sizeof(double), cudaMemcpyHostToDevice));

  unsigned int nblocks = ceil((Nparticles / PARPERWARP) / NWARPS);
  if (nblocks == 0)
    nblocks = 1;

  struct timeval t1, t2;

  int warmup_time = 100;
  int execute_time = 1000;
#ifdef POWER
  execute_time = 60;
  warmup_time = 0;
#endif
#ifdef PRECISION
  execute_time = 1;
  warmup_time = 0;
#endif
  int h_cnt = 0;
  int *d_cnt;
  cudaMalloc(&d_cnt, sizeof(int));
  cudaMemset(d_cnt, 0, sizeof(int));
  // 热身阶段
  for (int i = 0; i < warmup_time; ++i)
  {
    update_position_gpu_kernel_cell<<<nblocks, NWARPS * 32>>>(cell, p, Tmat, Smat, Nparticles, Nts, delt, outx, outy, outz, d_cnt);
    cudaDeviceSynchronize();
  }

  // 测量执行时间
  gettimeofday(&t1, NULL);
#ifdef POWER
  time_log("../../power/PiC/time");
#endif
  for (int i = 0; i < execute_time; ++i)
  {
    update_position_gpu_kernel_cell<<<nblocks, NWARPS * 32>>>(cell, p, Tmat, Smat, Nparticles, Nts, delt, outx, outy, outz, d_cnt);
    cudaDeviceSynchronize();
  }
  gettimeofday(&t2, NULL);
#ifdef POWER
  sleep(5);
  time_log("../../power/PiC/time");
#endif
  // cudaMemcpy(&h_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
  // printf("h_cnt = %d, Nts * Nparticles / 16 = %d\n", h_cnt, Nts * Nparticles);
  // 计算平均时间
  double avgElapsedTime = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / execute_time;
  // double per_gflops = Nts * 2 * 8 * 8 * 4 / (avgElapsedTime * 1e9) * Nparticles;
  double per_gflops = (double)54 * Nts * Nparticles / (avgElapsedTime * 1e6);
  const char *kernelname;
#ifdef TENSORCORE
  kernelname = "tc";
#elif defined(CUDACORE)
  kernelname = "cc";
#elif defined(BASELINE)
  kernelname = "baseline";
#endif

  printf("%s, np: %d, %.4lf ms, %.4lf Gflops\n", kernelname, Nparticles, avgElapsedTime, per_gflops);
  cudaErrCheck(cudaGetLastError());
  FILE *fout;
  fout = fopen("data/perf_pic.csv", "a");
  fprintf(fout, "%d,%s,%lf,%lf\n", Nparticles, kernelname, avgElapsedTime, per_gflops);
  fclose(fout);
  // cudaErrCheck(cudaFree(Tmat));
  // cudaErrCheck(cudaFree(Smat));

  return;
}

// Main GPU kernel that updates particle postion using mixed precision

__global__ void update_position_gpu_kernel_cell(
    const Cell *cell, particlearray P, double *Tmat,
    double *Smat, const unsigned int Nparticles, const int Nts,
    const double delt, double *outx, double *outy, double *outz, int *d_cnt)
{
  __shared__ double shTmat[8 * 16], shSmat[8 * 16], Pmatr[16 * 32 * NWARPS];
  __shared__ double accmatr[8 * 32 * NWARPS];
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int warpoff = (int)(threadIdx.x / 32);
  int warpoffp = warpoff * 16 * 32;
  int warpoffa = warpoff * 8 * 32;
  int laneid = threadIdx.x % 32;
  int x = laneid / 4;
  int y = laneid % 4;
  double tx, ty, tz, vprimemag;
  double alpha, beta, gamma;
  double minx, miny, minz, maxx, maxy, maxz;

  // Load Tmat and Smat
  for (int i = threadIdx.x; i < 8 * 16; i += blockDim.x)
  {
    shTmat[i] = Tmat[i];
    shSmat[i] = Smat[i];
  }

  if (tid < Nparticles)
  {
#ifdef TENSORCORE
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 8, 8, 4, double, nvcuda::wmma::col_major> shTmat_frag[4];
    nvcuda::wmma::load_matrix_sync(shTmat_frag[0], shTmat, 8);
    nvcuda::wmma::load_matrix_sync(shTmat_frag[1], shTmat + 32, 8);
    nvcuda::wmma::load_matrix_sync(shTmat_frag[2], shTmat + 64, 8);
    nvcuda::wmma::load_matrix_sync(shTmat_frag[3], shTmat + 96, 8);

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 8, 8, 4, double, nvcuda::wmma::col_major> shSmat_frag[4];
    nvcuda::wmma::load_matrix_sync(shSmat_frag[0], shSmat, 8);
    nvcuda::wmma::load_matrix_sync(shSmat_frag[1], shSmat + 32, 8);
    nvcuda::wmma::load_matrix_sync(shSmat_frag[2], shSmat + 64, 8);
    nvcuda::wmma::load_matrix_sync(shSmat_frag[3], shSmat + 96, 8);
#endif

#ifdef CUDACORE
    double shTmat_frag[4];
    shTmat_frag[0] = shTmat[y * 8 + x];
    shTmat_frag[1] = shTmat[y * 8 + x + 32];
    shTmat_frag[2] = shTmat[y * 8 + x + 64];
    shTmat_frag[3] = shTmat[y * 8 + x + 96];

    double shSmat_frag[4];
    shSmat_frag[0] = shSmat[y * 8 + x];
    shSmat_frag[1] = shSmat[y * 8 + x + 32];
    shSmat_frag[2] = shSmat[y * 8 + x + 64];
    shSmat_frag[3] = shSmat[y * 8 + x + 96];
#endif
    minx = cell->minx;
    miny = cell->miny;
    minz = cell->minz;
    maxx = cell->maxx;
    maxy = cell->maxy;
    maxz = cell->maxz;
    for (int i = 0; i < Nts; i++)
    {
      // Scale double values; in-order to work in double precision
      calculate_scale(P.x[tid], P.y[tid], P.z[tid], minx, miny, minz, maxx,
                      maxy, maxz, alpha, beta, gamma);
      fillpmat(&Pmatr[warpoffp], P.vx[tid], P.vy[tid], P.vz[tid], tid, alpha,
               beta);

      // Use regular matrix-vector vs Tensor Core for updating velocities.
#ifdef BASELINE
      matmultid(shTmat, &Pmatr[warpoffp], &accmatr[warpoffa]);
      cg::this_thread_block().sync();
#endif
#ifdef TENSORCORE
      matrixvec_tensor(shTmat_frag, &Pmatr[warpoffp], &accmatr[warpoffa]);
      cg::this_thread_block().sync();
#endif
#ifdef CUDACORE
      matrixvec_cc(shTmat_frag, &Pmatr[warpoffp], &accmatr[warpoffa]);
      cg::this_thread_block().sync();
#endif
      // if (threadIdx.x % warpSize == 0)
      //   atomicAdd(&d_cnt[0], 16);
      // Back convert and resacle
      dumpaccmat(&accmatr[warpoffa], tx, ty, tz, tid, gamma);
      tx *= -1;
      ty *= -1;
      tz *= -1;
      tx = P.vx[tid] + tx * P.vmag[tid];
      ty = P.vy[tid] + ty * P.vmag[tid];
      tz = P.vz[tid] + tz * P.vmag[tid];

      vprimemag = sqrt(tx * tx + ty * ty + tz * tz);
      tx /= vprimemag;
      ty /= vprimemag;
      tz /= vprimemag;

      fillpmat(&Pmatr[warpoffp], tx, ty, tz, tid, alpha, beta);

      // Use regular matrix-vector vs Tensor Core for updating positions.
#ifdef BASELINE
      matmultid(shSmat, &Pmatr[warpoffp], &accmatr[warpoffa]);
      cg::this_thread_block().sync();
#endif
#ifdef TENSORCORE
      matrixvec_tensor(shSmat_frag, &Pmatr[warpoffp], &accmatr[warpoffa]);
      cg::this_thread_block().sync();
#endif
#ifdef CUDACORE
      matrixvec_cc(shSmat_frag, &Pmatr[warpoffp], &accmatr[warpoffa]);
      cg::this_thread_block().sync();
#endif
      // if (threadIdx.x % warpSize == 0)
      //   atomicAdd(&d_cnt[0], 16);
      dumpaccmat(&accmatr[warpoffa], tx, ty, tz, tid, gamma);
      tx *= -1;
      ty *= -1;
      tz *= -1;
      tx = P.vx[tid] + tx * vprimemag;
      ty = P.vy[tid] + ty * vprimemag;
      tz = P.vz[tid] + tz * vprimemag;

      vprimemag = sqrt(tx * tx + ty * ty + tz * tz);
      // Update particle velcities magnitude and direction
      P.vmag[tid] = vprimemag;
      P.vx[tid] = (tx / vprimemag);
      P.vy[tid] = (ty / vprimemag);
      P.vz[tid] = (tz / vprimemag);

      // Update particle positions in double
      P.x[tid] += tx * delt;
      P.y[tid] += ty * delt;
      P.z[tid] += tz * delt;
    }
  }
  return;
}

// Calculation and scaling for T matrix and S matrix; and convert to double
void calculate_TmatSmat(double *Tmat, double *Smat, Cell &cell, double delt)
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
