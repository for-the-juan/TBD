#include <stdio.h>
#include <cuda.h>
#include "common.hpp"
#include <sys/time.h>
#include <math.h>
#include <unistd.h>

#define max(x, y) ((x) > (y) ? (x) : (y))
#define min(x, y) ((x) < (y) ? (x) : (y))
#define ceil(a, b) ((a) % (b) == 0 ? (a) / (b) : ((a) / (b) + 1))

#ifndef DIM_L
#define DIM_L 256
#endif

#ifndef DIM_M
#define DIM_M 256
#endif

#ifndef DIM_N
#define DIM_N 256
#endif

#ifdef POWER
#define Iterations 5000
#else
#define Iterations 1000
#endif

#define Range 3
#define Halo 2
#define Dist 2
#define Bx 32
#define By 8
#define Sn 16

void check_error(const char *message)
{
	cudaError_t error = cudaGetLastError();
	if (error != cudaSuccess)
	{
		printf("CUDA error : %s, %s\n", message, cudaGetErrorString(error));
		exit(-1);
	}
}

double get_time()
{
	struct timeval tv;
	double t;
	gettimeofday(&tv, (struct timezone *)0);
	t = tv.tv_sec + (double)tv.tv_usec * 1e-6;
	return t;
}

inline void time_log(const char *filename)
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

__global__ void dr_3d7pt_star(double *d_in, double *d_out)
{
	int i = (int)(threadIdx.x);
	int i0 = (int)(blockIdx.x) * ((int)blockDim.x - Halo * 2) + i;
	int j = (int)(threadIdx.y);
	int j0 = (int)(blockIdx.y) * (4 * (int)blockDim.y - Halo * 2) + j;

	int k = (int)(blockIdx.z) * Sn;
	int k_ed = min(DIM_L - Halo, k + Sn + Halo);

	double (*in)[DIM_M][DIM_N] = (double (*)[DIM_M][DIM_N])d_in;
	double (*out)[DIM_M][DIM_N] = (double (*)[DIM_M][DIM_N])d_out;

	double __shared__ in_shm[Range][4 * By][Bx];
	int k0 = 0;
	int k1 = 1;
	int k2 = 2;

	bool j_ok[4], i_ok;
	j_ok[0] = (j >= Halo && j < By * 4 - Halo && j0 < DIM_M - Halo);
	j_ok[1] = (j + 1 * By >= Halo && j + 1 * By < By * 4 - Halo && j0 + 1 * By < DIM_M - Halo);
	j_ok[2] = (j + 2 * By >= Halo && j + 2 * By < By * 4 - Halo && j0 + 2 * By < DIM_M - Halo);
	j_ok[3] = (j + 3 * By >= Halo && j + 3 * By < By * 4 - Halo && j0 + 3 * By < DIM_M - Halo);
	i_ok = (i >= Halo && i < Bx - Halo && i0 < DIM_N - Halo);

	int k_st = k + Halo;
	if (k_st >= k_ed || j0 >= DIM_M || i0 >= DIM_N)
		return;
	// Initial loads
#pragma unroll 4
	for (int mj = 0, mj_1 = 0; mj_1 < 4; mj_1++, mj += blockDim.y)
	{
		if (j0 + mj < DIM_M)
		{
			in_shm[k0][j + mj][i] = in[k + 0][j0 + mj][i0];
			in_shm[k1][j + mj][i] = in[k + 1][j0 + mj][i0];
		}
	}

#pragma unroll 2
	for (int ki = 0; ki < Dist; ki++, k++)
	{
#pragma unroll 4
		for (int mj = 0, mj_1 = 0; mj_1 < 4; mj_1++, mj += blockDim.y)
		{
			if (j0 + mj < DIM_M)
			{
				in_shm[k2][j + mj][i] = in[k + 2][j0 + mj][i0];
			}
		}
		__syncthreads();
#pragma unroll 4
		for (int mj = 0, mj_1 = 0; mj_1 < 4; mj_1++, mj += blockDim.y)
		{
			// forward k
			if (k < k_ed - Dist && j_ok[mj_1] && i_ok)
			{
				out[k + Dist][j0 + mj][i0] = (0.04) * in_shm[k0][j + mj][i] +
											 (0.08) * in_shm[k1][j + mj - 1][i] +
											 (0.08) * in_shm[k1][j + mj][i - 1] +
											 (0.12) * in_shm[k1][j + mj][i] +
											 (0.08) * in_shm[k1][j + mj][i + 1] +
											 (0.08) * in_shm[k1][j + mj + 1][i] +
											 (0.33) * in_shm[k2][j + mj][i];
			}
		}
		__syncthreads();
		int temp = k0;
		k0 = k1;
		k1 = k2;
		k2 = temp;
	}

#pragma unroll 4
	for (; k < k_ed - Dist; k++)
	{
#pragma unroll 4
		for (int mj = 0, mj_1 = 0; mj_1 < 4; mj_1++, mj += blockDim.y)
		{
			if (j0 + mj < DIM_M)
			{
				in_shm[k2][j + mj][i] = in[k + 2][j0 + mj][i0];
			}
		}
		__syncthreads();
#pragma unroll 4
		for (int mj = 0, mj_1 = 0; mj_1 < 4; mj_1++, mj += blockDim.y)
		{
			if (j_ok[mj_1] && i_ok)
			{
				// forward k
				out[k + Dist][j0 + mj][i0] = (0.04) * in_shm[k0][j + mj][i] +
											 (0.08) * in_shm[k1][j + mj - 1][i] +
											 (0.08) * in_shm[k1][j + mj][i - 1] +
											 (0.12) * in_shm[k1][j + mj][i] +
											 (0.08) * in_shm[k1][j + mj][i + 1] +
											 (0.08) * in_shm[k1][j + mj + 1][i] +
											 (0.33) * in_shm[k2][j + mj][i];

				// backward
				atomicAdd(&out[k][j0 + mj][i0],
						  (0.04) * in_shm[k0][j + mj][i - 2] + (0.12) * in_shm[k0][j + mj][i - 1] +
							  (0.12) * in_shm[k0][j + mj][i + 1] + (0.04) * in_shm[k0][j + mj][i + 2] +
							  (0.08) * in_shm[k0][j + mj + 1][i - 1] + (0.12) * in_shm[k0][j + mj + 1][i] +
							  (0.08) * in_shm[k0][j + mj + 1][i + 1] + (0.04) * in_shm[k0][j + mj + 2][i] +
							  (0.08) * in_shm[k1][j + mj][i - 1] + (0.12) * in_shm[k1][j + mj][i] +
							  (0.08) * in_shm[k1][j + mj][i + 1] + (0.08) * in_shm[k1][j + mj + 1][i] +
							  (0.04) * in_shm[k2][j + mj][i]);
			}

			// forward j
			if (j + mj < By * 4 - Halo - Dist && j0 + mj < DIM_M - Halo - Dist && i_ok)
			{
				atomicAdd(&out[k][j0 + mj + Dist][i0],
						  (0.04) * in_shm[k0][j + mj][i] + (0.08) * in_shm[k0][j + mj + 1][i - 1] +
							  (0.12) * in_shm[k0][j + mj + 1][i] + (0.08) * in_shm[k0][j + mj + 1][i + 1] +
							  (0.08) * in_shm[k1][j + mj + 1][i]);
			}
		}
		__syncthreads();
		int temp = k0;
		k0 = k1;
		k1 = k2;
		k2 = temp;
	}

#pragma unroll 2
	for (; k < k_ed; k++)
	{
#pragma unroll 4
		for (int mj = 0, mj_1 = 0; mj_1 < 4; mj_1++, mj += blockDim.y)
		{
			if (j0 + mj < DIM_M)
			{
				in_shm[k2][j + mj][i] = in[k + 2][j0 + mj][i0];
			}
		}
		__syncthreads();
#pragma unroll 4
		for (int mj = 0, mj_1 = 0; mj_1 < 4; mj_1++, mj += blockDim.y)
		{
			if (j_ok[mj_1] && i_ok)
			{
				// backward
				atomicAdd(&out[k][j0 + mj][i0],
						  (0.04) * in_shm[k0][j + mj][i - 2] + (0.12) * in_shm[k0][j + mj][i - 1] +
							  (0.12) * in_shm[k0][j + mj][i + 1] + (0.04) * in_shm[k0][j + mj][i + 2] +
							  (0.08) * in_shm[k0][j + mj + 1][i - 1] + (0.12) * in_shm[k0][j + mj + 1][i] +
							  (0.08) * in_shm[k0][j + mj + 1][i + 1] + (0.04) * in_shm[k0][j + mj + 2][i] +
							  (0.08) * in_shm[k1][j + mj][i - 1] + (0.12) * in_shm[k1][j + mj][i] +
							  (0.08) * in_shm[k1][j + mj][i + 1] + (0.08) * in_shm[k1][j + mj + 1][i] +
							  (0.04) * in_shm[k2][j + mj][i]);
			}

			// forward j
			if (j + mj < By * 4 - Halo - Dist && j0 + mj < DIM_M - Halo - Dist && i_ok)
			{
				atomicAdd(&out[k][j0 + mj + Dist][i0],
						  (0.04) * in_shm[k0][j + mj][i] + (0.08) * in_shm[k0][j + mj + 1][i - 1] +
							  (0.12) * in_shm[k0][j + mj + 1][i] + (0.08) * in_shm[k0][j + mj + 1][i + 1] +
							  (0.08) * in_shm[k1][j + mj + 1][i]);
			}
		}
		__syncthreads();
		int temp = k0;
		k0 = k1;
		k1 = k2;
		k2 = temp;
	}
}

// CPU 串行版本的 gold 3d7pt_star
void gold_3d7pt_star_cpu(double *in_ptr, double *out_ptr)
{
	double (*in)[DIM_M][DIM_N] = (double (*)[DIM_M][DIM_N])in_ptr;
	double (*out)[DIM_M][DIM_N] = (double (*)[DIM_M][DIM_N])out_ptr;
	for (int k = Halo; k < DIM_L - Halo; k++)
	{
		for (int j = Halo; j < DIM_M - Halo; j++)
		{
			for (int i = Halo; i < DIM_N - Halo; i++)
			{
				out[k][j][i] = (0.04) * in[k - 2][j][i] +
							   (0.08) * in[k - 1][j - 1][i] +
							   (0.08) * in[k - 1][j][i - 1] +
							   (0.12) * in[k - 1][j][i] +
							   (0.08) * in[k - 1][j][i + 1] +
							   (0.08) * in[k - 1][j + 1][i] +
							   (0.04) * in[k + 0][j - 2][i] +
							   (0.08) * in[k + 0][j - 1][i - 1] +
							   (0.12) * in[k + 0][j - 1][i] +
							   (0.08) * in[k + 0][j - 1][i + 1] +
							   (0.04) * in[k + 0][j][i - 2] +
							   (0.12) * in[k + 0][j][i - 1] +
							   (0.33) * in[k + 0][j][i] +
							   (0.12) * in[k + 0][j][i + 1] +
							   (0.04) * in[k + 0][j][i + 2] +
							   (0.08) * in[k + 0][j + 1][i - 1] +
							   (0.12) * in[k + 0][j + 1][i] +
							   (0.08) * in[k + 0][j + 1][i + 1] +
							   (0.04) * in[k + 0][j + 2][i] +
							   (0.08) * in[k + 1][j - 1][i] +
							   (0.08) * in[k + 1][j][i - 1] +
							   (0.12) * in[k + 1][j][i] +
							   (0.08) * in[k + 1][j][i + 1] +
							   (0.08) * in[k + 1][j + 1][i] +
							   (0.04) * in[k + 2][j][i];
			}
		}
	}
}

int main(int argc, char **argv)
{
	puts("Initiating ...");
	double (*h_in)[DIM_M][DIM_N] = (double (*)[DIM_M][DIM_N])getRandom3DArray(DIM_L, DIM_M, DIM_N);
	double (*h_out)[DIM_M][DIM_N] = (double (*)[DIM_M][DIM_N])getZero3DArray(DIM_L, DIM_M, DIM_N);

	unsigned int nbytes = sizeof(double) * DIM_L * DIM_M * DIM_N;
	double *in;
	cudaMalloc(&in, nbytes);
	check_error("Failed to allocate device memory for in.\n");
	cudaMemcpy(in, h_in, nbytes, cudaMemcpyHostToDevice);
	double *out;
	cudaMalloc(&out, nbytes);
	check_error("Failed to allocate device memory for out.\n");
	cudaMemcpy(out, h_out, nbytes, cudaMemcpyHostToDevice);
	dim3 block_config(Bx, By, 1);
	dim3 grid_config(ceil(DIM_N, Bx - Halo * 2), ceil(DIM_M, 4 * By - Halo * 2), ceil(DIM_L, Sn));
#ifdef PRECISION
	dr_3d7pt_star<<<grid_config, block_config>>>(in, out);
	dr_3d7pt_star<<<grid_config, block_config>>>(out, in);

	// 使用 CPU 串行版本的 gold 计算s
	puts("CPU gold computing ...");
	// 开辟临时数组存放 gold 计算结果
	double (*h_gold)[DIM_M][DIM_N] = (double (*)[DIM_M][DIM_N])getZero3DArray(DIM_L, DIM_M, DIM_N);
	for (int t = 0; t < 1; t += 4)
	{
		gold_3d7pt_star_cpu((double *)h_in, (double *)h_gold);
		gold_3d7pt_star_cpu((double *)h_gold, (double *)h_in);
	}

	puts("Checking error ...");
	// 将 GPU 计算结果从 device 拷贝回 host (h_out)
	cudaMemcpy(h_out, in, nbytes, cudaMemcpyDeviceToHost);
	// 调用时，注意第1、2个参数分别为 DIM_M 和 DIM_N
	double error = checkError3D(DIM_M, DIM_N, (double *)h_out, (double *)h_in,
								Halo, DIM_L - Halo, Halo, DIM_M - Halo, Halo, DIM_N - Halo);
	printf("[Test] RMS Error: %e\n", error);
	int array_length = DIM_L * DIM_M * DIM_N;
	double *gpu_flat = (double *)malloc(sizeof(double) * array_length);
	double *cpu_flat = (double *)malloc(sizeof(double) * array_length);
	for (int i = 0; i < DIM_L; i++)
	{
		for (int j = 0; j < DIM_M; j++)
		{
			memcpy(gpu_flat + i * DIM_M * DIM_N + j * DIM_N, h_out[i][j], sizeof(double) * DIM_N);
			memcpy(cpu_flat + i * DIM_M * DIM_N + j * DIM_N, h_in[i][j], sizeof(double) * DIM_N);
		}
	}
// #ifdef PRECISION
	double max_error1, avg_relative_error1;
	calculate_errors(gpu_flat, cpu_flat, array_length, &max_error1, &avg_relative_error1);
	FILE *fout;
	fout = fopen("./data/error_stencil.csv", "a");
	fprintf(fout, "%d,%d,%d,%.17g,%.17g,", DIM_L, DIM_M, DIM_N, max_error1, avg_relative_error1);
	fclose(fout);

	free(h_gold);
#endif

	int warmp_time = Iterations;
#ifdef POWER
	warmp_time = 1;
#endif

	for (int t = 0; t < warmp_time; t++)
	{
		dr_3d7pt_star<<<grid_config, block_config>>>(in, out);
		dr_3d7pt_star<<<grid_config, block_config>>>(out, in);
	}
	cudaDeviceSynchronize();
	puts("GPU computing ...");
	struct timeval t1, t2;
	gettimeofday(&t1, NULL);
#ifdef POWER
	time_log("../../power/Stencil/time");
#endif
	for (int t = 0; t < Iterations; t++)
	{
		dr_3d7pt_star<<<grid_config, block_config>>>(in, out);
		dr_3d7pt_star<<<grid_config, block_config>>>(out, in);
	}
	cudaDeviceSynchronize();
	gettimeofday(&t2, NULL);
#ifdef POWER
	sleep(5);
	time_log("../../power/Stencil/time");
#endif

	check_error("Kernel error");
	puts("GPU finished computing.");
	double total_time = (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
	printf("GPU computation time: %f ms\n", total_time / Iterations);
	FILE *fp = fopen("./data/perf_stencil.csv", "a");
	fprintf(fp, "star_3d1r,baseline,%d,%d,%f,%f\n", DIM_L, DIM_M,
			total_time / Iterations * 1000, ((double)DIM_L * DIM_M * DIM_N * Iterations) / total_time / 1e6);
	fclose(fp);

	cudaFree(in);
	cudaFree(out);
	free(h_in);
	free(h_out);

	return 0;
}
