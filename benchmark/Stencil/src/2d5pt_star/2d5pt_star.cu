#include <stdio.h>
#include <cuda.h>
#include "common.hpp"
#include <sys/time.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>
#include <unistd.h>

#define max(x, y) ((x) > (y) ? (x) : (y))
#define min(x, y) ((x) < (y) ? (x) : (y))
#define ceil(a, b) ((a) % (b) == 0 ? (a) / (b) : ((a) / (b) + 1))

#ifndef DIM_M
#define DIM_M 1024
#endif

#ifndef DIM_N
#define DIM_N 1024
#endif

#ifdef POWER
#define Iterations 5000
#else
#define Iterations 1000
#endif

#define Range 3
#define Halo 2
#define Dist 2
#define Bx 256
#define Sn 64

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

__global__ void dr_2d5pt_star(double *d_in, double *d_out)
{
	int i = (int)(threadIdx.x);
	int i0 = (int)(blockIdx.x) * ((int)blockDim.x - Halo * 2) + i;

	int j = (int)(blockIdx.y) * Sn;
	int j_ed = min(DIM_M - Halo, j + Sn + Halo);

	double (*in)[DIM_N] = (double (*)[DIM_N])d_in;
	double (*out)[DIM_N] = (double (*)[DIM_N])d_out;

	__shared__ double in_shm[Range][Bx];
	double pre;
	int j0 = 0;
	int j1 = 1;
	int j2 = 2;

	bool i_ok = (i >= Halo && i < Bx - Halo && i0 < DIM_N - Halo);

	int j_st = j + Halo;
	if (j_st >= j_ed || i0 >= DIM_N)
		return;

	// Initial loads
	in_shm[j0][i] = in[j + 0][i0];
	in_shm[j1][i] = in[j + 1][i0];
	pre = in[j + 2][i0];

#pragma unroll 2
	for (int ji = 0; ji < Dist; ji++, j++)
	{
		in_shm[j2][i] = pre;
		__syncthreads();
		pre = in[j + 3][i0];
		// forward j
		if (j < j_ed - Dist && i_ok)
		{
			out[j + Dist][i0] = (0.04) * in_shm[j0][i] + (0.08) * in_shm[j1][i - 1] +
								(0.12) * in_shm[j1][i] + (0.08) * in_shm[j1][i + 1] +
								(0.25) * in_shm[j2][i];
		}
		__syncthreads();
		int temp = j0;
		j0 = j1;
		j1 = j2;
		j2 = temp;
	}

#pragma unroll 4
	for (; j < j_ed - Dist; j++)
	{
		in_shm[j2][i] = pre;
		__syncthreads();
		pre = in[j + 3][i0];
		if (i_ok)
		{
			out[j + Dist][i0] = (0.04) * in_shm[j0][i] + (0.08) * in_shm[j1][i - 1] +
								(0.12) * in_shm[j1][i] + (0.08) * in_shm[j1][i + 1] +
								(0.25) * in_shm[j2][i];

			atomicAdd(&out[j][i0],
					  (0.04) * in_shm[j0][i - 2] + (0.12) * in_shm[j0][i - 1] +
						  (0.12) * in_shm[j0][i + 1] + (0.04) * in_shm[j0][i + 2] +
						  (0.08) * in_shm[j1][i - 1] + (0.12) * in_shm[j1][i] +
						  (0.08) * in_shm[j1][i + 1] + (0.04) * in_shm[j2][i]);
		}
		__syncthreads();
		int temp = j0;
		j0 = j1;
		j1 = j2;
		j2 = temp;
	}

#pragma unroll 2
	for (; j < j_ed; j++)
	{
		in_shm[j2][i] = pre;
		__syncthreads();
		if (j + 1 < j_ed)
		{
			pre = in[j + 3][i0];
		}
		if (i_ok)
		{
			atomicAdd(&out[j][i0],
					  (0.04) * in_shm[j0][i - 2] + (0.12) * in_shm[j0][i - 1] +
						  (0.12) * in_shm[j0][i + 1] + (0.04) * in_shm[j0][i + 2] +
						  (0.08) * in_shm[j1][i - 1] + (0.12) * in_shm[j1][i] +
						  (0.08) * in_shm[j1][i + 1] + (0.04) * in_shm[j2][i]);
		}
		__syncthreads();
		int temp = j0;
		j0 = j1;
		j1 = j2;
		j2 = temp;
	}
}

// CPU 串行版本的 gold 2d5pt_star
void gold_2d5pt_star_cpu(double *in_ptr, double *out_ptr)
{
	double (*in)[DIM_N] = (double (*)[DIM_N])in_ptr;
	double (*out)[DIM_N] = (double (*)[DIM_N])out_ptr;
	for (int j = Halo; j < DIM_M - Halo; j++)
	{
		for (int i = Halo; i < DIM_N - Halo; i++)
		{
			out[j][i] = (0.04) * in[j - 2][i] +
						(0.08) * in[j - 1][i - 1] +
						(0.12) * in[j - 1][i] +
						(0.08) * in[j - 1][i + 1] +
						(0.04) * in[j + 0][i - 2] +
						(0.12) * in[j + 0][i - 1] +
						(0.25) * in[j + 0][i] +
						(0.12) * in[j + 0][i + 1] +
						(0.04) * in[j + 0][i + 2] +
						(0.08) * in[j + 1][i - 1] +
						(0.12) * in[j + 1][i] +
						(0.08) * in[j + 1][i + 1] +
						(0.04) * in[j + 2][i];
		}
	}
}

int main(int argc, char **argv)
{
	puts("Initiating ...");
	double (*h_in)[DIM_N] = (double (*)[DIM_N])getRandom2DArray(DIM_M, DIM_N);
	double (*h_out)[DIM_N] = (double (*)[DIM_N])getZero2DArray(DIM_M, DIM_N);

	unsigned int nbytes = sizeof(double) * DIM_M * DIM_N;
	double *in;
	cudaMalloc(&in, nbytes);
	check_error("Failed to allocate device memory for in.\n");
	cudaMemcpy(in, h_in, nbytes, cudaMemcpyHostToDevice);
	double *out;
	cudaMalloc(&out, nbytes);
	check_error("Failed to allocate device memory for out.\n");
	cudaMemcpy(out, h_out, nbytes, cudaMemcpyHostToDevice);

	dim3 block_config(Bx, 1);
	dim3 grid_config(ceil(DIM_N, Bx - Halo * 2), ceil(DIM_M, Sn));
#ifdef PRECISION

	dr_2d5pt_star<<<grid_config, block_config>>>(in, out);
	dr_2d5pt_star<<<grid_config, block_config>>>(out, in);

	double (*h_gold_temp)[DIM_N] = (double (*)[DIM_N])getZero2DArray(DIM_M, DIM_N);
	for (int t = 0; t < 1; t++)
	{
		gold_2d5pt_star_cpu((double *)h_in, (double *)h_gold_temp);
		gold_2d5pt_star_cpu((double *)h_gold_temp, (double *)h_in);
	}

	puts("Checking error ...");
	// 将 GPU 计算结果复制回 host (h_out)
	cudaMemcpy(h_out, in, nbytes, cudaMemcpyDeviceToHost);
	double error = checkError2D(DIM_N, (double *)h_out, (double *)h_in,
								Halo, DIM_M - Halo, Halo, DIM_N - Halo);
	printf("[Test] RMS Error: %e\n", error);

	int array_length = DIM_M * DIM_N;
	double *gpu_flat = (double *)malloc(sizeof(double) * array_length);
	double *cpu_flat = (double *)malloc(sizeof(double) * array_length);
	for (int j = 0; j < DIM_M; j++)
	{
		memcpy(gpu_flat + j * DIM_N, h_out[j], sizeof(double) * DIM_N);
		memcpy(cpu_flat + j * DIM_N, h_in[j], sizeof(double) * DIM_N);
	}
// #ifdef PRECISION
	double max_error1, avg_relative_error1;
	calculate_errors(gpu_flat, cpu_flat, array_length, &max_error1, &avg_relative_error1);
	FILE *fout;
	fout = fopen("./data/error_stencil.csv", "a");
	fprintf(fout, "%d,%d,%.17g,%.17g,", DIM_M, DIM_N, max_error1, avg_relative_error1);
	fclose(fout);

	free(h_gold_temp);
#endif

	int warmp_time = Iterations;
#ifdef POWER
	time_log("../../power/Stencil/time");
	warmp_time = 1;
#endif

	for (int t = 0; t < warmp_time; t++)
	{
		dr_2d5pt_star<<<grid_config, block_config>>>(in, out);
		dr_2d5pt_star<<<grid_config, block_config>>>(out, in);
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
		dr_2d5pt_star<<<grid_config, block_config>>>(in, out);
		dr_2d5pt_star<<<grid_config, block_config>>>(out, in);
	}
	cudaDeviceSynchronize();
	gettimeofday(&t2, NULL);
#ifdef POWER
	sleep(5);
	time_log("../../power/Stencil/time");
#endif
	double total_time = (t2.tv_sec - t1.tv_sec) * 1000.0 +
						(t2.tv_usec - t1.tv_usec) / 1000.0;
	check_error("Kernel error");
	puts("GPU finished computing.");
	printf("GPU computation time: %f ms\n", total_time / Iterations);
	FILE *fp = fopen("./data/perf_stencil.csv", "a");
	fprintf(fp, "star_2d1r,baseline,%d,%d,%f,%f\n", DIM_M, DIM_N,
			total_time / Iterations * 1000,
			((double)DIM_M * DIM_N * Iterations * 3) / total_time / 1e6);
	fclose(fp);

	free(h_in);
	free(h_out);
	cudaFree(in);
	cudaFree(out);
	return 0;
}
