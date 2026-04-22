#include "common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>

#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>

double random_double(double a, double b)
{
    srand(time(NULL));
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0)
    {
        perror("open /dev/urandom failed");
        exit(EXIT_FAILURE);
    }
    uint64_t rand_bits;
    read(fd, &rand_bits, sizeof(rand_bits));
    close(fd);
    double normalized = (rand_bits >> 11) * (1.0 / (1ULL << 53)); // 只取 53 位用于 double 的尾数
    return a + (b - a) * normalized;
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
    // printf("Maximum Absolute Error: %.17g\n", max_error);
    // printf("Average Relative Error: %.17g\n", avg_relative_error);
    // FILE *fout;
    // fout = fopen("data/error_spmv.csv", "a");
    // fprintf(fout, "%.17g,%.17g\n", max_error, avg_relative_error);
    // fclose(fout);
}

int BinarySearch(int *arr, int len, int target)
{
    int low = 0;
    int high = len;
    int mid = 0;
    while (low <= high)
    {
        mid = (low + high) / 2;
        if (target < arr[mid])
            high = mid - 1;
        else if (target > arr[mid])
            low = mid + 1;
        else
            return mid;
    }
    return -1;
}

void swap_key(int *a, int *b)
{
    int tmp = *a;
    *a = *b;
    *b = tmp;
}

// quick sort key (child function)
int partition_key(int *key, int length, int pivot_index)
{
    int i = 0;
    int small_length = pivot_index;

    int pivot = key[pivot_index];
    swap_key(&key[pivot_index], &key[pivot_index + (length - 1)]);

    for (; i < length; i++)
    {
        if (key[pivot_index + i] < pivot)
        {
            swap_key(&key[pivot_index + i], &key[small_length]);
            small_length++;
        }
    }

    swap_key(&key[pivot_index + length - 1], &key[small_length]);

    return small_length;
}

// quick sort key (child function)
int partition_key_idx(int *key, int *len, int length, int pivot_index)
{
    int i = 0;
    int small_length = pivot_index;

    int pivot = key[pivot_index];
    swap_key(&key[pivot_index], &key[pivot_index + (length - 1)]);
    swap_key(&len[pivot_index], &len[pivot_index + (length - 1)]);

    for (; i < length; i++)
    {
        if (key[pivot_index + i] < pivot)
        {
            swap_key(&key[pivot_index + i], &key[small_length]);
            swap_key(&len[pivot_index + i], &len[small_length]);
            small_length++;
        }
    }

    swap_key(&key[pivot_index + length - 1], &key[small_length]);
    swap_key(&len[pivot_index + length - 1], &len[small_length]);

    return small_length;
}

// quick sort key (main function)
void quick_sort_key(int *key, int length)
{
    if (length == 0 || length == 1)
        return;

    int small_length = partition_key(key, length, 0);
    quick_sort_key(key, small_length);
    quick_sort_key(&key[small_length + 1], length - small_length - 1);
}

void quick_sort_key_idx(int *key, int *len, int length)
{
    if (length == 0 || length == 1)
        return;

    int small_length = partition_key_idx(key, len, length, 0);
    quick_sort_key_idx(key, len, small_length);
    quick_sort_key_idx(&key[small_length + 1], &len[small_length + 1], length - small_length - 1);
}

// void initVec(MAT_VAL_TYPE *vec, int length)
// {
//     for (int i = 0; i < length; ++i)
//     {
//         // vec[i] = rand() % 20 * 0.1;
//         vec[i] = random_double(1, 10);
//     }
// }
void initVec(MAT_VAL_TYPE *a, int m, int n)
{
    int init = 1325;
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < n; j++)
        {
            init = 3125 * init % 65536;
            a[i * n + j] = (init - 32768.0) / 16383.0;
        }
    }
}
#ifdef f64
__device__ __forceinline__ void mma_m8n8k4(MAT_VAL_TYPE *acc, MAT_VAL_TYPE &frag_a, MAT_VAL_TYPE &frag_b)
{
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64"
        " { %0, %1 }, "
        " { %2 }, "
        " { %3 }, "
        " { %0, %1 };"
        : "+d"(acc[0]), "+d"(acc[1]) : "d"(frag_a), "d"(frag_b));
}
#endif

#ifdef f64
__device__ __forceinline__ void fp64_cuda_gemm_ptx(double *acc, double &frag_a, double &frag_b, int x, int y)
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
#endif

#ifdef f64
__device__ __forceinline__ void gemm(double &value1, double &value2, double *valx, int *valy, double *X)
{
    value1 += valx[0] * X[valy[0]];
    value1 += valx[1] * X[valy[1]];
    value1 += valx[2] * X[valy[2]];
    value1 += valx[3] * X[valy[3]];
    value2 += valx[0] * X[valy[4]];
    value2 += valx[1] * X[valy[5]];
    value2 += valx[2] * X[valy[6]];
    value2 += valx[3] * X[valy[7]];
}
#endif

int get_max(int *arr, int len)
{
    int max = arr[0];
    for (int i = 1; i < len; i++)
    {
        if (arr[i] > max)
            max = arr[i];
    }
    return max;
}

void count_sort(int *arr, int *idx, int len, int exp)
{
    int *temp_arr = (int *)malloc(sizeof(int) * len);
    int *temp_idx = (int *)malloc(sizeof(int) * len);
    int buckets[10] = {0};

    for (int i = 0; i < len; i++)
    {
        buckets[(arr[i] / exp) % 10]++;
    }

    for (int i = 1; i < 10; i++)
    {
        buckets[i] += buckets[i - 1];
    }

    for (int i = 0; i < len; i++)
    {
        int offset = len - (buckets[(arr[i] / exp) % 10] - 1) - 1;
        temp_arr[offset] = arr[i];
        temp_idx[offset] = idx[i];
        buckets[(arr[i] / exp) % 10]--;
    }

    for (int i = 0; i < len; i++)
    {
        arr[i] = temp_arr[i];
        idx[i] = temp_idx[i];
    }

    free(temp_arr);
    free(temp_idx);
}

void count_sort_asce(int *arr, int *idx, int len, int exp)
{
    int *temp_arr = (int *)malloc(sizeof(int) * len);
    int *temp_idx = (int *)malloc(sizeof(int) * len);
    int buckets[10] = {0};

    for (int i = 0; i < len; i++)
    {
        buckets[(arr[i] / exp) % 10]++;
    }

    for (int i = 1; i < 10; i++)
    {
        buckets[i] += buckets[i - 1];
    }

    for (int i = len - 1; i >= 0; i++)
    {
        int offset = buckets[(arr[i] / exp) % 10] - 1;
        temp_arr[offset] = arr[i];
        temp_idx[offset] = idx[i];
        buckets[(arr[i] / exp) % 10]--;
    }

    for (int i = 0; i < len; i++)
    {
        arr[i] = temp_arr[i];
        idx[i] = temp_idx[i];
    }

    free(temp_arr);
    free(temp_idx);
}

void radix_sort(int *arr, int *idx, int len)
{
    int max = get_max(arr, len);
    for (int exp = 1; max / exp > 0; exp *= 10)
    {
        count_sort(arr, idx, len, exp);
    }
}

void radix_sort_asce(int *arr, int *idx, int len)
{
    int max = get_max(arr, len);
    for (int exp = 1; max / exp > 0; exp *= 10)
    {
        count_sort_asce(arr, idx, len, exp);
    }
}