#ifndef __GEdoubleRANDOM_HPP__
#define __GEdoubleRANDOM_HPP__

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdio.h>
#include <sys/time.h>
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

    printf("Maximum Absolute Error: %.17g\n", max_error);
    printf("Average Relative Error: %.17g\n", avg_relative_error);
    // FILE *fout;
    // fout = fopen("./data/error_gemv.csv", "a");
    // fprintf(fout, "%.17g,%.17g\n", max_error, avg_relative_error);
    // fclose(fout);
}


double get_random()
{
  srand(time(NULL));
  return ((double)(rand()) / (double)(RAND_MAX - 1));
}

static double *getRandom2DArray(int width_y, int width_x)
{
  double(*a)[width_x] = (double(*)[width_x]) new double[width_y * width_x];
  for (int j = 0; j < width_y; j++)
    for (int k = 0; k < width_x; k++)
    {
      a[j][k] = get_random();
    }
  return (double *)a;
}

double *getRandom3DArray(int height, int width_y, int width_x)
{
  double(*a)[width_y][width_x] =
      (double(*)[width_y][width_x]) new double[height * width_y * width_x];
  for (int i = 0; i < height; i++)
    for (int j = 0; j < width_y; j++)
      for (int k = 0; k < width_x; k++)
      {
        a[i][j][k] = get_random();
      }
  return (double *)a;
}

static double *getZero2DArray(int width_y, int width_x)
{
  double(*a)[width_x] = (double(*)[width_x]) new double[width_y * width_x];
  memset((void *)a, 0, sizeof(double) * width_y * width_x);
  return (double *)a;
}

double *getZero3DArray(int height, int width_y, int width_x)
{
  double(*a)[width_y][width_x] =
      (double(*)[width_y][width_x]) new double[height * width_y * width_x];
  memset((void *)a, 0, sizeof(double) * height * width_y * width_x);
  return (double *)a;
}

static double checkError2D(int width_x, const double *l_output, const double *l_reference, int y_lb, int y_ub,
                           int x_lb, int x_ub)
{
  const double(*output)[width_x] = (const double(*)[width_x])(l_output);
  const double(*reference)[width_x] = (const double(*)[width_x])(l_reference);
  double error = 0.0;
  double max_error = 1e-13;
  int max_k = 0, max_j = 0;
  for (int j = y_lb; j < y_ub; j++)
    for (int k = x_lb; k < x_ub; k++)
    {
      // printf ("Values at index (%d,%d) are %.6f and %.6f\n", j, k, reference[j][k], output[j][k]);
      double curr_error = output[j][k] - reference[j][k];
      curr_error = (curr_error < 0.0 ? -curr_error : curr_error);
      error += curr_error * curr_error;
      if (curr_error > max_error)
      {
        printf("Values at index (%d,%d) differ : %.6f and %.6f\n", j, k, reference[j][k], output[j][k]);
        max_error = curr_error;
        max_k = k;
        max_j = j;
      }
    }
  printf("[Test] Max Error : %e @ (,%d,%d)\n", max_error, max_j, max_k);
  error = sqrt(error / ((y_ub - y_lb) * (x_ub - x_lb)));
  return error;
}

double checkError3D(int width_y, int width_x, const double *l_output, const double *l_reference, int z_lb,
                    int z_ub, int y_lb, int y_ub, int x_lb, int x_ub)
{
  const double(*output)[width_y][width_x] =
      (const double(*)[width_y][width_x])(l_output);
  const double(*reference)[width_y][width_x] =
      (const double(*)[width_y][width_x])(l_reference);
  double error = 0.0;
  double max_error = 1e-13;
  int max_k = 0, max_j = 0, max_i = 0;
  for (int i = z_lb; i < z_ub; i++)
    for (int j = y_lb; j < y_ub; j++)
      for (int k = x_lb; k < x_ub; k++)
      {
        // printf ("real var1[%d][%d][%d] = %.6f and %.6f\n", i, j, k, reference[i][j][k], output[i][j][k]);
        double curr_error = output[i][j][k] - reference[i][j][k];
        curr_error = (curr_error < 0.0 ? -curr_error : curr_error);
        error += curr_error * curr_error;
        if (curr_error > max_error)
        {
          printf("Values at index (%d,%d,%d) differ : %.6f and %.6f\n", i, j, k, reference[i][j][k], output[i][j][k]);
          max_error = curr_error;
          max_k = k;
          max_j = j;
          max_i = i;
        }
      }
  printf("[Test] Max Error : %e @ (%d,%d,%d)\n", max_error, max_i, max_j, max_k);
  error = sqrt(error / ((z_ub - z_lb) * (y_ub - y_lb) * (x_ub - x_lb)));
  return error;
}

#endif
