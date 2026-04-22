#include <cstdlib>
void setup_2d(double *data, int nx, int ny, int n_batch);
void doit_2d(int iter);
void finalize_2d(double *result);
// const int PRIME = 100003;

void initVec(double *a, int m, int n)
{
    int init = 1325;
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < n; j++)
        {
            init = 3125 * init % 65536;
            a[i * n + j] = (init - 32768.0) / (16384 + 1);
        }
    }
}

void generate_data(double *data, int n, int n_batch, int seed = 42)
{
    srand(11);
    for (int i = 0; i < n_batch; ++i)
    {
        // #pragma omp parallel for
        for (int j = 0; j < n; ++j)
        {
            // data[0 + j * 2 + i * n * 2] = 0.0001f * (j % PRIME) / PRIME;
            // data[1 + j * 2 + i * n * 2] = 0.0001f * (j % PRIME) / PRIME;
            data[0 + j * 2 + i * n * 2] = 0.0001f * rand() / RAND_MAX;
            data[1 + j * 2 + i * n * 2] = 0.0001f * rand() / RAND_MAX;
        }
    }
}