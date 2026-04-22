#include <mma.h>

#define WARP_SIZE 32

#ifndef BLOCK_WARPs
#define BLOCK_WARPs 2
#endif

#define BLOCK_DIM WARP_SIZE *BLOCK_WARPs

namespace wmma_reduction
{
    void reduction_64n(double * d_in, double * d_out, int num_segments, dim3 gridDim, dim3 blockDim, int segment_size);
}