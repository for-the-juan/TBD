#include "utils.h"

__global__ void compute_Cub_bin(MAT_PTR_TYPE *BlcPtrA, int *BlcCidA, MAT_PTR_TYPE *BlcPtrB,
                                MAT_PTR_TYPE *BlcCub, int m, int *bin_offset)
{
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int rowid = global_tid;
    if (rowid >= m)
        return;

    int start_blc = BlcPtrA[rowid];
    int end_blc = BlcPtrA[rowid + 1];

    int cur_Cub = 0;
    for (int i = start_blc; i < end_blc; i++)
    {
        int cidA = BlcCidA[i];
        cur_Cub += BlcPtrB[cidA + 1] - BlcPtrB[cidA];
    }
    BlcCub[rowid] = cur_Cub;

    if (cur_Cub < 128)
    {
        atomicAdd(&bin_offset[0], 1);
    }
    else if (cur_Cub >= 128 && cur_Cub < 256)
    {
        atomicAdd(&bin_offset[1], 1);
    }
    else if (cur_Cub >= 256 && cur_Cub < 512)
    {
        atomicAdd(&bin_offset[2], 1);
    }
    else if (cur_Cub >= 512 && cur_Cub < 1024)
    {
        atomicAdd(&bin_offset[3], 1);
    }
    else if (cur_Cub >= 1024 && cur_Cub < 2048)
    {
        atomicAdd(&bin_offset[4], 1);
    }
    else if (cur_Cub >= 2048 && cur_Cub < 4096)
    {
        atomicAdd(&bin_offset[5], 1);
    }
    else if (cur_Cub >= 4096 && cur_Cub < 8192)
    {
        atomicAdd(&bin_offset[6], 1);
    }
    else
    {
        atomicAdd(&bin_offset[7], 1);
    }
    __syncthreads();
}

__global__ void set_bin(int m, MAT_PTR_TYPE *BlcCub, MAT_IDX_TYPE *bin_rowidx, int *bin_offset, int *bin_size, int *max_num)
{
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int rowid = global_tid;
    if (rowid >= m)
        return;

    int cur_Cub = BlcCub[rowid];
    int idx = 0;

    if (cur_Cub < 128)
    {
        idx = atomicAdd(&bin_size[0], 1);
        bin_rowidx[bin_offset[0] + idx] = rowid;
    }
    else if (cur_Cub >= 128 && cur_Cub < 256)
    {
        idx = atomicAdd(&bin_size[1], 1);
        bin_rowidx[bin_offset[1] + idx] = rowid;
    }
    else if (cur_Cub >= 256 && cur_Cub < 512)
    {
        idx = atomicAdd(&bin_size[2], 1);
        bin_rowidx[bin_offset[2] + idx] = rowid;
    }
    else if (cur_Cub >= 512 && cur_Cub < 1024)
    {
        idx = atomicAdd(&bin_size[3], 1);
        bin_rowidx[bin_offset[3] + idx] = rowid;
    }
    else if (cur_Cub >= 1024 && cur_Cub < 2048)
    {
        idx = atomicAdd(&bin_size[4], 1);
        bin_rowidx[bin_offset[4] + idx] = rowid;
    }
    else if (cur_Cub >= 2048 && cur_Cub < 4096)
    {
        idx = atomicAdd(&bin_size[5], 1);
        bin_rowidx[bin_offset[5] + idx] = rowid;
    }
    else if (cur_Cub >= 4096 && cur_Cub < 8192)
    {
        idx = atomicAdd(&bin_size[6], 1);
        bin_rowidx[bin_offset[6] + idx] = rowid;
    }
    else
    {
        idx = atomicAdd(&bin_size[7], 1);
        bin_rowidx[bin_offset[7] + idx] = rowid;
        atomicMax(max_num, cur_Cub);
    }
}

template <int SM_SIZE>
__global__ void symbolic_spgemm_step1(int *bin_rowidx, int *bin_offset, int bin,
                                      MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA,
                                      MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB,
                                      MAT_PTR_TYPE *BlcPtrC, int m, int n, int k)
{
    int bid = blockIdx.x;
    int bin_row_offset = bin_offset[bin] + bid;
    if (bin_row_offset >= bin_offset[bin + 1])
        return;

    int rowid = bin_rowidx[bin_row_offset];

    __shared__ int hashtable[SM_SIZE];

    int warpid = threadIdx.x / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    for (int i = threadIdx.x; i < SM_SIZE; i += blockDim.x)
    {
        hashtable[i] = -1;
    }
    __syncthreads();

    int start_blc = BlcPtrA[rowid];
    int end_blc = BlcPtrA[rowid + 1];

    MAT_PTR_TYPE local_nz_num = 0;

    for (int i = start_blc + warpid; i < end_blc; i += WARP_NUM_SPGM)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        for (int j = BlcPtrB[cidA] + laneid; j < BlcPtrB[cidA + 1]; j += WARP_SIZE)
        {
            MAT_IDX_TYPE cidB = BlcCidB[j];
            MAT_MAP_TYPE mapB = BlcMapB[j];

            MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);

            if (mapC)
            {
                const int key = cidB;
                int hashadr = key & (SM_SIZE - 1);
                while (1)
                {
                    int keyexist = hashtable[hashadr];
                    if (keyexist == key)
                        break;
                    else if (keyexist == -1)
                    {
                        int idx = atomicCAS(hashtable + hashadr, -1, key);
                        if (idx == -1)
                        {
                            local_nz_num++;
                            break;
                        }
                    }
                    else
                    {
                        hashadr = (hashadr + 1) & (SM_SIZE - 1);
                    }
                }
            }
        }
    }
    __syncthreads();

    local_nz_num = warpReduceSum(local_nz_num);
    if (laneid == 0)
    {
        atomicAdd(BlcPtrC + rowid, local_nz_num);
    }
}

template <int SM_SIZE>
__global__ void symbolic_spgemm_step1_large(int *bin_rowidx, int *bin_offset, int bin,
                                            int *over_num, int *over_rid,
                                            MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA,
                                            MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB,
                                            MAT_PTR_TYPE *BlcPtrC, int m, int n, int k)
{
    int bid = blockIdx.x;
    int bin_row_offset = bin_offset[bin] + bid;
    if (bin_row_offset >= bin_offset[bin + 1])
        return;

    int rowid = bin_rowidx[bin_row_offset];

    __shared__ int hashtable[SM_SIZE];
    __shared__ int check_num[1];

    int warpid = threadIdx.x / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    for (int i = threadIdx.x; i < SM_SIZE; i += blockDim.x)
    {
        hashtable[i] = -1;
    }
    if (threadIdx.x == 0)
    {
        check_num[0] = 0;
    }
    __syncthreads();

    int start_blc = BlcPtrA[rowid];
    int end_blc = BlcPtrA[rowid + 1];

    int edge = SM_SIZE * 0.75;

    for (int i = start_blc + warpid; i < end_blc; i += WARP_NUM_SPGM)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        for (int j = BlcPtrB[cidA] + laneid; j < BlcPtrB[cidA + 1]; j += WARP_SIZE)
        {
            MAT_IDX_TYPE cidB = BlcCidB[j];
            MAT_MAP_TYPE mapB = BlcMapB[j];

            MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);

            if (mapC)
            {
                const int key = cidB;
                int hashadr = key & (SM_SIZE - 1);
                while (check_num[0] < edge)
                {
                    int keyexist = hashtable[hashadr];
                    if (keyexist == key)
                        break;
                    else if (keyexist == -1)
                    {
                        int idx = atomicCAS(hashtable + hashadr, -1, key);
                        if (idx == -1)
                        {
                            atomicAdd(&check_num[0], 1);
                            break;
                        }
                    }
                    else
                    {
                        hashadr = (hashadr + 1) & (SM_SIZE - 1);
                    }
                }
            }
            if (check_num[0] >= edge)
                break;
        }
        if (check_num[0] >= edge)
            break;
    }
    __syncthreads();

    if (check_num[0] >= edge)
    {
        if (threadIdx.x == 0)
        {
            int id = atomicAdd(over_num, 1);
            over_rid[id] = rowid;
        }
    }
    else
    {
        if (threadIdx.x == 0)
            BlcPtrC[rowid] = check_num[0];
    }
}

__global__ void symbolic_spgemm_step1_gl(int *over_rowidx, int *hashtable, int hashsize,
                                         MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA,
                                         MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB,
                                         MAT_PTR_TYPE *BlcPtrC, int m, int n, int k)
{
    int bid = blockIdx.x;
    int rowid = over_rowidx[bid];

    int warpid = threadIdx.x / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    int start_blc = BlcPtrA[rowid];
    int end_blc = BlcPtrA[rowid + 1];

    MAT_PTR_TYPE local_nz_num = 0;

    int *cur_hashtable = hashtable + hashsize * bid;

    for (int i = start_blc + warpid; i < end_blc; i += WARP_NUM_SPGM)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        for (int j = BlcPtrB[cidA] + laneid; j < BlcPtrB[cidA + 1]; j += WARP_SIZE)
        {
            MAT_IDX_TYPE cidB = BlcCidB[j];
            MAT_MAP_TYPE mapB = BlcMapB[j];

            MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);

            if (mapC)
            {
                const int key = cidB;
                int hashadr = key % hashsize;
                while (1)
                {
                    int keyexist = cur_hashtable[hashadr];
                    if (keyexist == key)
                        break;
                    else if (keyexist == -1)
                    {
                        int idx = atomicCAS(cur_hashtable + hashadr, -1, key);
                        if (idx == -1)
                        {
                            local_nz_num++;
                            break;
                        }
                    }
                    else
                    {
                        hashadr = (hashadr + 1) % hashsize;
                    }
                }
            }
        }
    }
    __syncwarp();

    local_nz_num = warpReduceSum(local_nz_num);

    if (laneid == 0)
    {
        atomicAdd(BlcPtrC + rowid, local_nz_num);
    }
}

template <int SM_SIZE>
__global__ void symbolic_spgemm_step2(int *bin_rowidx, int *bin_offset, int bin,
                                      MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA,
                                      MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB,
                                      MAT_PTR_TYPE *BlcPtrC, MAT_IDX_TYPE *BlcCidC, int m, int n, int k)
{
    int bid = blockIdx.x;
    int bin_row_offset = bin_offset[bin] + bid;
    if (bin_row_offset >= bin_offset[bin + 1])
        return;

    int rowid = bin_rowidx[bin_row_offset];

    __shared__ MAT_IDX_TYPE hashtable[SM_SIZE];
    __shared__ MAT_PTR_TYPE nz_num[1];

    int warpid = threadIdx.x / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    for (int i = threadIdx.x; i < SM_SIZE; i += blockDim.x)
    {
        hashtable[i] = -1;
    }
    if (threadIdx.x == 0)
        nz_num[0] = 0;
    __syncthreads();

    int start_blc = BlcPtrA[rowid];
    int end_blc = BlcPtrA[rowid + 1];

    for (int i = start_blc + warpid; i < end_blc; i += WARP_NUM_SPGM)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        for (int j = BlcPtrB[cidA] + laneid; j < BlcPtrB[cidA + 1]; j += WARP_SIZE)
        {
            MAT_IDX_TYPE cidB = BlcCidB[j];
            MAT_MAP_TYPE mapB = BlcMapB[j];

            MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);

            if (mapC)
            {
                const int key = cidB;
                int hashadr = key & (SM_SIZE - 1);
                while (1)
                {
                    int keyexist = hashtable[hashadr];
                    if (keyexist == key)
                        break;
                    else if (keyexist == -1)
                    {
                        int idx = atomicCAS(hashtable + hashadr, -1, key);
                        if (idx == -1)
                        {
                            break;
                        }
                    }
                    else
                    {
                        hashadr = (hashadr + 1) & (SM_SIZE - 1);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE)
    {
        for (int i = laneid; i < SM_SIZE; i += WARP_SIZE)
        {
            if (hashtable[i] != -1)
            {
                int ind = atomicAdd(&nz_num[0], 1);
                hashtable[ind] = hashtable[i];
            }
        }
    }
    __syncthreads();

    int len = nz_num[0];

    int offset = BlcPtrC[rowid];
    int target, count;
    for (int i = threadIdx.x; i < len; i += blockDim.x)
    {
        target = hashtable[i];
        count = 0;
        for (int j = 0; j < len; j++)
        {
            count += (unsigned int)(hashtable[j] - target) >> 31;
        }
        BlcCidC[offset + count] = target;
    }
}

template <int SM_SIZE>
__global__ void symbolic_spgemm_step2_large(int *bin_rowidx, int *bin_offset, int bin,
                                            int *over_num, int *over_rid,
                                            MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA,
                                            MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB,
                                            MAT_PTR_TYPE *BlcPtrC, MAT_IDX_TYPE *BlcCidC, int m, int n, int k)
{
    int bid = blockIdx.x;
    int bin_row_offset = bin_offset[bin] + bid;
    if (bin_row_offset >= bin_offset[bin + 1])
        return;

    int rowid = bin_rowidx[bin_row_offset];

    __shared__ MAT_IDX_TYPE hashtable[SM_SIZE];
    __shared__ MAT_PTR_TYPE nz_num[1];
    __shared__ int check_num[1];

    int warpid = threadIdx.x / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    for (int i = threadIdx.x; i < SM_SIZE; i += blockDim.x)
    {
        hashtable[i] = -1;
    }
    if (threadIdx.x == 0)
    {
        nz_num[0] = 0;
        check_num[0] = 0;
    }
    __syncthreads();

    int start_blc = BlcPtrA[rowid];
    int end_blc = BlcPtrA[rowid + 1];

    int edge = SM_SIZE * 0.75;
    // int loopnum = 0;

    for (int i = start_blc + warpid; i < end_blc; i += WARP_NUM_SPGM)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        for (int j = BlcPtrB[cidA] + laneid; j < BlcPtrB[cidA + 1]; j += WARP_SIZE)
        {
            MAT_IDX_TYPE cidB = BlcCidB[j];
            MAT_MAP_TYPE mapB = BlcMapB[j];

            MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);

            if (mapC)
            {
                const int key = cidB;
                int hashadr = key & (SM_SIZE - 1);
                // while(check_num[0] < edge && loopnum < edge)
                while (check_num[0] < edge)
                {
                    int keyexist = hashtable[hashadr];
                    if (keyexist == key)
                        break;
                    else if (keyexist == -1)
                    {
                        int idx = atomicCAS(hashtable + hashadr, -1, key);
                        if (idx == -1)
                        {
                            atomicAdd(&check_num[0], 1);
                            break;
                        }
                    }
                    else
                    {
                        hashadr = (hashadr + 1) & (SM_SIZE - 1);
                        // loopnum ++;
                    }
                }
            }
            if (check_num[0] >= edge)
                break;
        }
        if (check_num[0] >= edge)
            break;
    }
    __syncthreads();

    if (check_num[0] >= edge)
    {
        if (threadIdx.x == 0)
        {
            int id = atomicAdd(over_num, 1);
            over_rid[id] = rowid;
        }
    }
    else
    {
        if (threadIdx.x < WARP_SIZE)
        {
            for (int i = laneid; i < SM_SIZE; i += WARP_SIZE)
            {
                if (hashtable[i] != -1)
                {
                    int ind = atomicAdd(&nz_num[0], 1);
                    hashtable[ind] = hashtable[i];
                }
            }
        }
        __syncthreads();

        int len = nz_num[0];

        int offset = BlcPtrC[rowid];
        int target, count;
        for (int i = threadIdx.x; i < len; i += blockDim.x)
        {
            target = hashtable[i];
            count = 0;
            for (int j = 0; j < len; j++)
            {
                count += (unsigned int)(hashtable[j] - target) >> 31;
            }
            BlcCidC[offset + count] = target;
        }
    }
}

__global__ void symbolic_spgemm_step2_gl(int *over_rowidx, int *hashtable, int hashsize,
                                         MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA,
                                         MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB,
                                         MAT_PTR_TYPE *BlcPtrC, MAT_IDX_TYPE *BlcCidC, int m, int n, int k)
{
    int bid = blockIdx.x;
    int rowid = over_rowidx[bid];

    __shared__ MAT_PTR_TYPE nz_num[1];

    int warpid = threadIdx.x / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    if (threadIdx.x == 0)
        nz_num[0] = 0;
    __syncthreads();

    int start_blc = BlcPtrA[rowid];
    int end_blc = BlcPtrA[rowid + 1];

    int *cur_hashtable = hashtable + hashsize * bid;

    for (int i = start_blc + warpid; i < end_blc; i += WARP_NUM_SPGM)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        for (int j = BlcPtrB[cidA] + laneid; j < BlcPtrB[cidA + 1]; j += WARP_SIZE)
        {
            MAT_IDX_TYPE cidB = BlcCidB[j];
            MAT_MAP_TYPE mapB = BlcMapB[j];

            MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);

            if (mapC)
            {
                const int key = cidB;
                int hashadr = key % hashsize;
                while (1)
                {
                    int keyexist = cur_hashtable[hashadr];
                    if (keyexist == key)
                        break;
                    else if (keyexist == -1)
                    {
                        int idx = atomicCAS(cur_hashtable + hashadr, -1, key);
                        if (idx == -1)
                        {
                            break;
                        }
                    }
                    else
                    {
                        hashadr = (hashadr + 1) % hashsize;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE)
    {
        for (int i = laneid; i < hashsize; i += WARP_SIZE)
        {
            if (cur_hashtable[i] != -1)
            {
                int ind = atomicAdd(&nz_num[0], 1);
                cur_hashtable[ind] = cur_hashtable[i];
            }
        }
    }
    __syncthreads();

    int len = nz_num[0];

    int offset = BlcPtrC[rowid];
    int target, count;
    for (int i = threadIdx.x; i < len; i += blockDim.x)
    {
        target = cur_hashtable[i];
        count = 0;
        for (int j = 0; j < len; j++)
        {
            count += (unsigned int)(cur_hashtable[j] - target) >> 31;
        }
        BlcCidC[offset + count] = target;
    }
}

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

__global__ void numeric_spgemm_hybrid(MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA, MAT_VAL_TYPE *BlcValA,
                                      MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB, MAT_VAL_TYPE *BlcValB,
                                      MAT_PTR_TYPE *BlcPtrC, MAT_IDX_TYPE *BlcCidC, MAT_MAP_TYPE *BlcMapC, MAT_VAL_TYPE *BlcValC,
                                      int m, int n, int k)
{
    int gl_tid = threadIdx.x + blockIdx.x * blockDim.x;
    int warpid = gl_tid / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    int x = laneid / 4;
    int y = (laneid % 4) * 2;

    int rowid = warpid;
    if (rowid >= m)
        return;

    int start = BlcPtrA[rowid];
    int end = BlcPtrA[rowid + 1];

    MAT_VAL_TYPE fragA, fragB, fragC[2];

    int laneid_mod_16 = laneid & 15;

    for (int i = start; i < end; i++)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        int left = 0, right = BlcPtrC[rowid + 1] - BlcPtrC[rowid];
        int offsetA = i * BSR_NNZ;

        int startB = BlcPtrB[cidA];
        int endB = BlcPtrB[cidA + 1];

        // if (__builtin_popcount(mapA) >= 10)
        // if (__builtin_popcount(mapA) >= 0)
#ifdef TC
        {
            fragA = BlcValA[offsetA + laneid_mod_16];

            MAT_IDX_TYPE cidB[2];
            MAT_MAP_TYPE mapB[2];
            MAT_MAP_TYPE mapC[2];
            int offsetB[2];

            for (int j = startB; j < endB;)
            {
                cidB[0] = BlcCidB[j];
                mapB[0] = BlcMapB[j];

                mapC[0] = bitMatrixMul(mapA, mapB[0]);
                offsetB[0] = j;
                j++;

                if (mapC[0])
                {
                    do
                    {
                        cidB[1] = j < endB ? BlcCidB[j] : 0;
                        mapB[1] = j < endB ? BlcMapB[j] : 0;

                        mapC[1] = bitMatrixMul(mapA, mapB[1]);

                        offsetB[1] = j;
                        j++;
                    } while (mapC[1] == 0 && j < endB);

                    if (offsetB[1] >= endB || mapC[1] == 0)
                    {
                        int offsetB_val = offsetB[0] * BSR_NNZ;
                        int ext_idx = (laneid_mod_16 / 4) + (laneid_mod_16 & 3) * 4;

                        fragB = laneid < 16 ? BlcValB[offsetB_val + ext_idx] : 0.0;

                        fragC[0] = 0.0, fragC[1] = 0.0;

                        mma_m8n8k4(fragC, fragA, fragB);

                        int offsetC = 0;
                        MAT_IDX_TYPE *curBlcCid = BlcCidC + BlcPtrC[rowid];
                        MAT_MAP_TYPE *curBlcMap = BlcMapC + BlcPtrC[rowid];
                        MAT_VAL_TYPE *curBlcVal = BlcValC + (BlcPtrC[rowid] * BSR_NNZ);

                        if (laneid == 0)
                        {
                            offsetC = BinarySearch2(curBlcCid, left, right, cidB[0]);
                            left = offsetC;
                            curBlcMap[offsetC] |= mapC[0];
                        }
                        offsetC = __shfl_sync(0xffffffff, offsetC, 0);

                        int offsetC_val = offsetC * BSR_NNZ + laneid_mod_16;
                        int laneid_div_4_left = (laneid / 4) * 4;
                        int target_id = laneid_div_4_left + (laneid - laneid_div_4_left) / 2;

                        int laneid_mod_2 = laneid % 2;
                        fragC[0] = __shfl_sync(0xffffffff, fragC[0], target_id);
                        fragC[1] = __shfl_sync(0xffffffff, fragC[1], target_id);
                        MAT_VAL_TYPE res = fragC[laneid_mod_2];

                        if (laneid < 16)
                            curBlcVal[offsetC_val] += res;
                    }
                    else
                    {
                        int offsetB_val = laneid < 16 ? offsetB[0] * BSR_NNZ : offsetB[1] * BSR_NNZ;
                        int ext_idx = (laneid_mod_16 / 4) + (laneid_mod_16 & 3) * 4;

                        fragB = BlcValB[offsetB_val + ext_idx];

                        fragC[0] = 0, fragC[1] = 0;

                        mma_m8n8k4(fragC, fragA, fragB);

                        int offsetC[2] = {0};
                        MAT_IDX_TYPE *curBlcCid = BlcCidC + BlcPtrC[rowid];
                        MAT_MAP_TYPE *curBlcMap = BlcMapC + BlcPtrC[rowid];
                        MAT_VAL_TYPE *curBlcVal = BlcValC + (BlcPtrC[rowid] * BSR_NNZ);

                        if (laneid == 0)
                        {
                            offsetC[0] = BinarySearch2(curBlcCid, left, right, cidB[0]);
                            left = offsetC[0];
                            curBlcMap[offsetC[0]] |= mapC[0];
                        }
                        offsetC[0] = __shfl_sync(0xffffffff, offsetC[0], 0);

                        if (laneid == 0)
                        {
                            offsetC[1] = BinarySearch2(curBlcCid, left, right, cidB[1]);
                            left = offsetC[1];
                            curBlcMap[offsetC[1]] |= mapC[1];
                        }
                        offsetC[1] = __shfl_sync(0xffffffff, offsetC[1], 0);
                        __syncwarp();

                        int offsetC_val = laneid < 16 ? (offsetC[0] * BSR_NNZ + laneid_mod_16) : (offsetC[1] * BSR_NNZ + laneid_mod_16);
                        int laneid_div_4_left = (laneid / 4) * 4;
                        int target_id = laneid < 16 ? (laneid_div_4_left + (laneid - laneid_div_4_left) / 2) : (laneid_div_4_left + 2 + (laneid - laneid_div_4_left) / 2);

                        int laneid_mod_2 = laneid % 2;

                        fragC[0] = __shfl_sync(0xffffffff, fragC[0], target_id);
                        fragC[1] = __shfl_sync(0xffffffff, fragC[1], target_id);
                        MAT_VAL_TYPE res = fragC[laneid_mod_2];

                        curBlcVal[offsetC_val] += res;
                    }
                }
            }
        }
#elif defined(CC)
        {
            fragA = BlcValA[offsetA + laneid_mod_16];

            MAT_IDX_TYPE cidB[2];
            MAT_MAP_TYPE mapB[2];
            MAT_MAP_TYPE mapC[2];
            int offsetB[2];

            for (int j = startB; j < endB;)
            {
                cidB[0] = BlcCidB[j];
                mapB[0] = BlcMapB[j];

                mapC[0] = bitMatrixMul(mapA, mapB[0]);
                offsetB[0] = j;
                j++;

                if (mapC[0])
                {
                    do
                    {
                        cidB[1] = j < endB ? BlcCidB[j] : 0;
                        mapB[1] = j < endB ? BlcMapB[j] : 0;

                        mapC[1] = bitMatrixMul(mapA, mapB[1]);

                        offsetB[1] = j;
                        j++;
                    } while (mapC[1] == 0 && j < endB);

                    if (offsetB[1] >= endB || mapC[1] == 0)
                    {
                        int offsetB_val = offsetB[0] * BSR_NNZ;
                        int ext_idx = (laneid_mod_16 / 4) + (laneid_mod_16 & 3) * 4;

                        fragB = laneid < 16 ? BlcValB[offsetB_val + ext_idx] : 0.0;

                        fragC[0] = 0.0, fragC[1] = 0.0;

                        // mma_m8n8k4(fragC, fragA, fragB);
                        fp64_cuda_gemm_ptx(fragC, fragA, fragB, x, y);

                        int offsetC = 0;
                        MAT_IDX_TYPE *curBlcCid = BlcCidC + BlcPtrC[rowid];
                        MAT_MAP_TYPE *curBlcMap = BlcMapC + BlcPtrC[rowid];
                        MAT_VAL_TYPE *curBlcVal = BlcValC + (BlcPtrC[rowid] * BSR_NNZ);

                        if (laneid == 0)
                        {
                            offsetC = BinarySearch2(curBlcCid, left, right, cidB[0]);
                            left = offsetC;
                            curBlcMap[offsetC] |= mapC[0];
                        }
                        offsetC = __shfl_sync(0xffffffff, offsetC, 0);

                        int offsetC_val = offsetC * BSR_NNZ + laneid_mod_16;
                        int laneid_div_4_left = (laneid / 4) * 4;
                        int target_id = laneid_div_4_left + (laneid - laneid_div_4_left) / 2;

                        int laneid_mod_2 = laneid % 2;
                        fragC[0] = __shfl_sync(0xffffffff, fragC[0], target_id);
                        fragC[1] = __shfl_sync(0xffffffff, fragC[1], target_id);
                        MAT_VAL_TYPE res = fragC[laneid_mod_2];

                        if (laneid < 16)
                            curBlcVal[offsetC_val] += res;
                    }
                    else
                    {
                        int offsetB_val = laneid < 16 ? offsetB[0] * BSR_NNZ : offsetB[1] * BSR_NNZ;
                        int ext_idx = (laneid_mod_16 / 4) + (laneid_mod_16 & 3) * 4;

                        fragB = BlcValB[offsetB_val + ext_idx];

                        fragC[0] = 0, fragC[1] = 0;

                        // mma_m8n8k4(fragC, fragA, fragB);
                        fp64_cuda_gemm_ptx(fragC, fragA, fragB, x, y);

                        int offsetC[2] = {0};
                        MAT_IDX_TYPE *curBlcCid = BlcCidC + BlcPtrC[rowid];
                        MAT_MAP_TYPE *curBlcMap = BlcMapC + BlcPtrC[rowid];
                        MAT_VAL_TYPE *curBlcVal = BlcValC + (BlcPtrC[rowid] * BSR_NNZ);

                        if (laneid == 0)
                        {
                            offsetC[0] = BinarySearch2(curBlcCid, left, right, cidB[0]);
                            left = offsetC[0];
                            curBlcMap[offsetC[0]] |= mapC[0];
                        }
                        offsetC[0] = __shfl_sync(0xffffffff, offsetC[0], 0);

                        if (laneid == 0)
                        {
                            offsetC[1] = BinarySearch2(curBlcCid, left, right, cidB[1]);
                            left = offsetC[1];
                            curBlcMap[offsetC[1]] |= mapC[1];
                        }
                        offsetC[1] = __shfl_sync(0xffffffff, offsetC[1], 0);
                        __syncwarp();

                        int offsetC_val = laneid < 16 ? (offsetC[0] * BSR_NNZ + laneid_mod_16) : (offsetC[1] * BSR_NNZ + laneid_mod_16);
                        int laneid_div_4_left = (laneid / 4) * 4;
                        int target_id = laneid < 16 ? (laneid_div_4_left + (laneid - laneid_div_4_left) / 2) : (laneid_div_4_left + 2 + (laneid - laneid_div_4_left) / 2);

                        int laneid_mod_2 = laneid % 2;

                        fragC[0] = __shfl_sync(0xffffffff, fragC[0], target_id);
                        fragC[1] = __shfl_sync(0xffffffff, fragC[1], target_id);
                        MAT_VAL_TYPE res = fragC[laneid_mod_2];

                        curBlcVal[offsetC_val] += res;
                    }
                }
            }
        }
#elif defined(CCE)
        // else
        {
            for (int j = startB + laneid; j < endB; j += WARP_SIZE)
            {
                MAT_IDX_TYPE cidB = BlcCidB[j];
                MAT_MAP_TYPE mapB = BlcMapB[j];

                MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);
                if (mapC)
                {
                    int offsetB = j * BSR_NNZ;

                    int strideA = __builtin_popcount(mapA);
                    int strideB = __builtin_popcount(mapB);

                    MAT_VAL_TYPE temp_valC[BSR_NNZ] = {0};

                    for (int ii = 0; ii < BSR_M; ++ii)
                    {
                        for (int jj = 0; jj < BSR_N; ++jj)
                        {
                            MAT_VAL_TYPE a = BlcValA[offsetA + ii * BSR_N + jj];
                            if (mapA & (1 << (ii * BSR_N + jj)))
                            {
                                for (int kk = 0; kk < BSR_N; ++kk)
                                {
                                    MAT_VAL_TYPE b = BlcValB[offsetB + jj * BSR_N + kk];
                                    if (mapB & (1 << (jj * BSR_N + kk)))
                                    {
                                        temp_valC[ii * BSR_N + kk] += a * b;
                                    }
                                }
                            }
                        }
                    }

                    MAT_IDX_TYPE *curBlcCid = BlcCidC + BlcPtrC[rowid];
                    MAT_MAP_TYPE *curBlcMap = BlcMapC + BlcPtrC[rowid];
                    MAT_VAL_TYPE *curBlcVal = BlcValC + (BlcPtrC[rowid] * BSR_NNZ);
                    int offsetC = BinarySearch2(curBlcCid, left, right, cidB);
                    left = offsetC;
                    curBlcMap[offsetC] |= mapC;

                    for (int rc = 0; rc < BSR_NNZ; rc++)
                    {
                        if (getbit(mapC, rc))
                        {
                            curBlcVal[offsetC * BSR_NNZ + rc] += temp_valC[rc];
                        }
                    }
                }
            }
        }
#endif
    }
}

__global__ void numeric_spgemm_hybrid_tf32(MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA, float *BlcValA,
                                           MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB, float *BlcValB,
                                           MAT_PTR_TYPE *BlcPtrC, MAT_IDX_TYPE *BlcCidC, MAT_MAP_TYPE *BlcMapC, float *BlcValC,
                                           int m, int n, int k)
{
    int gl_tid = threadIdx.x + blockIdx.x * blockDim.x;
    int warpid = gl_tid / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    int rowid = warpid;
    if (rowid >= m)
        return;

    int start = BlcPtrA[rowid];
    int end = BlcPtrA[rowid + 1];

    // MAT_VAL_TYPE fragA, fragB, fragC[2];
    uint32_t fragA[2] = {0};
    uint32_t fragB[1] = {0};

    float fragC[4] = {0};

    int laneid_mod_16 = laneid & 15;

    MAT_IDX_TYPE *curBlcCid = BlcCidC + BlcPtrC[rowid];
    MAT_MAP_TYPE *curBlcMap = BlcMapC + BlcPtrC[rowid];
    float *curBlcVal = BlcValC + (BlcPtrC[rowid] * BSR_NNZ);

    for (int i = start; i < end; i++)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        int left = 0, right = BlcPtrC[rowid + 1] - BlcPtrC[rowid];
        int offsetA = i * BSR_NNZ;

        int startB = BlcPtrB[cidA];
        int endB = BlcPtrB[cidA + 1];

        if (__builtin_popcount(mapA) >= 10)
        {
            // fragA = BlcValA[offsetA + laneid_mod_16];
            asm volatile("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(fragA[0]) : "f"(BlcValA[offsetA + laneid_mod_16]));

            MAT_IDX_TYPE cidB[2];
            MAT_MAP_TYPE mapB[2];
            MAT_MAP_TYPE mapC[2];
            int offsetB[2];

            for (int j = startB; j < endB;)
            {
                cidB[0] = BlcCidB[j];
                mapB[0] = BlcMapB[j];

                mapC[0] = bitMatrixMul(mapA, mapB[0]);
                offsetB[0] = j;
                j++;

                if (mapC[0])
                {
                    do
                    {
                        cidB[1] = j < endB ? BlcCidB[j] : 0;
                        mapB[1] = j < endB ? BlcMapB[j] : 0;

                        mapC[1] = bitMatrixMul(mapA, mapB[1]);

                        offsetB[1] = j;
                        j++;
                    } while (mapC[1] == 0 && j < endB);

                    if (offsetB[1] >= endB || mapC[1] == 0)
                    {
                        int offsetB_val = offsetB[0] * BSR_NNZ;
                        int ext_idx = (laneid_mod_16 / 4) + (laneid_mod_16 & 3) * 4;

                        // fragB = laneid < 16 ? BlcValB[offsetB_val + ext_idx] : 0.0;
                        asm volatile("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(fragB[0]) : "f"((laneid < 16) ? BlcValB[offsetB_val + ext_idx] : 0.0f));

                        fragC[0] = 0.0, fragC[1] = 0.0;

                        mma_m16n8k4_tf32(fragC, fragA, fragB);

                        int offsetC = 0;

                        if (laneid == 0)
                        {
                            offsetC = BinarySearch2(curBlcCid, left, right, cidB[0]);
                            left = offsetC;
                            curBlcMap[offsetC] |= mapC[0];
                        }
                        offsetC = __shfl_sync(0xffffffff, offsetC, 0);

                        int offsetC_val = offsetC * BSR_NNZ + laneid_mod_16;
                        int laneid_div_4_left = (laneid / 4) * 4;
                        int target_id = laneid_div_4_left + (laneid - laneid_div_4_left) / 2;

                        int laneid_mod_2 = laneid % 2;
                        fragC[0] = __shfl_sync(0xffffffff, fragC[0], target_id);
                        fragC[1] = __shfl_sync(0xffffffff, fragC[1], target_id);
                        MAT_VAL_TYPE res = fragC[laneid_mod_2];

                        if (laneid < 16)
                            curBlcVal[offsetC_val] += res;
                    }
                    else
                    {
                        int offsetB_val = laneid < 16 ? offsetB[0] * BSR_NNZ : offsetB[1] * BSR_NNZ;
                        int ext_idx = (laneid_mod_16 / 4) + (laneid_mod_16 & 3) * 4;

                        // fragB = BlcValB[offsetB_val + ext_idx];
                        asm volatile("cvt.rna.tf32.f32  %0, %1;\n" : "=r"(fragB[0]) : "f"(BlcValB[offsetB_val + ext_idx]));

                        fragC[0] = 0, fragC[1] = 0;

                        mma_m16n8k4_tf32(fragC, fragA, fragB);

                        int offsetC[2] = {0};

                        if (laneid == 0)
                        {
                            offsetC[0] = BinarySearch2(curBlcCid, left, right, cidB[0]);
                            left = offsetC[0];
                            curBlcMap[offsetC[0]] |= mapC[0];
                        }
                        offsetC[0] = __shfl_sync(0xffffffff, offsetC[0], 0);

                        if (laneid == 0)
                        {
                            offsetC[1] = BinarySearch2(curBlcCid, left, right, cidB[1]);
                            left = offsetC[1];
                            curBlcMap[offsetC[1]] |= mapC[1];
                        }
                        offsetC[1] = __shfl_sync(0xffffffff, offsetC[1], 0);
                        __syncwarp();

                        int offsetC_val = laneid < 16 ? (offsetC[0] * BSR_NNZ + laneid_mod_16) : (offsetC[1] * BSR_NNZ + laneid_mod_16);
                        int laneid_div_4_left = (laneid / 4) * 4;
                        int target_id = laneid < 16 ? (laneid_div_4_left + (laneid - laneid_div_4_left) / 2) : (laneid_div_4_left + 2 + (laneid - laneid_div_4_left) / 2);

                        int laneid_mod_2 = laneid % 2;

                        fragC[0] = __shfl_sync(0xffffffff, fragC[0], target_id);
                        fragC[1] = __shfl_sync(0xffffffff, fragC[1], target_id);
                        MAT_VAL_TYPE res = fragC[laneid_mod_2];

                        curBlcVal[offsetC_val] += res;
                    }
                }
            }
        }
        else
        {
            for (int j = startB + laneid; j < endB; j += WARP_SIZE)
            {
                MAT_IDX_TYPE cidB = BlcCidB[j];
                MAT_MAP_TYPE mapB = BlcMapB[j];

                MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);
                if (mapC)
                {
                    int offsetB = j * BSR_NNZ;

                    int strideA = __builtin_popcount(mapA);
                    int strideB = __builtin_popcount(mapB);

                    float temp_valC[BSR_NNZ] = {0};

                    for (int ii = 0; ii < BSR_M; ++ii)
                    {
                        for (int jj = 0; jj < BSR_N; ++jj)
                        {
                            float a = BlcValA[offsetA + ii * BSR_N + jj];
                            if (mapA & (1 << (ii * BSR_N + jj)))
                            {
                                for (int kk = 0; kk < BSR_N; ++kk)
                                {
                                    float b = BlcValB[offsetB + jj * BSR_N + kk];
                                    if (mapB & (1 << (jj * BSR_N + kk)))
                                    {
                                        temp_valC[ii * BSR_N + kk] += a * b;
                                    }
                                }
                            }
                        }
                    }

                    int offsetC = BinarySearch2(curBlcCid, left, right, cidB);
                    left = offsetC;
                    curBlcMap[offsetC] |= mapC;

                    for (int rc = 0; rc < BSR_NNZ; rc++)
                    {
                        if (getbit(mapC, rc))
                        {
                            curBlcVal[offsetC * BSR_NNZ + rc] += temp_valC[rc];
                        }
                    }
                }
            }
        }
    }
}

__global__ void numeric_spgemm_hybrid_f16(MAT_PTR_TYPE *BlcPtrA, MAT_IDX_TYPE *BlcCidA, MAT_MAP_TYPE *BlcMapA, uint32_t *BlcValA,
                                          MAT_PTR_TYPE *BlcPtrB, MAT_IDX_TYPE *BlcCidB, MAT_MAP_TYPE *BlcMapB, uint32_t *BlcValB,
                                          MAT_PTR_TYPE *BlcPtrC, MAT_IDX_TYPE *BlcCidC, MAT_MAP_TYPE *BlcMapC, uint32_t *BlcValC,
                                          int m, int n, int k)
{
    int gl_tid = threadIdx.x + blockIdx.x * blockDim.x;
    int warpid = gl_tid / WARP_SIZE;
    int laneid = threadIdx.x & (WARP_SIZE - 1);

    int rowid = warpid;
    if (rowid >= m)
        return;

    half *half_valA = reinterpret_cast<half *>(&BlcValA[0]);
    half *half_valB = reinterpret_cast<half *>(&BlcValB[0]);
    half *half_valC = reinterpret_cast<half *>(&BlcValC[0]);

    MAT_IDX_TYPE *curBlcCid = BlcCidC + BlcPtrC[rowid];
    MAT_MAP_TYPE *curBlcMap = BlcMapC + BlcPtrC[rowid];
    half *curBlcVal = half_valC + (BlcPtrC[rowid] * BSR_NNZ);

    int start = BlcPtrA[rowid];
    int end = BlcPtrA[rowid + 1];

    uint32_t fragA[2], fragB[2];

    int laneid_div_4 = laneid / 4;
    int laneid_mod_4 = laneid & 3;

    for (int i = start; i < end; i++)
    {
        MAT_IDX_TYPE cidA = BlcCidA[i];
        MAT_MAP_TYPE mapA = BlcMapA[i];

        int startB = BlcPtrB[cidA];
        int endB = BlcPtrB[cidA + 1];

        int left = 0, right = BlcPtrC[rowid + 1] - BlcPtrC[rowid];

        if (__builtin_popcount(mapA) >= 10)
        {
            int offsetA = i * BSR_NNZ / 2;
            fragA[0] = BlcValA[offsetA + laneid_mod_4 * 2];
            fragA[1] = BlcValA[offsetA + laneid_mod_4 * 2 + 1];

            int strideB = endB - startB;
            int tail = 0;

            if (strideB > 0 && strideB % 8 != 0)
            {
                tail = strideB % 8;
                endB = endB - tail;
            }

            for (int j = startB; j < endB; j += 8)
            {
                uint32_t *cur_valB = BlcValB + (j * BSR_NNZ / 2);

                MAT_IDX_TYPE cidB = BlcCidB[j + laneid_div_4];
                MAT_MAP_TYPE mapB = BlcMapB[j + laneid_div_4];
                MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);

                fragB[0] = cur_valB[laneid * 2];
                fragB[1] = cur_valB[laneid * 2 + 1];

                half fragC[8] = {0};

                mma_m8n8k4_fp16_rr(fragC, fragA, fragB);

                int offsetC = 0;

                if (mapC)
                {
                    if (laneid_mod_4 == 0)
                    {
                        offsetC = BinarySearch2(curBlcCid, left, right, cidB);
                        left = offsetC;
                        curBlcMap[offsetC] |= mapC;
                    }
                }
                offsetC = __shfl_sync(0xffffffff, offsetC, 0, 4);

                int offsetC_val = offsetC * BSR_NNZ + laneid_mod_4 * 4;
                if (mapC)
                {
                    int startid = laneid < 16 ? 0 : 4;
                    curBlcVal[offsetC_val] += fragC[startid];
                    curBlcVal[offsetC_val + 1] += fragC[startid + 1];
                    curBlcVal[offsetC_val + 2] += fragC[startid + 2];
                    curBlcVal[offsetC_val + 3] += fragC[startid + 3];
                }
            }
            if (tail)
            {
                // int blcid = endB + laneid_div_4;
                uint32_t *cur_valB = BlcValB + (endB * BSR_NNZ / 2);

                MAT_IDX_TYPE cidB = laneid_div_4 < tail ? BlcCidB[endB + laneid_div_4] : 0;
                MAT_MAP_TYPE mapB = laneid_div_4 < tail ? BlcMapB[endB + laneid_div_4] : 0;
                MAT_MAP_TYPE mapC = laneid_div_4 < tail ? bitMatrixMul(mapA, mapB) : 0;

                fragB[0] = laneid_div_4 < tail ? cur_valB[laneid * 2] : 0;
                fragB[1] = laneid_div_4 < tail ? cur_valB[laneid * 2 + 1] : 0;

                half fragC[8] = {0};

                mma_m8n8k4_fp16_rr(fragC, fragA, fragB);

                int offsetC = 0;

                if (mapC)
                {
                    if (laneid_mod_4 == 0)
                    {
                        offsetC = BinarySearch2(curBlcCid, left, right, cidB);
                        left = offsetC;
                        curBlcMap[offsetC] |= mapC;
                    }
                }
                offsetC = __shfl_sync(0xffffffff, offsetC, 0, 4);

                int offsetC_val = offsetC * BSR_NNZ + laneid_mod_4 * 4;
                if (mapC)
                {
                    int startid = laneid < 16 ? 0 : 4;
                    curBlcVal[offsetC_val] += fragC[startid];
                    curBlcVal[offsetC_val + 1] += fragC[startid + 1];
                    curBlcVal[offsetC_val + 2] += fragC[startid + 2];
                    curBlcVal[offsetC_val + 3] += fragC[startid + 3];
                }
            }
        }
        else
        {
            int offsetA = i * BSR_NNZ;
            for (int j = startB + laneid; j < endB; j += WARP_SIZE)
            {
                MAT_IDX_TYPE cidB = BlcCidB[j];
                MAT_MAP_TYPE mapB = BlcMapB[j];

                MAT_MAP_TYPE mapC = bitMatrixMul(mapA, mapB);
                if (mapC)
                {
                    int offsetB = j * BSR_NNZ;

                    int strideA = __builtin_popcount(mapA);
                    int strideB = __builtin_popcount(mapB);

                    half temp_valC[BSR_NNZ] = {0};

                    for (int ii = 0; ii < BSR_M; ++ii)
                    {
                        for (int jj = 0; jj < BSR_N; ++jj)
                        {
                            half a = half_valA[offsetA + ii * BSR_N + jj];
                            if (mapA & (1 << (ii * BSR_N + jj)))
                            {
                                for (int kk = 0; kk < BSR_N; ++kk)
                                {
                                    half b = half_valB[offsetB + jj * BSR_N + kk];
                                    if (mapB & (1 << (jj * BSR_N + kk)))
                                    {
                                        temp_valC[ii * BSR_N + kk] += a * b;
                                    }
                                }
                            }
                        }
                    }

                    int offsetC = BinarySearch2(curBlcCid, left, right, cidB);
                    left = offsetC;
                    curBlcMap[offsetC] |= mapC;

                    for (int rc = 0; rc < BSR_NNZ; rc++)
                    {
                        if (getbit(mapC, rc))
                        {
                            curBlcVal[offsetC * BSR_NNZ + rc] += temp_valC[rc];
                        }
                    }
                }
            }
        }
    }
}

void bsr_spgemm(double *pre_time, double *sym1_time, double *sym2_time, double *num_time, bsrMAT *hmatA, bsrMAT *hmatB, bsrMAT *hmatC, int precision)
{
    bsrMAT dmatA, dmatB, dmatC;
    blcMat_cpy_H2D(&dmatA, hmatA);
    blcMat_cpy_H2D(&dmatB, hmatB);

    dmatC.blc_row = dmatA.blc_row;
    dmatC.blc_col = dmatB.blc_col;

    int blc_m = dmatA.blc_row;
    int blc_n = dmatB.blc_col;
    int blc_k = dmatA.blc_col;

    struct timeval t1, t2;

    MAT_PTR_TYPE *blcCub;
    cudaMalloc((void **)&blcCub, sizeof(MAT_PTR_TYPE) * blc_m);

    int *bin_offset;
    cudaMalloc((void **)&bin_offset, sizeof(int) * (BIN_NUM + 1));

    int *bin_size;
    cudaMalloc((void **)&bin_size, sizeof(int) * BIN_NUM);

    MAT_IDX_TYPE *bin_rowidx;
    cudaMalloc((void **)&bin_rowidx, sizeof(MAT_IDX_TYPE) * blc_m);
    int *max_num;
    cudaMalloc((void **)&max_num, sizeof(int));

    cudaMalloc((void **)&dmatC.blcPtr, sizeof(MAT_PTR_TYPE) * (blc_m + 1));

    int ThreadNum = WARP_SIZE * WARP_NUM_SPGM;
    int BlockNum = (blc_m + ThreadNum - 1) / ThreadNum;

    printf("preprocessing ...\n");
    for (int repeat = 0; repeat < SpGM_Repeat + SpGM_Warm; repeat++)
    {
        cudaMemset(bin_offset, 0, sizeof(int) * (BIN_NUM + 1));
        cudaMemset(bin_size, 0, sizeof(int) * BIN_NUM);

        // Preprocessing: compute Cub, set bin
        // ************************************
        gettimeofday(&t1, NULL);
        // compute the Cub and get the rownum of each bin
        compute_Cub_bin<<<BlockNum, ThreadNum>>>(dmatA.blcPtr, dmatA.blcIdx, dmatB.blcPtr, blcCub, blc_m, bin_offset);
        cudaDeviceSynchronize();

        // int *offset = (int *)malloc(sizeof(int) * (BIN_NUM + 1));
        // cudaMemcpy(offset, bin_offset, sizeof(int) * (BIN_NUM + 1), cudaMemcpyDeviceToHost);

        // for (int x = 0;  x < BIN_NUM; x ++)
        // {
        //     printf("%d ", offset[x]);
        // }
        // printf("\n");

        thrust::exclusive_scan(thrust::device, bin_offset, bin_offset + (BIN_NUM + 1), bin_offset, 0);

        set_bin<<<BlockNum, ThreadNum>>>(blc_m, blcCub, bin_rowidx, bin_offset, bin_size, max_num);
        cudaDeviceSynchronize();
        gettimeofday(&t2, NULL);
        // ************************************
        if (repeat >= SpGM_Warm)
            *pre_time += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    }
    *pre_time /= SpGM_Repeat;

    int max_len;
    cudaMemcpy(&max_len, max_num, sizeof(int), cudaMemcpyDeviceToHost);
    int *offset = (int *)malloc(sizeof(int) * (BIN_NUM + 1));
    cudaMemcpy(offset, bin_offset, sizeof(int) * (BIN_NUM + 1), cudaMemcpyDeviceToHost);

    printf("symbolic1 compute ...\n");
    for (int repeat = 0; repeat < SpGM_Repeat + SpGM_Warm; repeat++)
    {
        cudaMemset(dmatC.blcPtr, 0, sizeof(MAT_PTR_TYPE) * (blc_m + 1));
        // symbolic compute step1
        // ************************************
        gettimeofday(&t1, NULL);
        for (int i = BIN_NUM - 1; i >= 0; i--)
        {
            int row_num = offset[i + 1] - offset[i];
            ThreadNum = WARP_SIZE * WARP_NUM_SPGM;
            BlockNum = row_num;

            if (row_num)
                switch (i)
                {
                case 0:
                    symbolic_spgemm_step1<128><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                        dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                        dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                        dmatC.blcPtr, blc_m, blc_n, blc_k);
                    break;
                case 1:
                    symbolic_spgemm_step1<256><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                        dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                        dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                        dmatC.blcPtr, blc_m, blc_n, blc_k);
                    break;
                case 2:
                    symbolic_spgemm_step1<512><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                        dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                        dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                        dmatC.blcPtr, blc_m, blc_n, blc_k);
                    break;
                case 3:
                    symbolic_spgemm_step1<1024><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                         dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                         dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                         dmatC.blcPtr, blc_m, blc_n, blc_k);
                    break;
                case 4:
                    symbolic_spgemm_step1<2048><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                         dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                         dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                         dmatC.blcPtr, blc_m, blc_n, blc_k);
                    break;
                case 5:
                    symbolic_spgemm_step1<4096><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                         dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                         dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                         dmatC.blcPtr, blc_m, blc_n, blc_k);
                    break;
                case 6:
                    symbolic_spgemm_step1<8192><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                         dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                         dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                         dmatC.blcPtr, blc_m, blc_n, blc_k);
                    break;
                case 7:
                {
                    int over_num = 0;
                    int *d_over_num, *d_over_rid;
                    cudaMalloc((void **)&d_over_num, sizeof(int));
                    cudaMalloc((void **)&d_over_rid, sizeof(int) * row_num);
                    cudaMemset(d_over_num, 0, sizeof(int));
                    symbolic_spgemm_step1_large<8192><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                               d_over_num, d_over_rid,
                                                                               dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                               dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                               dmatC.blcPtr, blc_m, blc_n, blc_k);
                    cudaDeviceSynchronize();
                    cudaMemcpy(&over_num, d_over_num, sizeof(int), cudaMemcpyDeviceToHost);
                    // printf("case7 row_num = %d, over_num = %d, max_len = %d\n", row_num, over_num, max_len);

                    if (over_num)
                    {
                        int *hash_global;
                        cudaMalloc((void **)&hash_global, sizeof(int) * over_num * max_len);
                        cudaMemset(hash_global, -1, sizeof(int) * over_num * max_len);

                        BlockNum = over_num;
                        symbolic_spgemm_step1_gl<<<BlockNum, ThreadNum>>>(d_over_rid, hash_global, max_len,
                                                                          dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                          dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                          dmatC.blcPtr, blc_m, blc_n, blc_k);
                        cudaDeviceSynchronize();
                        cudaFree(hash_global);
                    }
                    cudaFree(d_over_num);
                    cudaFree(d_over_rid);
                }
                break;
                default:
                    break;
                }
        }
        cudaDeviceSynchronize();
        thrust::exclusive_scan(thrust::device, dmatC.blcPtr, dmatC.blcPtr + (blc_m + 1), dmatC.blcPtr, 0);
        gettimeofday(&t2, NULL);
        // ************************************
        if (repeat >= SpGM_Warm)
            *sym1_time += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    }
    *sym1_time /= SpGM_Repeat;

    int blc_num;
    cudaMemcpy(&blc_num, dmatC.blcPtr + blc_m, sizeof(MAT_PTR_TYPE), cudaMemcpyDeviceToHost);
    dmatC.blc_num = blc_num;
    hmatC->blc_num = blc_num;

    cudaMalloc((void **)&dmatC.blcIdx, sizeof(MAT_IDX_TYPE) * blc_num);

    printf("symbolic2 compute ...\n");
    for (int repeat = 0; repeat < SpGM_Repeat + SpGM_Warm; repeat++)
    {
        // symbolic compute step2
        // ************************************
        gettimeofday(&t1, NULL);
        for (int i = BIN_NUM - 1; i >= 0; i--)
        {
            int row_num = offset[i + 1] - offset[i];
            ThreadNum = WARP_SIZE * WARP_NUM_SPGM;
            BlockNum = row_num;

            if (row_num != 0)
                switch (i)
                {
                case 0:
                    symbolic_spgemm_step2<128><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                        dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                        dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                        dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                    break;
                case 1:
                    symbolic_spgemm_step2<256><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                        dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                        dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                        dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                    break;
                case 2:
                    symbolic_spgemm_step2<512><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                        dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                        dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                        dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                    break;
                case 3:
                    symbolic_spgemm_step2<1024><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                         dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                         dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                         dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                    break;
                case 4:
                    symbolic_spgemm_step2<2048><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                         dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                         dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                         dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                    break;
                case 5:
                    symbolic_spgemm_step2<4096><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                         dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                         dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                         dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                    break;
                case 6:
                    symbolic_spgemm_step2<8192><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                         dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                         dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                         dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                    break;
                case 7:
                {
                    int over_num = 0;
                    int *d_over_num, *d_over_rid;
                    cudaMalloc((void **)&d_over_num, sizeof(int));
                    cudaMalloc((void **)&d_over_rid, sizeof(int) * row_num);
                    cudaMemset(d_over_num, 0, sizeof(int));
                    symbolic_spgemm_step2_large<8192><<<BlockNum, ThreadNum>>>(bin_rowidx, bin_offset, i,
                                                                               d_over_num, d_over_rid,
                                                                               dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                               dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                               dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                    cudaDeviceSynchronize();
                    cudaMemcpy(&over_num, d_over_num, sizeof(int), cudaMemcpyDeviceToHost);
                    // printf("case7 row_num = %d, over_num = %d, max_len = %d\n", row_num, over_num, max_len);

                    if (over_num)
                    {
                        int *hash_global;
                        cudaMalloc((void **)&hash_global, sizeof(int) * over_num * max_len);
                        cudaMemset(hash_global, -1, sizeof(int) * over_num * max_len);

                        BlockNum = over_num;
                        symbolic_spgemm_step2_gl<<<BlockNum, ThreadNum>>>(d_over_rid, hash_global, max_len,
                                                                          dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap,
                                                                          dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap,
                                                                          dmatC.blcPtr, dmatC.blcIdx, blc_m, blc_n, blc_k);
                        cudaDeviceSynchronize();
                        cudaFree(hash_global);
                    }
                    cudaFree(d_over_num);
                    cudaFree(d_over_rid);
                }
                break;
                default:
                    break;
                }
        }
        cudaDeviceSynchronize();
        gettimeofday(&t2, NULL);
        // ************************************
        if (repeat >= SpGM_Warm)
            *sym2_time += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
    }
    *sym2_time /= SpGM_Repeat;

    MAT_PTR_TYPE blc_nnz = blc_num * BSR_NNZ;
    dmatC.nnz = blc_nnz;
    hmatC->nnz = blc_nnz;
    cudaMalloc((void **)&dmatC.blcMap, sizeof(MAT_MAP_TYPE) * blc_num);

    if (precision == 1)
    {
        cudaMalloc((void **)&dmatC.blcVal, sizeof(MAT_VAL_TYPE) * blc_nnz);
        // numeric compute double precision
        printf("numeric compute (double)...\n");
        BlockNum = (blc_m + WARP_NUM_SPGM - 1) / WARP_NUM_SPGM;
        int warmp_time = SpGM_Warm;
        int excution_time = SpGM_Repeat;
#ifdef POWER
        excution_time = 5000;
        warmp_time = 10;
#endif
        for (int repeat = 0; repeat < warmp_time; repeat++)
        {
            cudaMemset(dmatC.blcMap, 0, sizeof(MAT_MAP_TYPE) * blc_num);
            cudaMemset(dmatC.blcVal, 0, sizeof(MAT_VAL_TYPE) * blc_nnz);
            numeric_spgemm_hybrid<<<BlockNum, ThreadNum>>>(dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap, dmatA.blcVal,
                                                           dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap, dmatB.blcVal,
                                                           dmatC.blcPtr, dmatC.blcIdx, dmatC.blcMap, dmatC.blcVal,
                                                           blc_m, blc_n, blc_k);
            cudaDeviceSynchronize();
        }
#ifdef POWER
        time_log("../../power/SpGEMM/time");
#endif
        for (int repeat = 0; repeat < excution_time; repeat++)
        {
            cudaMemset(dmatC.blcMap, 0, sizeof(MAT_MAP_TYPE) * blc_num);
            cudaMemset(dmatC.blcVal, 0, sizeof(MAT_VAL_TYPE) * blc_nnz);
            // ************************************
            gettimeofday(&t1, NULL);
            numeric_spgemm_hybrid<<<BlockNum, ThreadNum>>>(dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap, dmatA.blcVal,
                                                           dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap, dmatB.blcVal,
                                                           dmatC.blcPtr, dmatC.blcIdx, dmatC.blcMap, dmatC.blcVal,
                                                           blc_m, blc_n, blc_k);
            cudaDeviceSynchronize();
            gettimeofday(&t2, NULL);
            // ************************************
            *num_time += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
        }
#ifdef POWER
        sleep(5);
        time_log("../../power/SpGEMM/time");
#endif
        *num_time /= SpGM_Repeat;

        hmatC->blcVal = (MAT_VAL_TYPE *)malloc(sizeof(MAT_VAL_TYPE) * blc_nnz);
        cudaMemcpy(hmatC->blcVal, dmatC.blcVal, sizeof(MAT_VAL_TYPE) * blc_nnz, cudaMemcpyDeviceToHost);

        cudaFree(dmatC.blcVal);
    }
    else if (precision == 2)
    {
        half *half_valA = (half *)malloc(sizeof(half) * hmatA->nnz);
        half *half_valB = (half *)malloc(sizeof(half) * hmatB->nnz);
        for (int i = 0; i < hmatA->nnz; i++)
            half_valA[i] = hmatA->blcVal[i];
        for (int i = 0; i < hmatB->nnz; i++)
            half_valB[i] = hmatB->blcVal[i];

        uint32_t *dhalf_valA, *dhalf_valB, *dhalf_valC;
        cudaMalloc((void **)&dhalf_valA, sizeof(uint32_t) * ((hmatA->nnz + 1) / 2));
        cudaMalloc((void **)&dhalf_valB, sizeof(uint32_t) * ((hmatB->nnz + 1) / 2));
        cudaMalloc((void **)&dhalf_valC, sizeof(uint32_t) * ((blc_nnz + 1) / 2));

        cudaMemcpy(dhalf_valA, half_valA, sizeof(uint32_t) * ((hmatA->nnz + 1) / 2), cudaMemcpyHostToDevice);
        cudaMemcpy(dhalf_valB, half_valB, sizeof(uint32_t) * ((hmatB->nnz + 1) / 2), cudaMemcpyHostToDevice);

        // numeric compute half precision
        printf("numeric compute (half)...\n");
        BlockNum = (blc_m + WARP_NUM_SPGM - 1) / WARP_NUM_SPGM;

        for (int repeat = 0; repeat < SpGM_Repeat + SpGM_Warm; repeat++)
        {
            cudaMemset(dhalf_valC, 0, sizeof(uint32_t) * ((blc_nnz + 1) / 2));
            cudaMemset(dmatC.blcMap, 0, sizeof(MAT_MAP_TYPE) * blc_num);
            // ************************************
            gettimeofday(&t1, NULL);
            numeric_spgemm_hybrid_f16<<<BlockNum, ThreadNum>>>(dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap, dhalf_valA,
                                                               dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap, dhalf_valB,
                                                               dmatC.blcPtr, dmatC.blcIdx, dmatC.blcMap, dhalf_valC,
                                                               blc_m, blc_n, blc_k);
            cudaDeviceSynchronize();
            gettimeofday(&t2, NULL);
            // ************************************
            if (repeat >= SpGM_Warm)
                *num_time += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
        }
        *num_time /= SpGM_Repeat;

        half *half_valC = (half *)malloc(sizeof(half) * blc_nnz);
        cudaMemcpy(half_valC, dhalf_valC, sizeof(half) * blc_nnz, cudaMemcpyDeviceToHost);

        hmatC->blcVal = (MAT_VAL_TYPE *)malloc(sizeof(MAT_VAL_TYPE) * blc_nnz);
        for (int i = 0; i < blc_nnz; i++)
        {
            hmatC->blcVal[i] = (double)half_valC[i];
        }
        // printf("compute over!\n");

        cudaFree(dhalf_valA);
        cudaFree(dhalf_valB);
        cudaFree(dhalf_valC);
        free(half_valA);
        free(half_valB);
        free(half_valC);
    }
    else
    {
        float *float_valA = (float *)malloc(sizeof(float) * hmatA->nnz);
        float *float_valB = (float *)malloc(sizeof(float) * hmatB->nnz);
        for (int i = 0; i < hmatA->nnz; i++)
            float_valA[i] = hmatA->blcVal[i];
        for (int i = 0; i < hmatB->nnz; i++)
            float_valB[i] = hmatB->blcVal[i];

        float *dfloat_valA, *dfloat_valB, *dfloat_valC;
        cudaMalloc((void **)&dfloat_valA, sizeof(float) * hmatA->nnz);
        cudaMalloc((void **)&dfloat_valB, sizeof(float) * hmatB->nnz);
        cudaMalloc((void **)&dfloat_valC, sizeof(float) * blc_nnz);

        cudaMemcpy(dfloat_valA, float_valA, sizeof(float) * hmatA->nnz, cudaMemcpyHostToDevice);
        cudaMemcpy(dfloat_valB, float_valB, sizeof(float) * hmatB->nnz, cudaMemcpyHostToDevice);

        // numeric compute float precision
        printf("numeric compute (float)...\n");
        BlockNum = (blc_m + WARP_NUM_SPGM - 1) / WARP_NUM_SPGM;

        for (int repeat = 0; repeat < SpGM_Repeat + SpGM_Warm; repeat++)
        {
            cudaMemset(dfloat_valC, 0, sizeof(float) * blc_nnz);
            cudaMemset(dmatC.blcMap, 0, sizeof(MAT_MAP_TYPE) * blc_num);
            // ************************************
            gettimeofday(&t1, NULL);
            numeric_spgemm_hybrid_tf32<<<BlockNum, ThreadNum>>>(dmatA.blcPtr, dmatA.blcIdx, dmatA.blcMap, dfloat_valA,
                                                                dmatB.blcPtr, dmatB.blcIdx, dmatB.blcMap, dfloat_valB,
                                                                dmatC.blcPtr, dmatC.blcIdx, dmatC.blcMap, dfloat_valC,
                                                                blc_m, blc_n, blc_k);
            cudaDeviceSynchronize();
            gettimeofday(&t2, NULL);
            // ************************************
            if (repeat >= SpGM_Warm)
                *num_time += (t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0;
        }
        *num_time /= SpGM_Repeat;

        float *float_valC = (float *)malloc(sizeof(float) * blc_nnz);
        cudaMemcpy(float_valC, dfloat_valC, sizeof(float) * blc_nnz, cudaMemcpyDeviceToHost);

        hmatC->blcVal = (MAT_VAL_TYPE *)malloc(sizeof(MAT_VAL_TYPE) * blc_nnz);
        for (int i = 0; i < blc_nnz; i++)
        {
            hmatC->blcVal[i] = (double)float_valC[i];
        }
        // printf("compute over!\n");

        cudaFree(dfloat_valA);
        cudaFree(dfloat_valB);
        cudaFree(dfloat_valC);
        free(float_valA);
        free(float_valB);
        free(float_valC);
    }
    printf("preprocess time %.2lf ms\n", *pre_time);
    printf("symblic1   time %.2lf ms\n", *sym1_time);
    printf("symblic2   time %.2lf ms\n", *sym2_time);
    printf("numeric    time %.2lf ms\n", *num_time);
    hmatC->blcPtr = (MAT_PTR_TYPE *)malloc(sizeof(MAT_PTR_TYPE) * (blc_m + 1));
    cudaMemcpy(hmatC->blcPtr, dmatC.blcPtr, sizeof(MAT_PTR_TYPE) * (blc_m + 1), cudaMemcpyDeviceToHost);
    hmatC->blcIdx = (MAT_IDX_TYPE *)malloc(sizeof(MAT_IDX_TYPE) * blc_num);
    cudaMemcpy(hmatC->blcIdx, dmatC.blcIdx, sizeof(MAT_IDX_TYPE) * blc_num, cudaMemcpyDeviceToHost);

    hmatC->blcPtr = (MAT_PTR_TYPE *)malloc(sizeof(MAT_PTR_TYPE) * (blc_m + 1));
    cudaMemcpy(hmatC->blcPtr, dmatC.blcPtr, sizeof(MAT_PTR_TYPE) * (blc_m + 1), cudaMemcpyDeviceToHost);
    hmatC->blcMap = (MAT_MAP_TYPE *)malloc(sizeof(MAT_MAP_TYPE) * blc_num);
    cudaMemcpy(hmatC->blcMap, dmatC.blcMap, sizeof(MAT_MAP_TYPE) * blc_num, cudaMemcpyDeviceToHost);

    release_device_bsrMAT(dmatA);
    release_device_bsrMAT(dmatB);
    cudaFree(dmatC.blcPtr);
    cudaFree(dmatC.blcIdx);
    cudaFree(dmatC.blcMap);
    cudaFree(blcCub);
    cudaFree(bin_offset);
    cudaFree(bin_size);
    cudaFree(bin_rowidx);
    free(offset);
}

void calculate_errors(const double *result, const double *accurate, size_t n, char *kernelname, char *filename1)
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
    printf("Maximum Absolute Error: %.17g\n", max_error);
    printf("Average Relative Error: %.17g\n", avg_relative_error);
    FILE *fout;
    fout = fopen("data/error_spgemm.csv", "a");
    fprintf(fout, "%s, %s, %.17g,%.17g\n", filename1, kernelname, max_error, avg_relative_error);
    fclose(fout);
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        printf("Run the code by './test_sparse matrixA.mtx(cbd) ischeck'.\n");
        return 0;
    }
    char *filename1;
    filename1 = argv[1];
    int ischeck = atoi(argv[2]);

    csrMAT csr_matA, csr_matB;
    printf("read matrix ... ");
    readMatrix(&csr_matA, filename1);

    csr_matB.row = csr_matA.col;
    csr_matB.col = csr_matA.row;
    csr_matB.nnz = csr_matA.nnz;
    csr_matB.RowPtr = (MAT_PTR_TYPE *)malloc(sizeof(MAT_PTR_TYPE) * (csr_matB.row + 1));
    csr_matB.ColIdx = (MAT_IDX_TYPE *)malloc(sizeof(MAT_IDX_TYPE) * csr_matB.nnz);
    csr_matB.Value = (MAT_VAL_TYPE *)malloc(sizeof(MAT_VAL_TYPE) * csr_matB.nnz);
    matrix_transposition(csr_matA.row, csr_matA.col, csr_matA.nnz, csr_matA.RowPtr, csr_matA.ColIdx, csr_matA.Value, csr_matB.ColIdx, csr_matB.RowPtr, csr_matB.Value);

    // csr_matB = csr_matA;
    printf("over!\n");

    long long int nnzCub = compute_nnzCub(csr_matA.nnz, csr_matA.ColIdx, csr_matB.RowPtr);
    double flops = 2 * nnzCub;
    printf("flops = %lf\n", flops);

    // cudaSetDevice(0);

    bsrMAT bsr_matA, bsr_matB, bsr_matC;
    printf("convert ... ");
    CSR2BSR(&csr_matA, &bsr_matA);
    CSR2BSR(&csr_matB, &bsr_matB);
    // bsr_matB = bsr_matA;
    printf("over !\n");

    bsr_matC.row = bsr_matA.row;
    bsr_matC.col = bsr_matB.col;
    bsr_matC.blc_row = bsr_matA.blc_row;
    bsr_matC.blc_col = bsr_matB.blc_col;

    long long data_mbsr_A = bsr_matA.row * sizeof(MAT_PTR_TYPE) + bsr_matA.blc_num * (sizeof(MAT_IDX_TYPE) + sizeof(MAT_MAP_TYPE) + sizeof(MAT_VAL_TYPE) * 4 * 4);
    long long data_mbsr_B = bsr_matB.row * sizeof(MAT_PTR_TYPE) + bsr_matB.blc_num * (sizeof(MAT_IDX_TYPE) + sizeof(MAT_MAP_TYPE) + sizeof(MAT_VAL_TYPE) * 4 * 4);

    long long data_csr_A = csr_matA.row * sizeof(MAT_PTR_TYPE) + csr_matA.nnz * (sizeof(MAT_IDX_TYPE) + sizeof(MAT_VAL_TYPE));
    long long data_csr_B = csr_matB.row * sizeof(MAT_PTR_TYPE) + csr_matB.nnz * (sizeof(MAT_IDX_TYPE) + sizeof(MAT_VAL_TYPE));

    // record tensor core ratio
    //  int tc_num = 0, cc_num = 0;
    //  int num_sum = 0;
    //  int num_rec[17] = {0};
    //  for (int i = 0; i < bsr_matA.blc_row; i ++)
    //  {
    //      for (int j = bsr_matA.blcPtr[i]; j < bsr_matA.blcPtr[i + 1]; j ++)
    //      {
    //          int colA = bsr_matA.blcIdx[j];
    //          MAT_MAP_TYPE mapA = bsr_matA.blcMap[j];
    //          int countA = __builtin_popcount(mapA);
    //          // for (int k = bsr_matB.blcPtr[colA]; k < bsr_matB.blcPtr[colA + 1]; k ++)
    //          // {
    //          //     MAT_MAP_TYPE mapB = bsr_matB.blcMap[k];
    //          //     int count = __builtin_popcount(bitMatrixMul(mapA, mapB));
    //          //     // if (count != 0 && countA >= 10) tc_num ++;
    //          //     // if (count != 0 && countA < 10)  cc_num ++;

    //             num_rec[countA] ++;
    //             num_sum ++;
    //         // }
    //     }
    // }

    // printf("tc_num = %d, cc_num = %d\n", tc_num, cc_num);
    // FILE* fp_num;
    // fp_num = fopen("tc_cc_record.csv", "a");
    // // fprintf(fp_num, "%s,%d,%d\n", filename1, tc_num, cc_num);
    // fprintf(fp_num, "%s,%d,", filename1, num_sum);
    // for (int i = 0 ; i < 17; i ++)
    // {
    //     fprintf(fp_num, "%d,", num_rec[i]);
    // }
    // fprintf(fp_num, "\n");
    // fclose(fp_num);

    printf("cuSPARSE computing ...\n");
    csrMAT cu_matC;
    cu_matC.row = csr_matA.row;
    cu_matC.col = csr_matB.col;
    // int precision = 1; // 1: double, 2: half, 3: float
    double time_cu_1 = 0;
    unsigned long long Cnnz_cu_1;
    int Cnnz_cu_2;

    double pre_time_1 = 0, sym1_time_1 = 0, sym2_time_1 = 0, num_time_1 = 0, total_time_1 = 0;
    // bsr_spgemm(&pre_time_1, &sym1_time_1, &sym2_time_1, &num_time_1, &bsr_matA, &bsr_matB, &bsr_matC, 1);

    // cusparse_spgemm(&time_cu_1, csr_matA.row, csr_matA.col, csr_matA.nnz, csr_matA.RowPtr, csr_matA.ColIdx, csr_matA.Value,
    //     csr_matB.row, csr_matB.col, csr_matB.nnz, csr_matB.RowPtr, csr_matB.ColIdx, csr_matB.Value,
    //     cu_matC.row, cu_matC.col, &cu_matC.nnz, &cu_matC.RowPtr, &cu_matC.ColIdx, &cu_matC.Value);

    // unsigned long long tmp_nnzC, tmp_nnzCub;
    // double compression_rate, time_segmerge, gflops_segmerge;

#ifdef SPGEMM_CUSPARSE
    spgemm_cusparse(csr_matA.row, csr_matA.col, csr_matA.nnz, csr_matA.RowPtr, csr_matA.ColIdx, csr_matA.Value,
                    csr_matB.row, csr_matB.col, csr_matB.nnz, csr_matB.RowPtr, csr_matB.ColIdx, csr_matB.Value,
                    cu_matC.row, cu_matC.col, &Cnnz_cu_1, &cu_matC.RowPtr, &cu_matC.ColIdx, &cu_matC.Value, &time_cu_1);
#else
    bsr_spgemm(&pre_time_1, &sym1_time_1, &sym2_time_1, &num_time_1, &bsr_matA, &bsr_matB, &bsr_matC, 1);
    total_time_1 = pre_time_1 + sym1_time_1 + sym2_time_1 + num_time_1;
#endif

    long long data_csr_C = cu_matC.row * sizeof(MAT_PTR_TYPE) + Cnnz_cu_1 * (sizeof(MAT_IDX_TYPE) + sizeof(MAT_VAL_TYPE));
    long long data_mbsr_C = bsr_matC.row * sizeof(MAT_PTR_TYPE) + bsr_matC.blc_num * (sizeof(MAT_IDX_TYPE) + sizeof(MAT_MAP_TYPE) + sizeof(MAT_VAL_TYPE) * 4 * 4);

    long long data_mbsr = data_mbsr_A + data_mbsr_B + data_mbsr_C;
    long long data_csr = data_csr_A + data_csr_B + data_csr_C;

    printf("data_csr = %lld, data_mbsr = %lld\n", data_csr, data_mbsr);
    double Gflops_cu_1 = (1e-6 * flops) / time_cu_1;
    double Gflops_us_1 = (1e-6 * flops) / total_time_1;
#ifdef SPGEMM_CUSPARSE
    printf("cusparse nnz = %lld\n", Cnnz_cu_1);
    printf("cuSPARSE(double): %.2lf ms, %.2lf Gflops\n\n", time_cu_1, Gflops_cu_1);
#else
    printf("usspgemm nnz = %d, blocknum = %d,%d\n", bsr_matC.nnz, bsr_matC.blc_num, bsr_matC.blc_num * 4 * 4);
    printf("usSpGEMM(double): %.2lf ms, %.2lf Gflops\n\n", total_time_1, Gflops_us_1);
#endif

    char *kernelname = "baseline";
    FILE *fp;
    fp = fopen("data/perf_spgemm.csv", "a");
#ifdef TC
    kernelname = "tc";
    fprintf(fp, "%s,%d,%d,%d,%s,%lf,%lf\n", filename1, csr_matA.row, csr_matA.col, csr_matA.nnz, kernelname, total_time_1, Gflops_us_1);
#elif defined(CC)
    kernelname = "cc";
    fprintf(fp, "%s,%d,%d,%d,%s,%lf,%lf\n", filename1, csr_matA.row, csr_matA.col, csr_matA.nnz, kernelname, total_time_1, Gflops_us_1);
#elif defined(SPGEMM_CUSPARSE)
    kernelname = "baseline";
    fprintf(fp, "%s,%d,%d,%d,%s,%lf,%lf\n", filename1, csr_matA.row, csr_matA.col, csr_matA.nnz, kernelname, time_cu_1, Gflops_cu_1);
#elif defined(CCE)
    kernelname = "cce";
    fprintf(fp, "%s,%d,%d,%d,%s,%lf,%lf\n", filename1, csr_matA.row, csr_matA.col, csr_matA.nnz, kernelname, total_time_1, Gflops_us_1);
#endif
    // fprintf(fp, "%s,%d,%d,%d,%d,%d,%d,%s,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf\n", filename1, csr_matA.row, csr_matA.col, csr_matA.nnz, bsr_matA.blc_num, bsr_matA.nnz, Cnnz_cu_1, kernelname, time_cu_1, Gflops_cu_1, pre_time_1, sym1_time_1, sym2_time_1, num_time_1, total_time_1, Gflops_us_1);
    fclose(fp);
    if (ischeck)
    {
        csrMAT ref_csr_matC;
        bsrMAT ref_bsr_matC;

        ref_csr_matC.row = csr_matA.row;
        ref_csr_matC.col = csr_matB.col;

        ref_spgemm(&csr_matA, &csr_matB, &ref_csr_matC);
        printf("ref_csr_matC nnz = %d\n", ref_csr_matC.nnz);
        CSR2BSR(&ref_csr_matC, &ref_bsr_matC);
        int i;

#ifdef SPGEMM_CUSPARSE
#ifdef PRECISION
        calculate_errors(cu_matC.Value, ref_csr_matC.Value, ref_csr_matC.nnz, kernelname, filename1);
#endif
        printf("Checking cusparse_spgemm ... \n");
        if (Cnnz_cu_1 != ref_csr_matC.nnz)
            printf("cusparse nnz error! %d %d\n", Cnnz_cu_1, ref_csr_matC.nnz);

        int cuflag = 0;
        for (i = 0; i < ref_csr_matC.nnz; i++)
        {
            if (fabs(ref_csr_matC.Value[i] - cu_matC.Value[i]) > 1e-5)
            {
                cuflag++;
            }

            if (cuflag)
            {
                printf("i = %d, cusparse %lf, cpu %lf\n", i, cu_matC.Value[i], ref_csr_matC.Value[i]);
                break;
            }
        }
        if (i == ref_csr_matC.nnz)
            printf("cuSPARSE Val correct!\n");

#else

        printf("Checking amgt_spgemm ... \n");
        for (i = 0; i < ref_bsr_matC.blc_row + 1; i++)
        {
            if (ref_bsr_matC.blcPtr[i] != bsr_matC.blcPtr[i])
            {
                printf("\nPtr error at row %d! ref = %d, cuda = %d\n", i, ref_bsr_matC.blcPtr[i], bsr_matC.blcPtr[i]);
                break;
            }
        }
        if (i == ref_bsr_matC.blc_row + 1)
            printf("Ptr correct! ");

        for (i = 0; i < ref_bsr_matC.blc_num; i++)
        {
            if (ref_bsr_matC.blcIdx[i] != bsr_matC.blcIdx[i])
            {
                printf("\nIdx error at %d! ref = %d, cuda = %d\n", i, ref_bsr_matC.blcIdx[i], bsr_matC.blcIdx[i]);
                break;
            }
        }
        if (i == ref_bsr_matC.blc_num)
            printf("Idx correct! ");

        for (i = 0; i < ref_bsr_matC.blc_num; i++)
        {
            if (ref_bsr_matC.blcMap[i] != bsr_matC.blcMap[i])
            {
                printf("\nMap error at %d! ref = %d, cuda = %d\n", i, ref_bsr_matC.blcMap[i], bsr_matC.blcMap[i]);
                break;
            }
        }
        if (i == ref_bsr_matC.blc_num)
            printf("Map correct! ");

        for (i = 0; i < ref_bsr_matC.blc_row; i++)
        {
            int flag = 0;
            for (int j = ref_bsr_matC.blcPtr[i]; j < ref_bsr_matC.blcPtr[i + 1]; j++)
            {
                flag = 0;
                for (int k = 0; k < BSR_NNZ; k++)
                {
                    if (fabs(ref_bsr_matC.blcVal[j * BSR_NNZ + k] - bsr_matC.blcVal[j * BSR_NNZ + k]) > 1e-1)
                    {
                        flag++;
                    }
                }
                if (flag)
                {
                    printf("\nVal error at row %d, idx %d\n", i, j);
                    printf("ptr %d, ptr+1 %d\n", ref_bsr_matC.blcPtr[i], ref_bsr_matC.blcPtr[i + 1]);
                    print_bitmap(ref_bsr_matC.blcMap[j]);
                    print_bitmap(bsr_matC.blcMap[j]);
                    print_bsrval(ref_bsr_matC.blcVal + j * BSR_NNZ);
                    print_bsrval(bsr_matC.blcVal + j * BSR_NNZ);
                    break;
                }
            }
            if (flag)
                break;
        }
        if (i == ref_bsr_matC.blc_row)
            printf("Val correct!\n");
#ifdef PRECISION
        calculate_errors(bsr_matC.blcVal, ref_bsr_matC.blcVal, ref_bsr_matC.nnz, kernelname, filename1);
#endif
        printf("len = %d\n", ref_bsr_matC.nnz);
#endif
        release_host_bsrMAT(ref_bsr_matC);
        release_host_csrMAT(ref_csr_matC);

    }

    release_host_bsrMAT(bsr_matA);
#ifndef SPGEMM_CUSPARSE
    release_host_bsrMAT(bsr_matC);
#endif
    release_host_csrMAT(csr_matA);
    release_host_csrMAT(cu_matC);

    return 0;
}