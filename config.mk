# ==== Base configuration ====

# CUDA_PATH: Path to your CUDA installation.
# Example: /usr/local/cuda  /usr/local/cuda-12.8  /data/cuda-11.8...
CUDA_PATH := /usr/local/cuda

# NVCC: CUDA compiler path (automatically derived from CUDA_PATH).
NVCC := $(CUDA_PATH)/bin/nvcc

# BASE_NVCC_FLAGS:
# Select GPU architecture.
#   - Ampere:    arch=compute_80,code=sm_80
#   - Hopper:    arch=compute_90,code=sm_90
#   - Blackwell: arch=compute_100,code=sm_100
#
# Note:
#   Choose the arch that matches your GPU generation.
BASE_NVCC_FLAGS := -gencode arch=compute_80,code=sm_80

# GPU_INDEX:
# Physical GPU index used by the program.
# 0 means use the first GPU, 1 means second GPU, and so on.
GPU_INDEX := 0


