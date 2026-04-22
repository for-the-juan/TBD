#!/bin/bash
set -e

# define color
GREEN="\033[0;32m"
RED="\033[0;31m"
NC="\033[0m"  # No Color

# ===== 1-GEMV =====
echo "****   GEMV Compile  ****"
cd benchmark/GEMV
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make GEMV fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make GEMV succeed! ${NC}"
fi
echo " "

# ===== 2-GEMM =====
echo "****   GEMM Compile  ****"
cd ../../benchmark/GEMM
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make GEMM fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make GEMM succeed! ${NC}"
fi
echo " "

# ===== 3-SpMV =====
echo "****   SpMV Compile  ****"
cd ../../benchmark/SpMV
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make SpMV fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make SpMV succeed! ${NC}"
fi
echo " "

# ===== 4-SpGEMM =====
echo "****   SpGEMM Compile  ****"
cd ../../benchmark/SpGEMM
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make SpGEMM fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make SpGEMM succeed! ${NC}"
fi
echo " "

# ===== 5-FFT =====
echo "****   FFT Compile  ****"
cd ../../benchmark/FFT
rm -rf fftw3
mkdir fftw3
cd fftw-3.3.10
make distclean || true
PREFIX=$(cd .. && pwd)/fftw3
chmod +x configure
./configure --prefix=$PREFIX --enable-shared
make -j$(nproc)
make install
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ install fftw3 fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ install fftw3 succeed! ${NC}"
fi
echo " "

cd ..
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make FFT fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make FFT succeed! ${NC}"
fi
echo " "

# ===== 6-Stencil =====
echo "****   Stencil Compile  ****"
cd ../../benchmark/Stencil
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make Stencil fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make Stencil succeed! ${NC}"
fi
echo " "

# ===== 7-Reduction =====
echo "****   Reduction Compile  ****"
cd ../../benchmark/Reduction
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make Reduction fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make Reduction succeed! ${NC}"
fi
echo " "

# ===== 8-Scan =====
echo "****   Scan Compile  ****"
cd ../../benchmark/Scan
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make Scan fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make Scan succeed! ${NC}"
fi
echo " "

# ===== 9-BFS =====
echo "****   BFS Compile  ****"
cd ../../benchmark/BFS/build
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make BFS fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make BFS succeed! ${NC}"
fi
cd ../gunrock/
rm -rf build
rm -rf externals/*-subbuild
mkdir build && cd build
cmake ..
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Cmake BFS-baseline fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Cmake BFS-baseline succeed! ${NC}"
fi
make clean
make bfs_perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make BFS-baseline fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make BFS-baseline succeed! ${NC}"
fi
cd ../..
echo " "

# ===== 10-PiC =====
echo "****   PiC Compile  ****"
cd ../../benchmark/PiC
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make PiC fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make PiC succeed! ${NC}"
fi
echo " "

# ===== Monitor =====
echo "****   Monitor Compile  ****"
cd ../../power
make clean
make
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make Monitor fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make Monitor succeed! ${NC}"
fi
echo " "

cd ..