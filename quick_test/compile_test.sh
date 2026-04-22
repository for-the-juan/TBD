#!/bin/bash
set -e

# define color
GREEN="\033[0;32m"
RED="\033[0;31m"
NC="\033[0m"  # No Color
cd ..


# ===== 1-SpMV =====
echo "****   SpMV Compile  ****"
cd benchmark/SpMV
make clean
make perf
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Make SpMV fail! stop. ${NC}"
    exit 1
else
    echo -e "${GREEN}✅ Make SpMV succeed! ${NC}"
fi
echo " "

# ===== 2-Reduction =====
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

# ===== 3-Scan =====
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

# ===== 4-FFT =====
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