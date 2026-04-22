#!/bin/bash

# clean all performance data file

if [ "$1" = "perf" ]; then
    echo "Clean all performance data files..."
    cd benchmark/GEMV/
    rm -rf data/perf_*

    cd ../GEMM
    rm -rf data/perf_*

    cd ../SpMV
    rm -rf data/perf_*

    cd ../SpGEMM
    rm -rf data/perf_*

    cd ../FFT
    rm -rf data/perf_*

    cd ../Stencil
    rm -rf data/perf_*

    cd ../Reduction
    rm -rf data/perf_*

    cd ../Scan
    rm -rf data/perf_*

    cd ../BFS
    rm -rf data/perf_*

    cd ../PiC
    rm -rf data/perf_*

    cd ../..
    
elif [ "$1" = "power" ]; then
    echo "Clean all power data files..."
    cd power/
    rm -rf GEMV/*
    rm -rf GEMM/*
    rm -rf SpMV/*
    rm -rf SpGEMM/*
    rm -rf FFT/*
    rm -rf Stencil/*
    rm -rf Reduction/*
    rm -rf Scan/*
    rm -rf BFS/*
    rm -rf PiC/*
    cd ../

elif [ "$1" = "error" ]; then
    echo "Clean all numerical accuracy data files..."
    cd benchmark/GEMV/
    rm -rf data/error_*

    cd ../GEMM
    rm -rf data/error_*

    cd ../SpMV
    rm -rf data/error_*

    cd ../SpGEMM
    rm -rf data/error_*

    cd ../FFT
    rm -rf data/error_*

    cd ../Stencil
    rm -rf data/error_*

    cd ../Reduction
    rm -rf data/error_*

    cd ../Scan
    rm -rf data/error_*

    cd ../PiC
    rm -rf data/error_*

    cd ../..

elif [ "$1" = "figure" ]; then
    echo "Clean all figures."
    rm -rf script/*.pdf
    rm -rf script/*.csv
    rm -rf quick_test/*.pdf
    rm -rf quick_test/*.csv

elif [ "$1" = "executable" ]; then
    echo "Clean all executable files......"
    cd benchmark/GEMV/
    make clean

    cd ../GEMM
    make clean

    cd ../SpMV
    make clean

    cd ../SpGEMM
    make clean

    cd ../FFT
    make clean

    cd ../Stencil
    make clean

    cd ../Reduction
    make clean

    cd ../Scan
    make clean

    cd ../BFS/build
    make clean
    cd ../gunrock
    rm -rf build
    rm -rf external/*-subbuild

    cd ../../PiC
    make clean

else
    echo "Usage: sh $0 {perf|power|error|figure|executable}"
fi