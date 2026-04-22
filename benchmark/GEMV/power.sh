#!/bin/bash
make clean
echo "GEMV compile"
make power
echo "GEMV run"
./gemv_power 11008 16
