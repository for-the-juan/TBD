#!/bin/bash
make clean
make error -j
./pic_baseline_error 65536
./pic_tc_error 65536
./pic_cc_error 65536