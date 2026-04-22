#!/bin/bash
make clean 
make power
./pic_baseline_power 1048576
./pic_tc_power 1048576
./pic_cc_power 1048576