#!/bin/bash
cd build
make clean
make power
cd ..

cd gunrock/build
make clean
make bfs_power
cd ../..

./gunrock/build/bin/bfs_power -m ../../input/bfs/SNAP/com-Orkut/com-Orkut.mtx -n 1 -t 0 -f 0 -d 0
./build/bin/bfs_tc_power -m ../../input/bfs/SNAP/com-Orkut/com-Orkut.mtx -v 0 -d 0 -n 1
./build/bin/bfs_cc_power -m ../../input/bfs/SNAP/com-Orkut/com-Orkut.mtx -v 0 -d 0 -n 1
./build/bin/bfs_cce_power -m ../../input/bfs/SNAP/com-Orkut/com-Orkut.mtx -v 0 -d 0 -n 1