# #!/bin/bash

cd build
make clean
make perf
cd ..

cd gunrock/build
make clean
make bfs_perf
cd ../..

input="data/cubie_5.csv"
{
  read
  i=0
  while IFS=',' read -r mid group name rows cols nonzeros
  do
    echo "$mid $group $name $rows $cols $nonzeros"
    ./gunrock/build/bin/bfs_perf -m ../../input/bfs/$group/$name/$name.mtx -n 1 -t 0 -f 0 -d 0
    ./build/bin/bfs_tc_perf -m ../../input/bfs/$group/$name/$name.mtx -v 0 -d 0 -n 64
    ./build/bin/bfs_cc_perf -m ../../input/bfs/$group/$name/$name.mtx -v 0 -d 0 -n 64
    ./build/bin/bfs_cce_perf -m ../../input/bfs/$group/$name/$name.mtx -v 0 -d 0 -n 64
    i=`expr $i + 1`

  done 
} < "$input"
 