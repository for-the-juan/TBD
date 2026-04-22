#!/bin/bash

input="/home/weifeng/zenghongwei/benchmark/berrybees-master/scripts/cubie_5.csv"

{
  read
  i=0
  while IFS=',' read -r mid group name rows cols nonzeros
  do
    echo "$mid $group $name $rows $cols $nonzeros"
    echo "~/matrix/$group/$name/$name.mtx"
    ./build/bin/bfs -m /home/weifeng/MM/$group/$name/$name.mtx -n 64
    i=`expr $i + 1`
  done 
} < "$input" 
 