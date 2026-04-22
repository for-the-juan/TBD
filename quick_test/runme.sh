#!/bin/bash

# argument check
if [ -z "$1" ]; then
  echo "Error: missing GPU architecture argument."
  echo "Usage: sh runme.sh [Ampere|Hopper|Blackwell]"
  exit 1
fi

case "$1" in
  Ampere|Hopper|Blackwell)
    # valid argument, continue
    ;;
  *)
    echo "Error: invalid GPU architecture '$1'."
    echo "Usage: sh runme.sh [Ampere|Hopper|Blackwell]"
    exit 1
    ;;
esac

start=$(date +"%Y-%m-%d %H:%M:%S")
echo "Total test start time: $start"

sh compile_test.sh
sh run_perf.sh "$1"
sh run_error.sh
sh run_power.sh

end=$(date +"%Y-%m-%d %H:%M:%S")
echo "Total test end time:   $end"


# start=$(date +"%Y-%m-%d %H:%M:%S")
# echo "Quick test start time: $start"

# sh compile_test.sh
# sh run_perf.sh Ampere
# sh run_error.sh
# sh run_power.sh

# end=$(date +"%Y-%m-%d %H:%M:%S")
# echo "Quick test start time: $end"