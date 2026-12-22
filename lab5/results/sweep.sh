#!/bin/bash
# Part 3 single-node sweep: 2x RTX A6000 (PCIe), one node
cd ~/cpsc-426-pset-5/lab5
OUT=results/1node
SIZES=1,16,256,4096,65536,262144,1048576,4194304,6553600,16777216,33554432
B="./scripts/penny_run.sh ./build-nccl/penny_bench --sizes $SIZES"
run() { name=$1; shift; echo "### $name: $*" ; timeout 900 mpirun -np 2 "$@" 2>&1 | grep -E "^BENCH"; }
{
for ch in 1 2 4 8 16; do
  run ring   $B --channels $ch
  run algo1  $B --channels $ch --algo 1
  run ncclm  $B --channels $ch --impl nccl --nccl match
done
run mpi   $B --impl mpi
run nccl  $B --impl nccl
} > $OUT/bench.txt
for c in nccl nccl-hook penny; do
  timeout 1200 ./scripts/run_train.sh 2 --comm $c --steps 200 --log $OUT/$c.log > $OUT/train-$c.out 2>&1
done
echo SWEEP DONE > $OUT/DONE
