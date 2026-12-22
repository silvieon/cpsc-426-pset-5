#!/bin/bash
# Session 2: 2 nodes x 2 H100 (Lambda us-south-2), MPI over eno1 (TCP)
cd ~/cpsc-426-pset-5/lab5
export MASTER_ADDR=172.27.124.29  # hostnames do not resolve between Lambda nodes
OUT=results/2node
MPI="--hostfile hosts --mca btl_tcp_if_include eno1 --mca oob_tcp_if_include eno1"
R="mpirun -np 4 $MPI"
SIZES=1,16,256,4096,65536,262144,1048576,4194304,6553600,16777216,33554432
B="./scripts/penny_run.sh ./build-nccl/penny_bench --sizes $SIZES"
ctr() { for h in localhost 172.27.124.128; do ssh $h "cd /sys/class/infiniband/mlx5_0/ports/1/counters && echo \$(hostname) xmit=\$(cat port_xmit_data) rcv=\$(cat port_rcv_data)"; done; }
echo "=== training" 
for c in nccl nccl-hook penny; do
  timeout 1200 ./scripts/run_train.sh 4 $MPI -- --comm $c --steps 200 --log $OUT/$c.log > $OUT/train-$c.out 2>&1; echo "$c rc=$?"
done
echo "=== sweep"
{
for ch in 1 2 4 8 16; do
  echo "### ring ch=$ch";  echo "# counters before"; ctr; timeout 900 $R $B --channels $ch 2>&1 | grep ^BENCH; echo "# counters after"; ctr
  echo "### algo1 ch=$ch"; timeout 900 $R $B --channels $ch --algo 1 2>&1 | grep ^BENCH
  echo "### ring map-by-node ch=$ch"; timeout 900 $R --map-by node $B --channels $ch 2>&1 | grep ^BENCH
  echo "### ncclm ch=$ch"; timeout 900 $R $B --channels $ch --impl nccl --nccl match 2>&1 | grep ^BENCH
done
echo "### mpi";  timeout 900 $R $B --impl mpi 2>&1 | grep ^BENCH
echo "### nccl"; timeout 900 $R $B --impl nccl 2>&1 | grep ^BENCH
} > $OUT/bench.txt
echo "=== integrity (cross-node)"
for ty in float32 float64 int32 int64; do for algo in 0 1; do for p in 0 1; do for ch in 1 3; do for m in "" "--map-by node"; do
  tag="type=$ty algo=$algo p2p_disable=$p ch=$ch ${m:-default}"
  out=$(timeout 180 $R $m -x PENNY_P2P_DISABLE=$p ./scripts/penny_run.sh ./build/penny_bench --type $ty --algo $algo --channels $ch --sizes 1,3,7,127,1001,65537,1000003 --iters 2 --warmup 1 2>&1); rc=$?
  if [[ $rc -eq 0 ]] && grep -q "BENCH PASS" <<<"$out" && ! grep -q check=BAD <<<"$out"; then echo "OK   $tag"; else echo "FAIL $tag rc=$rc"; echo "$out" | grep -v LOG_CAT | tail -6; fi
done; done; done; done; done > $OUT/integrity.txt
echo SESSION2 DONE
