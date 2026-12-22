#!/bin/bash
# Data-integrity matrix (correctness only: 3-4 ranks share 2 GPUs, timings meaningless)
cd ~/cpsc-426-pset-5/lab5
SIZES=1,2,3,7,127,1001,65537,1000003
for np in 2 3 4; do for ty in float32 float64 int32 int64; do for algo in 0 1; do for p in 0 1; do for ch in 1 3 16; do
  tag="np=$np type=$ty algo=$algo p2p_disable=$p ch=$ch"
  out=$(timeout 180 mpirun -np $np --oversubscribe -x PENNY_P2P_DISABLE=$p ./scripts/penny_run.sh ./build/penny_bench \
        --type $ty --algo $algo --channels $ch --sizes $SIZES --iters 2 --warmup 1 2>&1)
  rc=$?
  if [[ $rc -eq 0 ]] && grep -q "BENCH PASS" <<<"$out" && ! grep -q "check=BAD" <<<"$out"; then echo "OK   $tag"
  else echo "FAIL $tag rc=$rc"; echo "$out" | grep -v LOG_CAT | tail -8 | sed "s/^/     /"; fi
done; done; done; done; done
echo "--- test_binding.py"
timeout 300 mpirun -np 2 ./scripts/penny_run.sh python3 python/test_binding.py 2>&1 | grep -v LOG_CAT | tail -8
echo INTEGRITY DONE
