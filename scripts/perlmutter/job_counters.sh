#!/bin/bash
#SBATCH -J nn-counters
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Hardware counters (PAPI) and the NUMA comparison.
# Needs the PAPI build:  module load papi && make CXX=CC USE_PAPI=1
# 1 epoch per run (counters do not need more), 1 repeat.
#   - serial at 1 thread (per-example baseline)
#   - locked, Hogwild, reduction (batch 512) at 16, 64, 128 threads, pinned close
#   - the same three at 64 threads with OMP_PROC_BIND=spread (32 cores per socket)
# Events come from NN_PAPI_EVENTS (default list in src/counters.cpp);
# run scripts/perlmutter/papi_check.sh once to confirm the names.

module load papi 2>/dev/null
BIN=${BIN:-$(pwd)/nn_papi.out}
source scripts/perlmutter/common.sh
C="--epochs 1 --papi --tag counters --seed $((SEED0 + 1))"
PS=${SPREAD_THREADS:-64}

run counters serial_close --mode serial --lr "$(lr_for serial)" $C
for p in $THREADS_TTA; do
    for m in locked hogwild; do
        run counters ${m}_p${p}_close --mode $m --threads $p --lr "$(lr_for $m)" $C
    done
    run counters reduction_b512_p${p}_close --mode reduction --batch 512 --threads $p --lr "$(lr_for reduction 512)" $C
done

export OMP_PROC_BIND=spread
for m in locked hogwild; do
    run counters ${m}_p${PS}_spread --mode $m --threads $PS --lr "$(lr_for $m)" $C
done
run counters reduction_b512_p${PS}_spread --mode reduction --batch 512 --threads $PS --lr "$(lr_for reduction 512)" $C
echo "finished at $(date)"
