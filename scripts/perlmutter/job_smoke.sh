#!/bin/bash
#SBATCH -J nn-smoke
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -N 1
#SBATCH -c 32
#SBATCH -t 00:20:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Cheap first test in the shared queue (16 cores, charged for 16 cores only).
# Checks correctness, then measures one serial epoch and one epoch of every
# parallel version at 16 threads. Use the times to sanity-check the budget
# in the README before you submit the debug-queue jobs.

LAUNCH=${LAUNCH-srun -n 1 -c 32 --cpu-bind=cores}
source scripts/perlmutter/common.sh

echo "== correctness checks"
$LAUNCH tests/check_correctness.sh "$BIN"

echo "== one epoch each"
run smoke serial      --mode serial --epochs 1 --tag smoke
for m in locked hogwild original; do
    run smoke ${m}_p16 --mode $m --threads 16 --epochs 1 --lr "$(lr_for $m)" --tag smoke
done
run smoke reduction_b512_p16 --mode reduction --batch 512 --threads 16 --epochs 1 --lr "$(lr_for reduction 512)" --tag smoke
echo "finished at $(date)"
