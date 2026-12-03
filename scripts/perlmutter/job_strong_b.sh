#!/bin/bash
#SBATCH -J nn-strong-b
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Strong scaling, part B: reduction with global batch sizes 128 and 512.
# Full training set, 2 epochs, threads 1..128, REPS repeats each.

source scripts/perlmutter/common.sh

for r in $(seq 1 $REPS); do
    seed=$((SEED0 + r))
    for p in $THREADS_ALL; do
        for b in 128 512; do
            run strong reduction_b${b}_p${p}_r$r --mode reduction --batch $b --threads $p --epochs 2 \
                --lr "$(lr_for reduction $b)" --tag strong --rep $r --seed $seed
        done
    done
done
echo "finished at $(date)"
