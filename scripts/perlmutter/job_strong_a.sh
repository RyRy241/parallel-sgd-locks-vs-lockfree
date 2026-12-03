#!/bin/bash
#SBATCH -J nn-strong-a
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Strong scaling, part A: serial baseline (T*), locked, Hogwild.
# Full training set, 2 epochs, threads 1..128, REPS repeats each.

source scripts/perlmutter/common.sh

for r in $(seq 1 $REPS); do
    seed=$((SEED0 + r))
    run strong serial_r$r --mode serial --epochs 2 --lr "$(lr_for serial)" --tag strong --rep $r --seed $seed
    for p in $THREADS_ALL; do
        for m in locked hogwild; do
            run strong ${m}_p${p}_r$r --mode $m --threads $p --epochs 2 --lr "$(lr_for $m)" --tag strong --rep $r --seed $seed
        done
    done
done
echo "finished at $(date)"
