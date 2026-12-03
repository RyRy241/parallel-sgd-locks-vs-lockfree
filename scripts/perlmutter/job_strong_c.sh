#!/bin/bash
#SBATCH -J nn-strong-c
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Strong scaling, part C: the original upstream code (OpenMP over the neurons
# of each layer), the reference curve from the proposal.
# Full training set, 2 epochs, threads 1..128, REPS repeats each.
# This is the slowest suite at high thread counts; if it hits the time limit,
# submit it again and it continues with the missing runs.

source scripts/perlmutter/common.sh

for r in $(seq 1 $REPS); do
    seed=$((SEED0 + r))
    for p in $THREADS_ALL; do
        run strong original_p${p}_r$r --mode original --threads $p --epochs 2 --lr "$(lr_for original)" \
            --tag strong --rep $r --seed $seed
    done
done
echo "finished at $(date)"
