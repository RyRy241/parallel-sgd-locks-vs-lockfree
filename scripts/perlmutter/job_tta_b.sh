#!/bin/bash
#SBATCH -J nn-tta-b
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Time to accuracy, part B: reduction with batch 128 and 512.
# Up to 10 epochs, test accuracy checked 4 times per epoch, stop at 95%.

source scripts/perlmutter/common.sh
TTA="--epochs 10 --evals-per-epoch 4 --target 0.95 --stop-at-target --tag tta"

for r in $(seq 1 $REPS); do
    seed=$((SEED0 + r))
    for p in $THREADS_TTA; do
        for b in 128 512; do
            run tta reduction_b${b}_p${p}_r$r --mode reduction --batch $b --threads $p \
                --lr "$(lr_for reduction $b)" $TTA --rep $r --seed $seed
        done
    done
done
echo "finished at $(date)"
