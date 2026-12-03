#!/bin/bash
#SBATCH -J nn-tta-a
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Time to accuracy, part A: serial, locked and Hogwild.
# Up to 10 epochs, test accuracy checked 4 times per epoch, stop at 95%.

source scripts/perlmutter/common.sh
TTA="--epochs 10 --evals-per-epoch 4 --target 0.95 --stop-at-target --tag tta"

for r in $(seq 1 $REPS); do
    seed=$((SEED0 + r))
    run tta serial_r$r --mode serial --lr "$(lr_for serial)" $TTA --rep $r --seed $seed
    for p in $THREADS_TTA; do
        for m in locked hogwild; do
            run tta ${m}_p${p}_r$r --mode $m --threads $p --lr "$(lr_for $m)" $TTA --rep $r --seed $seed
        done
    done
done
echo "finished at $(date)"
