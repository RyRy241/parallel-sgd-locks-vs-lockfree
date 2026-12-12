#!/bin/bash
#SBATCH -J nn-lr-extra
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Extra learning-rate check. The lr suite picked 0.05 for locked and Hogwild,
# the smallest rate in its grid, so this job tests two smaller rates
# (0.025 and 0.0125) at 64 threads, 2 epochs, to confirm 0.05 is the best.
# It prints the chosen rates but does not change lr_choice.sh.

source scripts/perlmutter/common.sh
P=${LR_THREADS:-64}

for lr in 0.0125 0.025; do
    for m in locked hogwild; do
        run lr ${m}_p${P}_lr$lr --mode $m --threads $P --epochs 2 --lr $lr --tag lr --seed $SEED0
    done
done

python3 analysis/pick_lr.py "$RESULTS/lr"
echo "finished at $(date)"
