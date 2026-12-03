#!/bin/bash
#SBATCH -J nn-lr
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Learning-rate tuning (proposal: 4 rates per version, 64 threads, 2 epochs).
# Serial is tuned at 1 thread. At the end the best rate per version is written
# to scripts/perlmutter/lr_choice.sh, which every later suite reads.

source scripts/perlmutter/common.sh
P=${LR_THREADS:-64}

for lr in 0.05 0.1 0.2 0.4; do
    run lr serial_lr$lr --mode serial --epochs 2 --lr $lr --tag lr --seed $SEED0
    for m in locked hogwild; do
        run lr ${m}_p${P}_lr$lr --mode $m --threads $P --epochs 2 --lr $lr --tag lr --seed $SEED0
    done
done
for b in 128 512; do
    for lr in 0.5 1 2 3; do
        run lr reduction_b${b}_p${P}_lr$lr --mode reduction --batch $b --threads $P --epochs 2 --lr $lr --tag lr --seed $SEED0
    done
done

python3 analysis/pick_lr.py "$RESULTS/lr" > scripts/perlmutter/lr_choice.sh.new \
    && mv scripts/perlmutter/lr_choice.sh.new scripts/perlmutter/lr_choice.sh \
    && echo "== chosen learning rates" && cat scripts/perlmutter/lr_choice.sh
echo "finished at $(date)"
