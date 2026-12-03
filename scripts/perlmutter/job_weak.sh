#!/bin/bash
#SBATCH -J nn-weak
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -o results/perlmutter/slurm-%x-%j.out
#
# Weak scaling: 468 training examples per thread (p * 468; 128 threads use
# 59,904, almost the full set), 2 epochs, no test evaluation.
# For reduction the global batch also grows with p: 4 examples per thread per
# batch (batch = 4p, so 128 threads use batch 512 as in the strong-scaling runs).

source scripts/perlmutter/common.sh

for r in $(seq 1 $REPS); do
    seed=$((SEED0 + r))
    for p in $THREADS_ALL; do
        n=$((468 * p))
        for m in locked hogwild; do
            run weak ${m}_p${p}_r$r --mode $m --threads $p --train-limit $n --epochs 2 --no-eval \
                --lr "$(lr_for $m)" --tag weak --rep $r --seed $seed
        done
        run weak reduction_p${p}_r$r --mode reduction --batch $((4 * p)) --threads $p --train-limit $n \
            --epochs 2 --no-eval --lr "$(lr_for reduction 512)" --tag weak --rep $r --seed $seed
    done
    run weak serial_r$r --mode serial --train-limit 468 --epochs 2 --no-eval --lr "$(lr_for serial)" \
        --tag weak --rep $r --seed $seed
done
echo "finished at $(date)"
