#!/bin/bash
# Sourced by every job script. Submit jobs from the repository root:
#     sbatch scripts/perlmutter/job_strong_a.sh
#
# Each run writes results/perlmutter/<suite>/<name>.csv. A run whose CSV already
# exists is skipped, so if a job hits its time limit you can simply submit it
# again and it continues where it stopped.
#
# Variables you can override when submitting, e.g.  REPS=1 sbatch ...
#   REPS      repeats per configuration (default 3)
#   BIN       program to run (default ./nn.out)
#   RESULTS   output folder (default results/perlmutter)
#   LAUNCH    launcher (default: srun on one full node). Set LAUNCH= to run
#             without srun, e.g. on a laptop.
#   THREADS_ALL, THREADS_TTA   thread counts (defaults below)
#   EXTRA     extra program arguments added to every run (for quick tests,
#             e.g. EXTRA="--train-limit 3000")

set -u
ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$ROOT"
BIN=${BIN:-$ROOT/nn.out}
RESULTS=${RESULTS:-$ROOT/results/perlmutter}
REPS=${REPS:-3}
LAUNCH=${LAUNCH-srun -n 1 -c 256 --cpu-bind=cores}

# Thread pinning from the proposal: one thread per physical core, filling
# socket 0 (cores 0-63) before socket 1 (cores 64-127).
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}

THREADS_ALL=${THREADS_ALL:-"1 2 4 8 16 32 64 128"}
THREADS_TTA=${THREADS_TTA:-"16 64 128"}
EXTRA=${EXTRA:-}
SEED0=746                       # repeat r uses seed SEED0 + r

# Learning rates chosen by the lr suite (written by analysis/pick_lr.py).
source "$ROOT/scripts/perlmutter/lr_choice.sh"

if [[ ! -x "$BIN" ]]; then
    echo "error: $BIN not found. Build it first (see README)."
    exit 1
fi
if [[ ! -f "$ROOT/data/mnist_train.csv" || ! -f "$ROOT/data/mnist_test.csv" ]]; then
    echo "error: data/mnist_train.csv and data/mnist_test.csv are missing (python3 scripts/get_mnist.py)."
    exit 1
fi

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "OMP_PLACES=$OMP_PLACES OMP_PROC_BIND=$OMP_PROC_BIND REPS=$REPS BIN=$BIN"

# run <suite> <name> <program arguments...>
run() {
    local suite=$1 name=$2
    shift 2
    local dir="$RESULTS/$suite"
    mkdir -p "$dir/logs"
    local out="$dir/$name.csv"
    if [[ -f "$out" ]]; then
        echo "skip  $suite/$name (already done)"
        return 0
    fi
    rm -f "$out.part"
    local t0=$SECONDS
    # shellcheck disable=SC2086
    if $LAUNCH "$BIN" "$@" $EXTRA --out "$out.part" --quiet > "$dir/logs/$name.log" 2>&1; then
        mv "$out.part" "$out"
        echo "done  $suite/$name ($((SECONDS - t0)) s) $(grep '^RESULT' "$dir/logs/$name.log" | cut -d' ' -f2-)"
    else
        echo "FAIL  $suite/$name (see $dir/logs/$name.log)"
    fi
}

# lr_for <mode> [batch]  -> the tuned learning rate
lr_for() {
    case "$1" in
        serial)    echo "$LR_SERIAL" ;;
        original)  echo "$LR_SERIAL" ;;      # same math as serial
        locked)    echo "$LR_LOCKED" ;;
        hogwild)   echo "$LR_HOGWILD" ;;
        reduction) if [[ "${2:-512}" == "128" ]]; then echo "$LR_REDUCTION_128"; else echo "$LR_REDUCTION_512"; fi ;;
    esac
}
