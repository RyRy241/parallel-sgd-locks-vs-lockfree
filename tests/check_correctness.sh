#!/bin/bash
# Correctness checks on a 2,000-example subset (about 1 minute on a laptop).
#
#   1. locked and hogwild with 1 thread must give exactly the serial weights
#      (same examples, same order, same arithmetic).
#   2. the original neuron-level code with 1 thread must match serial closely
#      (its backward sum adds terms in a different order, so not bit for bit).
#   3. reduction with batch 1 must match serial closely (lr*(d*a) vs (lr*d)*a).
#   4. reduction with 1 and 2 threads must match closely (different summation order).
#   5. every parallel mode with 2 threads must still learn: test accuracy within
#      0.10 of the serial run on the same subset (after 1 epoch on 2,000 examples
#      serial reaches only about 0.6, so the bar is relative).
#
# Usage: tests/check_correctness.sh [path/to/nn.out]
set -u
BIN=${1:-./nn.out}
COMMON="--train-limit 2000 --epochs 1 --quiet"
fail=0

checksum() {  # prints "sum sumsq" from a run
    "$BIN" "$@" $COMMON | awk '/^CHECKSUM/ {split($2,a,"="); split($3,b,"="); print a[2], b[2]}'
}
accuracy() {
    "$BIN" "$@" $COMMON | awk '/^RESULT/ {for (i=1;i<=NF;i++) if ($i ~ /^final_test_acc=/) {split($i,a,"="); print a[2]}}'
}
same() {  # exact comparison
    if [ "$2" == "$3" ]; then echo "PASS  $1"; else echo "FAIL  $1: '$2' vs '$3'"; fail=1; fi
}
close() {  # relative difference of the weight sum below $4
    python3 - "$1" "$2" "$3" "$4" <<'EOF' || fail=1
import sys
name, a, b, tol = sys.argv[1], sys.argv[2].split(), sys.argv[3].split(), float(sys.argv[4])
rel = max(abs(float(x) - float(y)) / max(abs(float(x)), 1e-12) for x, y in zip(a, b))
print(("PASS " if rel < tol else "FAIL ") + f" {name}: relative difference {rel:.2e} (limit {tol:.0e})")
sys.exit(0 if rel < tol else 1)
EOF
}

S=$(checksum --mode serial)
same "locked p=1 == serial"  "$S" "$(checksum --mode locked --threads 1)"
same "hogwild p=1 == serial" "$S" "$(checksum --mode hogwild --threads 1)"
close "original p=1 ~ serial"        "$S" "$(checksum --mode original --threads 1)" 1e-6
close "reduction b=1 ~ serial"       "$S" "$(checksum --mode reduction --threads 1 --batch 1)" 1e-6
R1=$(checksum --mode reduction --threads 1 --batch 64 --lr 2)
close "reduction p=2 ~ p=1 (b=64)"  "$R1" "$(checksum --mode reduction --threads 2 --batch 64 --lr 2)" 1e-9

SA=$(accuracy --mode serial)
echo "      serial test accuracy on the subset: $SA"
learns() {  # name, accuracy
    python3 -c "import sys; a=float('$2'); ok=a>float('$SA')-0.10; print(('PASS ' if ok else 'FAIL ')+' $1 learns: test acc %.4f' % a); sys.exit(0 if ok else 1)" || fail=1
}
for m in original locked hogwild; do
    learns "$m p=2" "$(accuracy --mode $m --threads 2)"
done
learns "reduction p=2 (b=4, lr=0.4)" "$(accuracy --mode reduction --threads 2 --batch 4 --lr 0.4)"

if [ $fail -eq 0 ]; then echo "All checks passed."; else echo "Some checks FAILED."; fi
exit $fail
