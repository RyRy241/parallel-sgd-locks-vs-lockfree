#!/usr/bin/env python3
"""Pick the best learning rate per version from the lr suite.

Reads every CSV in the given folder (default results/perlmutter/lr), takes the
test accuracy at the end of each run, and prints a shell file with the best
rate per version (highest final test accuracy; ties go to the smaller rate).

    python3 analysis/pick_lr.py results/perlmutter/lr > scripts/perlmutter/lr_choice.sh

Standard library only, so it runs with the system python3 on a compute node.
"""
import csv
import glob
import os
import sys


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "results/perlmutter/lr"
    final = {}  # (mode, batch, lr) -> (progress, test_acc)
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        with open(path) as f:
            for row in csv.DictReader(f):
                if not row.get("test_acc"):
                    continue
                key = (row["mode"], int(row["batch"]), float(row["lr"]))
                prog = float(row["progress"])
                if key not in final or prog >= final[key][0]:
                    final[key] = (prog, float(row["test_acc"]))
    if not final:
        sys.exit("no lr results found in " + folder)

    best = {}  # (mode, batch) -> (acc, lr)
    for (mode, batch, lr), (_, acc) in sorted(final.items()):
        cur = best.get((mode, batch))
        if cur is None or acc > cur[0]:
            best[(mode, batch)] = (acc, lr)

    names = {
        ("serial", 1): "LR_SERIAL",
        ("locked", 1): "LR_LOCKED",
        ("hogwild", 1): "LR_HOGWILD",
        ("reduction", 128): "LR_REDUCTION_128",
        ("reduction", 512): "LR_REDUCTION_512",
    }
    defaults = {"LR_SERIAL": 0.2, "LR_LOCKED": 0.2, "LR_HOGWILD": 0.2,
                "LR_REDUCTION_128": 2, "LR_REDUCTION_512": 2}

    print("# Learning rates chosen by analysis/pick_lr.py from " + folder)
    print("# (highest test accuracy after the lr-suite runs; accuracy in the comments)")
    for key, var in names.items():
        if key in best:
            acc, lr = best[key]
            print("%s=%g    # test acc %.4f" % (var, lr, acc))
        else:
            print("%s=%g    # not tuned, default" % (var, defaults[var]))
    # every rate that was tried, for the report
    print("#")
    print("# all results: mode batch lr final_test_acc")
    for (mode, batch, lr), (_, acc) in sorted(final.items()):
        print("#   %-9s %4d %5g %.4f" % (mode, batch, lr, acc))


if __name__ == "__main__":
    main()
