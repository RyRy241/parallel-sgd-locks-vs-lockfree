# Learning rates used by the strong, weak, time-to-accuracy and counter suites.
# These defaults come from short test runs on a laptop (full training set,
# 2 epochs). The lr suite (job_lr.sh) replaces this file with the values tuned
# on Perlmutter.
LR_SERIAL=0.2
LR_LOCKED=0.2
LR_HOGWILD=0.2
LR_REDUCTION_128=2
LR_REDUCTION_512=2
