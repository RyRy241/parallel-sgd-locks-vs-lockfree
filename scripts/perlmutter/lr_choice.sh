# Learning rates chosen by analysis/pick_lr.py from /global/u2/r/ravnjarl/parallel-sgd-locks-vs-lockfree/results/perlmutter/lr
# (highest test accuracy after the lr-suite runs; accuracy in the comments)
LR_SERIAL=0.2    # test acc 0.9558
LR_LOCKED=0.05    # test acc 0.9351
LR_HOGWILD=0.05    # test acc 0.9325
LR_REDUCTION_128=2    # test acc 0.9094
LR_REDUCTION_512=2    # test acc 0.7104
#
# all results: mode batch lr final_test_acc
#   hogwild      1  0.05 0.9325
#   hogwild      1   0.1 0.6752
#   hogwild      1   0.2 0.1646
#   hogwild      1   0.4 0.0982
#   locked       1  0.05 0.9351
#   locked       1   0.1 0.6763
#   locked       1   0.2 0.5881
#   locked       1   0.4 0.0896
#   reduction  128   0.5 0.8065
#   reduction  128     1 0.8861
#   reduction  128     2 0.9094
#   reduction  128     3 0.8361
#   reduction  512   0.5 0.0932
#   reduction  512     1 0.6768
#   reduction  512     2 0.7104
#   reduction  512     3 0.6360
#   serial       1  0.05 0.9410
#   serial       1   0.1 0.9485
#   serial       1   0.2 0.9558
#   serial       1   0.4 0.9515
