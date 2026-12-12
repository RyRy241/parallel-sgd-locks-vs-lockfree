# Locked vs. Lock-Free Parallel SGD for Dense Neural Networks
 
CSC 746 term project, Ryan Selvarajan, Fall 2026.
 
This is a fork of [AndreasKaratzas/neural-network](https://github.com/AndreasKaratzas/neural-network)
(C++17, commit `8e9af3e`, GPL-3.0). It trains a 784-256-128-10 sigmoid network
on MNIST with per-example SGD. The fork adds one serial and three
example-level parallel versions, timing and hardware-counter measurement, and
Perlmutter job scripts for every experiment in the proposal.
 
| Mode | What it does |
|---|---|
| `serial` | One thread. Its time per epoch is T* in S = T*/T(p). It also times forward, backward and update separately (f = update share). |
| `original` | The upstream code path, unchanged: one example at a time, OpenMP over the neurons of each layer. This is the reference curve from the proposal. |
| `locked` | OpenMP over examples. Forward/backward run in private buffers; each update runs inside one `critical` section. Lock wait and hold times are measured. |
| `reduction` | Synchronous mini-batch SGD. Per-thread gradient buffers (cache-line aligned and padded) are summed in parallel and applied once per batch (128 or 512). The time spent summing is measured. |
| `hogwild` | OpenMP over examples. Updates go straight into the shared weights with no locks or atomics. The races are intentional. |
 
All modes use the same initial weights, the same shuffled data order (fixed
seed), and the same arithmetic. With 1 thread, `locked` and `hogwild` produce
bit-for-bit the same weights as `serial` (`tests/check_correctness.sh`).
 
## Quick start (laptop or login node)
 
```bash
make                              # builds ./nn.out (g++ with OpenMP)
python3 scripts/get_mnist.py      # writes data/mnist_train.csv and data/mnist_test.csv
tests/check_correctness.sh        # about 1 minute
OMP_PLACES=cores OMP_PROC_BIND=close ./nn.out --mode hogwild --threads 4 --epochs 2
./nn.out --help                   # all options
```
 
The CSV files use the Kaggle "MNIST in CSV" layout. If you already have
those files from Kaggle, copy them into `data/` and skip `get_mnist.py`. The
first run writes a binary cache next to each CSV (`*.csv.cache`), which brings
loading down from about 5 s to under 1 s.
 
On macOS, Apple's clang has no OpenMP. Install GCC (`brew install gcc`) and
build with `make CXX=g++-14` (or whichever version brew installed).
 
## Command-line options
 
```
-i 784 -h 256 -h 128 -o 10      layer sizes (upstream options; this is the default)
--mode M                        serial | original | locked | reduction | hogwild
--threads P                     OpenMP threads
--epochs E                      passes over the training set (default 2)
--lr X                          learning rate (reduction: step size for the mean batch gradient)
--batch B                       reduction: global mini-batch size (default 512)
--seed S                        initial weights and data order (default 746)
--train-limit N                 use only the first N training examples
--target A --stop-at-target     stop when test accuracy reaches A (default 0.95)
--evals-per-epoch K             test-accuracy checks per epoch
--no-eval                       skip test accuracy
--out FILE --tag T --rep R      append one CSV row per evaluation point
--papi                          hardware counters (PAPI build only)
--quiet                         no progress output
```
 
Every run prints one `RESULT` line (training time, final accuracy, time and
epochs to target) and one `CHECKSUM` line (sum of all weights).
 
### What each CSV row contains
 
One row per evaluation point (once per epoch unless `--evals-per-epoch` is set):
`interval_time` (training time for that interval only; shuffling and evaluation
are not timed), `cum_time`, `train_loss`, `train_acc`, `test_acc`, `mflops`,
`lock_wait` and `lock_hold` (seconds summed over threads), `reduce_time`,
`t_fwd`/`t_bwd` (serial and original), the thread pinning
(`OMP_PROC_BIND`, `OMP_PLACES`), the host name, and one `ctr_*` column per
hardware counter.
 
`flops_per_example` is 1,010,266 for 784-256-128-10. That is 2 per weight for
the forward pass, 2 per weight for the update, and 2 per weight of the last two
matrices for the backward pass, plus small per-neuron terms (see
`flops_per_example()` in `src/kernels.cpp`). The proposal estimated about 1.3
MFLOP; use 1.01 MFLOP in the report. MFLOP/s uses this same count for every
mode, so it measures useful work.
 
## Running the experiments on Perlmutter
 
All job scripts are submitted from the repository root. Each run writes its
own CSV under `results/perlmutter/<suite>/`, and a run whose CSV already exists
is skipped. If a job hits the 30-minute debug limit, submit the same script
again and it continues where it stopped.
 
### 1. Set up (login node)
 
```bash
git clone https://github.com/RyRy241/parallel-sgd-locks-vs-lockfree.git
cd parallel-sgd-locks-vs-lockfree
module load PrgEnv-gnu            # the default on Perlmutter
make CXX=CC                       # ./nn.out
module load papi
make CXX=CC USE_PAPI=1            # ./nn_papi.out (only needed for the counter suite)
python3 scripts/get_mnist.py      # login nodes have internet access
```
 
If your default account is not the class allocation, add `-A <account>` to
every `sbatch` command (`sbatch -A <account> scripts/perlmutter/job_lr.sh`).
 
### 2. Smoke test (shared queue, about 0.05 node-hours)
 
```bash
sbatch scripts/perlmutter/job_smoke.sh
```
 
This runs the correctness checks on a Perlmutter node and one epoch of every
version at 16 threads. Read `results/perlmutter/slurm-nn-smoke-*.out`. The
serial line gives the real time per epoch. On Perlmutter it was 5.9 s.
 
### 3. Learning-rate tuning
 
```bash
sbatch scripts/perlmutter/job_lr.sh
```
 
This tests 4 rates per version at 64 threads (serial at 1 thread), 2 epochs
each. At the end it rewrites `scripts/perlmutter/lr_choice.sh` with the best
rate per version, and every later suite reads that file. Check the file
before submitting the rest. The grids are {0.05, 0.1, 0.2, 0.4} for
per-example SGD and {0.5, 1, 2, 3} for the mean batch gradient. Local tests
showed reduction diverging at 4 and above.
 
### 4. Everything else
 
```bash
sbatch scripts/perlmutter/job_strong_a.sh    # serial (T*), locked, Hogwild: 1..128 threads x 3 repeats
sbatch scripts/perlmutter/job_strong_b.sh    # reduction, batch 128 and 512: 1..128 threads x 3
sbatch scripts/perlmutter/job_strong_c.sh    # original (neuron-level) reference: 1..128 threads x 3
sbatch scripts/perlmutter/job_weak.sh        # 468 examples per thread, 1..128 threads x 3
sbatch scripts/perlmutter/job_tta_a.sh       # time to 95%: serial, locked, Hogwild at 16/64/128 x 3
sbatch scripts/perlmutter/job_tta_b.sh       # time to 95%: reduction 128/512 at 16/64/128 x 3
sbatch scripts/perlmutter/job_lr_extra.sh    # optional: locked and Hogwild at lr 0.025 and 0.0125 (64 threads)
bash scripts/perlmutter/papi_check.sh        # optional, on a compute node: confirm counter names
sbatch scripts/perlmutter/job_counters.sh    # PAPI at 16/64/128 (close) and 64 (spread)
```
 
The debug queue limits how many jobs one user can have queued or running at
once. If `sbatch` refuses a job, submit the rest after the first ones finish.
 
### 5. Tables and figures
 
```bash
module load python
python3 analysis/analyze.py results/perlmutter
```
 
This writes `results/perlmutter/report/`: `summary.md` (every table),
`strong_time.png`, `strong_speedup.png`, `overheads.png`, `weak_time.png`,
`tta_bars.png`, `tta_curves.png` and `counters.png`, plus the aggregated
tables as CSV. It works on partial results, so you can run it after each job.
 
### Node-hour budget
 
The debug queue charges for the time a job actually runs, at one node per
job. Every debug job is capped at 30 minutes, so the 8 debug jobs above cost
at most 4 node-hours even if each one used its full time limit. The smoke
test costs a few hundredths of a node-hour. That leaves room for a few
resubmissions inside the 8 node-hour cap from the proposal. On Perlmutter the
jobs took 1 to 15 minutes each, and the full campaign (279 runs, including the
smoke test and two extra learning rates) used about 1.0 node-hour.
 
| Suite | Runs | Maps to |
|---|---|---|
| lr (+ extra) | 20 + 4 | setup |
| strong a/b/c | 3 + 48 + 48 + 24 = 123 | RQ2, RQ3 (lock wait, reduce share) |
| weak | 75 | RQ2 |
| tta a/b | 21 + 18 = 39 | RQ1 |
| counters | 13 | RQ3 |
 
## Design notes for the report
 
- **Pinning.** `OMP_PLACES=cores OMP_PROC_BIND=close`, so 1 to 64 threads stay
  on socket 0 and 128 threads span both sockets. The counter suite also runs
  64 threads with `spread` (32 per socket) to isolate the cross-socket effect.
- **Memory placement.** Per-thread buffers (activations, errors, reduction
  gradients) are allocated and zeroed by the thread that uses them
  (first-touch), so they sit in that thread's NUMA domain. The shared weights
  are initialized by the main thread, so they live in socket 0's memory.
- **Locked reads are not locked.** Only the update is in the critical section.
  A forward pass can read weights while another thread is updating them.
  Locking the reads too would serialize everything.
- **Reduction learning rate.** The reduction applies the mean gradient of the
  batch, so its learning rate is not comparable to the per-example rate.
  Tuning picks it separately.
- **Weak scaling.** Each thread gets 468 examples, so 128 threads use 59,904.
  For reduction the batch also grows with the thread count (4 examples per
  thread per batch, batch 512 at 128 threads).
- **Serial baseline.** T* comes from `serial`, which uses the same kernels as
  the parallel modes. The upstream code at 1 thread (`original`, 1 thread) is
  2.9 times slower on Perlmutter (16.8 s vs. 5.87 s per epoch). Its hidden-layer forward loop is not vectorized by GCC
  (checked with `-fopt-info-vec`), and its backward pass reads the weight
  matrix column by column. Report both numbers and say which one S uses.
- **Hardware counters.** The default events were checked against the libpfm4
  table for AMD Zen 3 (`amd64_fam19h_zen3`): `CYCLES_NOT_IN_HALT`, L2 data
  misses (`CORE_TO_L2_CACHEABLE_REQUEST_ACCESS_STATUS:LS_RD_BLK_C`), L1D fills
  from local and remote DRAM (`ANY_DATA_CACHE_FILLS_FROM_SYSTEM:MEM_IO_LCL`,
  `:MEM_IO_RMT`), and demand fills from another CCX or the other socket's
  caches (`DEMAND_DATA_CACHE_FILLS_FROM_SYSTEM:EXT_CACHE_LCL`, `:EXT_CACHE_RMT`).
  Override them with `NN_PAPI_EVENTS="a,b,c"`. Events that do not exist are
  skipped with a warning. Counters cover training only, not evaluation. The
  DRAM bandwidth estimate (DRAM fills x 64 B / time) is a lower bound, because
  write-backs and L2-only prefetches are not counted.
 
## What changed from upstream
 
Every changed upstream line is marked `[CSC746]` in the source.
 
- `lib/common.hpp`: epochs, threads, learning rate and data paths became
  run-time options.
- `src/activation.cpp`: the Taylor-series `exp()` was renamed `taylor_exp()`.
  Under its old name it replaced the C library's `exp()` for the whole program.
- `src/utilities.cpp`, `lib/neural.hpp`: all weights are in one contiguous,
  64-byte-aligned block (row pointers keep the old `weights[l][j][k]`
  indexing), and the seed is fixed.
- `src/dataset.cpp`: binary cache, `truncate()` for weak scaling, and an exit
  when a file is missing.
- `src/forward.cpp`, `src/optimize.cpp`: unchanged except that the run-time
  `n_threads` and `learning_rate` replace `N_THREADS` and `LEARNING_RATE`.
- `src/parser.cpp`, `main.cpp`, `Makefile`: new options and the PAPI build.
- Removed `src/fit.cpp` and `src/export.cpp` (replaced by `src/train.cpp`).
- New: `src/kernels.cpp`, `src/train*.cpp`, `src/counters.cpp`,
  `lib/train.hpp`, `lib/counters.hpp`, `scripts/`, `analysis/`, `tests/`.
 
## Repository layout
 
```
main.cpp, lib/, src/           the program
tests/check_correctness.sh     equivalence and learning checks
scripts/get_mnist.py           MNIST download, written as Kaggle-style CSV
scripts/perlmutter/            Slurm jobs (common.sh holds the shared settings)
analysis/pick_lr.py            chooses learning rates after the lr suite
analysis/analyze.py            tables and figures
results/perlmutter/            job output (one CSV per run)
```