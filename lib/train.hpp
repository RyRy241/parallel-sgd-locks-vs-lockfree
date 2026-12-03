/**
 * train.hpp  [CSC746, new file]
 *
 * Example-level parallel SGD for the upstream network.
 *
 * Five training modes share the same data order, initial weights and math:
 *   serial     one thread, per-example SGD (gives T* and the reference accuracy)
 *   original   upstream code path: one example at a time, OpenMP over the neurons
 *              of each layer (forward.cpp / optimize.cpp)
 *   locked     OpenMP over examples; each thread runs forward/backward in private
 *              buffers, then applies its update inside one critical section
 *   reduction  synchronous mini-batch SGD; per-thread gradient buffers summed in
 *              parallel and applied once per mini-batch
 *   hogwild    OpenMP over examples; updates go straight into the shared weights
 *              with no locks or atomics (the data races are intentional)
 */

#pragma once

#include "neural.hpp"
#include "dataset.hpp"

enum class Mode { serial, original, locked, reduction, hogwild };

const char* mode_name(Mode m);
bool parse_mode(const std::string& s, Mode& m);

/// Run-time options (see parser.cpp for the command-line flags).
struct Config
{
    Mode mode = Mode::serial;
    int threads = 1;
    int epochs = 2;
    double lr = 0.1;
    int batch = 512;                    /// reduction only: global mini-batch size
    unsigned seed = 746;
    std::string train_path = "data/mnist_train.csv";
    std::string test_path = "data/mnist_test.csv";
    long train_limit = 0;               /// 0 = use the whole training set
    double target = 0.95;               /// target test accuracy for time-to-accuracy
    bool stop_at_target = false;
    int evals_per_epoch = 1;            /// test-accuracy checks per epoch
    bool eval = true;
    std::string out_csv;                /// append one row per evaluation point
    std::string tag = "run";
    int rep = 0;
    bool papi = false;
};

/// Per-thread scratch space: activations and errors for one example.
/// Allocated by the owning thread, so it is placed in that thread's NUMA domain.
struct workspace
{
    std::vector<double*> a;             /// a[l]: activations of layer l (incl. bias neuron)
    std::vector<double*> delta;         /// delta[l]: error of layer l (l >= 1)
    double* block = nullptr;

    void allocate(const std::vector<int>& layers);
    ~workspace() { free(block); }
};

/// Everything one thread owns. alignas(64) keeps the hot counters of different
/// threads on different cache lines (no false sharing between threads).
struct alignas(64) ThreadState
{
    workspace ws;
    double* grad = nullptr;             /// reduction only: private gradient buffer (n_weights, padded to 64 B)
    double loss = 0.0;
    long correct = 0;
    long examples = 0;
    double lock_wait = 0.0;             /// locked: time spent waiting to enter the critical section
    double lock_hold = 0.0;             /// locked/serial: time spent inside the update
    double t_fwd = 0.0, t_bwd = 0.0;    /// serial: phase timing (forward / backward)
    double reduce = 0.0;                /// reduction: wall time of the sum-and-apply phase (thread 0 only)
    std::vector<long long> ctr;         /// hardware counters (PAPI), summed over the run segment

    void reset_interval();
    ~ThreadState() { free(grad); }
};

/// Kernels used by serial / locked / reduction / hogwild (no OpenMP inside).
void ws_set_input(const nn& net, workspace& ws, const double* x);
void ws_forward(const nn& net, workspace& ws);
void ws_backward(const nn& net, workspace& ws, const double* y);
void ws_update(nn& net, const workspace& ws, double lr);
void ws_accumulate(const nn& net, const workspace& ws, double* grad);
double ws_loss(const nn& net, const workspace& ws, const double* y);
int ws_argmax(const nn& net, const workspace& ws);

/// Algorithmic floating-point work per training example (forward + backward + update).
double flops_per_example(const nn& net);

/// Test accuracy with `threads` threads (forward pass only).
double evaluate_accuracy(const nn& net, const dataset& test, std::vector<ThreadState*>& ts, int threads);

/// One call trains on order[begin, end). Each mode lives in its own file.
void train_serial(nn& net, const dataset& train, const int* order, long begin, long end, const Config& cfg, std::vector<ThreadState*>& ts);
void train_original(nn& net, const dataset& train, const int* order, long begin, long end, const Config& cfg, std::vector<ThreadState*>& ts);
void train_locked(nn& net, const dataset& train, const int* order, long begin, long end, const Config& cfg, std::vector<ThreadState*>& ts);
void train_reduction(nn& net, const dataset& train, const int* order, long begin, long end, const Config& cfg, std::vector<ThreadState*>& ts);
void train_hogwild(nn& net, const dataset& train, const int* order, long begin, long end, const Config& cfg, std::vector<ThreadState*>& ts);

/// Runs all epochs, evaluates, prints and writes the CSV rows.
int run_training(nn& net, dataset& train, dataset& test, const Config& cfg);
