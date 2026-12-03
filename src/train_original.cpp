/**
 * train_original.cpp  [CSC746, new file]
 *
 * The upstream parallelization, unchanged: examples are processed one at a
 * time, and forward(), back_propagation() and optimize() (forward.cpp,
 * optimize.cpp) split the neurons of each layer across `threads` threads.
 * That opens about ten OpenMP parallel regions per training example, which
 * is the overhead this reference curve shows in the strong-scaling plot.
 *
 * Only the sampling changed: like every other mode it walks the same shuffled
 * order (upstream drew random examples with replacement).
 * Hardware counters are not collected in this mode (the worker threads live
 * inside the upstream functions). The three phases are timed like the serial
 * mode (t_fwd, t_bwd, and lock_hold for the update).
 */

#include "train.hpp"

void train_original(nn& net, const dataset& train, const int* order, long begin, long end,
                    const Config& cfg, std::vector<ThreadState*>& ts)
{
    ThreadState& t = *ts[0];
    net.n_threads = cfg.threads;
    net.learning_rate = cfg.lr;
    for (long i = begin; i < end; i += 1)
    {
        const int ex = order[i];
        const double t0 = omp_get_wtime();
        net.zero_grad(train.X[ex]);                                     /// Resets the neurons of the neural network
        net.forward();                                                  /// Feeds forward the selected input
        const double t1 = omp_get_wtime();
        net.back_propagation(train.Y[ex]);                              /// Computes the error for every neuron in the network
        const double t2 = omp_get_wtime();
        net.optimize();                                                 /// Optimizes weights using pack propagation
        const double t3 = omp_get_wtime();
        t.t_fwd += t1 - t0;                                             /// phase timing, same as the serial mode
        t.t_bwd += t2 - t1;
        t.lock_hold += t3 - t2;
        t.loss += net.mse_loss(train.Y[ex], train.classes);             /// Updates epoch's loss of the model
        t.correct += net.accuracy(train.Y[ex], train.classes);          /// Updates epoch's accuracy of the model
        t.examples += 1;
    }
}
