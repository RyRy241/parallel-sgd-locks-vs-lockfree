/**
 * train_locked.cpp  [CSC746, new file]
 *
 * Locked parallel SGD. An OpenMP loop splits the training examples across
 * threads (static schedule: each thread gets one contiguous block of the
 * shuffled order). Each thread runs the forward and backward pass in its own
 * workspace, then applies its update inside one critical section, so no two
 * updates ever overlap (no lost writes).
 *
 * Reads are not locked: a thread computing its forward pass may see weights
 * that another thread is in the middle of updating. Locking the reads too
 * would serialize the whole computation.
 *
 * Measured per thread: lock_wait (time from reaching the critical section to
 * entering it) and lock_hold (time inside it).
 */

#include "train.hpp"
#include "counters.hpp"

void train_locked(nn& net, const dataset& train, const int* order, long begin, long end,
                  const Config& cfg, std::vector<ThreadState*>& ts)
{
    const double lr = cfg.lr;
#pragma omp parallel num_threads(cfg.threads)
    {
        ThreadState& t = *ts[omp_get_thread_num()];
        workspace& ws = t.ws;
        if (cfg.papi) counters_thread_start();
#pragma omp for schedule(static) nowait
        for (long i = begin; i < end; i += 1)
        {
            const int ex = order[i];
            ws_set_input(net, ws, train.X[ex]);
            ws_forward(net, ws);
            ws_backward(net, ws, train.Y[ex]);
            t.loss += ws_loss(net, ws, train.Y[ex]);
            t.correct += (ws_argmax(net, ws) == train.labels[ex]) ? 1 : 0;
            t.examples += 1;

            const double t0 = omp_get_wtime();
#pragma omp critical(nn_weights)
            {
                const double t1 = omp_get_wtime();
                ws_update(net, ws, lr);
                t.lock_hold += omp_get_wtime() - t1;
                t.lock_wait += t1 - t0;
            }
        }
        if (cfg.papi) counters_thread_stop(t.ctr);
    }
}
