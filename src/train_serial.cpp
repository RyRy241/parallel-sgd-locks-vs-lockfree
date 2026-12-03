/**
 * train_serial.cpp  [CSC746, new file]
 *
 * Serial baseline: one thread, per-example SGD, same kernels as the parallel
 * versions. Its time is T* in the speedup S = T* / T(p).
 *
 * It also times the three phases of every example (forward, backward, update),
 * which gives f = update time / total time, the serial fraction that bounds
 * the locked version (Amdahl: speedup <= 1 / f).
 */

#include "train.hpp"
#include "counters.hpp"

void train_serial(nn& net, const dataset& train, const int* order, long begin, long end,
                  const Config& cfg, std::vector<ThreadState*>& ts)
{
    ThreadState& t = *ts[0];
    workspace& ws = t.ws;
    if (cfg.papi) counters_thread_start();
    for (long i = begin; i < end; i += 1)
    {
        const int ex = order[i];
        const double t0 = omp_get_wtime();
        ws_set_input(net, ws, train.X[ex]);
        ws_forward(net, ws);
        const double t1 = omp_get_wtime();
        ws_backward(net, ws, train.Y[ex]);
        const double t2 = omp_get_wtime();
        ws_update(net, ws, cfg.lr);
        const double t3 = omp_get_wtime();
        t.t_fwd += t1 - t0;
        t.t_bwd += t2 - t1;
        t.lock_hold += t3 - t2;             /// time spent in the update (what the locked version serializes)
        t.loss += ws_loss(net, ws, train.Y[ex]);
        t.correct += (ws_argmax(net, ws) == train.labels[ex]) ? 1 : 0;
        t.examples += 1;
    }
    if (cfg.papi) counters_thread_stop(t.ctr);
}
