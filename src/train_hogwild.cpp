/**
 * train_hogwild.cpp  [CSC746, new file]
 *
 * Hogwild! (Niu et al., NeurIPS 2011): each thread runs per-example SGD on its
 * own contiguous block of the shuffled order and writes straight into the
 * shared weights, with no locks and no atomics.
 *
 * The data races are intentional. Two threads updating the same weight at the
 * same time can lose one of the two updates, and a forward pass can read a
 * half-updated row. Hogwild's analysis assumes each update touches only a few
 * weights; in this dense network every update touches all of them, which is
 * what this project measures. (A race detector such as ThreadSanitizer will
 * report these races; that is expected.)
 */

#include "train.hpp"
#include "counters.hpp"

void train_hogwild(nn& net, const dataset& train, const int* order, long begin, long end,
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
            ws_update(net, ws, lr);                 /// unsynchronized write to the shared weights
            t.loss += ws_loss(net, ws, train.Y[ex]);
            t.correct += (ws_argmax(net, ws) == train.labels[ex]) ? 1 : 0;
            t.examples += 1;
        }
        if (cfg.papi) counters_thread_stop(t.ctr);
    }
}
