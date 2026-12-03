/**
 * train_reduction.cpp  [CSC746, new file]
 *
 * Synchronous mini-batch SGD with a parallel reduction.
 *
 * For every mini-batch of B examples:
 *   1. The B examples are split across threads (static schedule). Each thread
 *      adds the gradients of its examples to its own private buffer, which has
 *      the same layout as the weights, starts on a cache-line boundary and is
 *      padded to a whole number of cache lines (no false sharing).
 *   2. Barrier.
 *   3. The weight array is split into p contiguous slices aligned to cache
 *      lines. Thread q sums slice q across all p buffers, applies
 *      W -= (lr / B) * sum, and zeroes that slice of every buffer.
 *   4. Barrier.
 * The update is the mean gradient of the batch, so `lr` here is the step size
 * for the averaged gradient (tune it separately from the per-example modes).
 *
 * Step 3 reads p full-size buffers per batch, so its cost grows with p; that
 * is the reduction cost this project measures (reduce_time, thread 0's wall
 * time for steps 3-4).
 */

#include "train.hpp"
#include "counters.hpp"

void train_reduction(nn& net, const dataset& train, const int* order, long begin, long end,
                     const Config& cfg, std::vector<ThreadState*>& ts)
{
    const int p = cfg.threads;
    const long B = cfg.batch;
    const size_t W = net.n_weights;
    const size_t per_line = CACHE_LINE / sizeof(double);
    const size_t lines = (W + per_line - 1) / per_line;
    constexpr size_t CH = 256;                      /// doubles summed at a time (stack buffer)

#pragma omp parallel num_threads(p)
    {
        const int tid = omp_get_thread_num();
        ThreadState& t = *ts[tid];
        workspace& ws = t.ws;
        double* const g = t.grad;
        const size_t j_begin = std::min(W, (lines * tid / p) * per_line);
        const size_t j_end = std::min(W, (lines * (tid + 1) / p) * per_line);
        double acc[CH];

        if (cfg.papi) counters_thread_start();
        for (long lo = begin; lo < end; lo += B)
        {
            const long hi = std::min(lo + B, end);

            // 1. gradients of this thread's share of the batch
#pragma omp for schedule(static)
            for (long i = lo; i < hi; i += 1)
            {
                const int ex = order[i];
                ws_set_input(net, ws, train.X[ex]);
                ws_forward(net, ws);
                ws_backward(net, ws, train.Y[ex]);
                ws_accumulate(net, ws, g);
                t.loss += ws_loss(net, ws, train.Y[ex]);
                t.correct += (ws_argmax(net, ws) == train.labels[ex]) ? 1 : 0;
                t.examples += 1;
            }
            // 2. implicit barrier at the end of the omp for

            // 3. sum this thread's slice over all buffers and apply it
            const double r0 = omp_get_wtime();
            const double scale = cfg.lr / (double)(hi - lo);
            for (size_t c = j_begin; c < j_end; c += CH)
            {
                const size_t n = std::min(CH, j_end - c);
                double* g0 = ts[0]->grad + c;
#pragma omp simd
                for (size_t j = 0; j < n; j += 1)
                {
                    acc[j] = g0[j];
                    g0[j] = 0.0;
                }
                for (int q = 1; q < p; q += 1)
                {
                    double* gq = ts[q]->grad + c;
#pragma omp simd
                    for (size_t j = 0; j < n; j += 1)
                    {
                        acc[j] += gq[j];
                        gq[j] = 0.0;
                    }
                }
                double* w = net.wflat + c;
#pragma omp simd
                for (size_t j = 0; j < n; j += 1)
                {
                    w[j] -= scale * acc[j];
                }
            }
            // 4. every slice must be applied before the next batch reads the weights
#pragma omp barrier
            if (tid == 0) t.reduce += omp_get_wtime() - r0;
        }
        if (cfg.papi) counters_thread_stop(t.ctr);
    }
}
