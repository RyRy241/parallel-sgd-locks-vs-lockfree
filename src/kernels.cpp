/**
 * kernels.cpp  [CSC746, new file]
 *
 * Example-level kernels: the same math as the upstream forward(),
 * back_propagation() and optimize(), but working on a per-thread workspace
 * instead of the network's member arrays, so several threads can train on
 * different examples at the same time. There is no OpenMP inside these
 * functions; the training drivers decide how threads use them.
 *
 * Weight matrix l maps layer l (shape[l].cols neurons, including the bias
 * neuron) to the non-bias neurons of layer l + 1 (shape[l].rows neurons).
 * For one example, the gradient of matrix l is the outer product
 * delta[l + 1] * a[l]^T, so the per-example gradient is kept in factored
 * form (the private vectors delta and a) and expanded during the update.
 */

#include "train.hpp"

namespace
{
    inline size_t round_up(size_t n, size_t m) { return ((n + m - 1) / m) * m; }
}

/**
 * Allocates a, delta for every layer in one aligned block. Each array starts
 * on its own cache line. Must be called by the thread that will use it
 * (first touch places the memory in that thread's NUMA domain).
 */
void workspace::allocate(const std::vector<int>& layers)
{
    const size_t per_line = CACHE_LINE / sizeof(double);
    size_t total = 0;
    for (size_t l = 0; l < layers.size(); l += 1)
    {
        total += 2 * round_up((size_t)layers[l], per_line);
    }
    block = (double*)aligned_alloc(CACHE_LINE, total * sizeof(double));
    if (block == nullptr) throw std::runtime_error("workspace allocation failed");
    std::fill(block, block + total, 0.0);
    a.assign(layers.size(), nullptr);
    delta.assign(layers.size(), nullptr);
    double* p = block;
    for (size_t l = 0; l < layers.size(); l += 1)
    {
        a[l] = p;
        p += round_up((size_t)layers[l], per_line);
        delta[l] = p;
        p += round_up((size_t)layers[l], per_line);
    }
}

void ThreadState::reset_interval()
{
    loss = 0.0;
    correct = 0;
    examples = 0;
    lock_wait = lock_hold = 0.0;
    t_fwd = t_bwd = 0.0;
    reduce = 0.0;
    std::fill(ctr.begin(), ctr.end(), 0LL);
}

/**
 * Copies one example into the input layer and sets every bias neuron to 1
 * (same values as upstream zero_grad()).
 */
void ws_set_input(const nn& net, workspace& ws, const double* x)
{
    const int n_in = net.layers[0] - 1;
    std::memcpy(ws.a[0], x, sizeof(double) * n_in);
    ws.a[0][n_in] = 1.0;
    for (size_t l = 1; l + 1 < net.layers.size(); l += 1)
    {
        ws.a[l][net.layers[l] - 1] = 1.0;
    }
}

/**
 * Forward pass: a[l + 1][n] = sigmoid(sum_k W_l[n][k] * a[l][k]).
 */
void ws_forward(const nn& net, workspace& ws)
{
    for (int l = 0; l < net.n_matrices(); l += 1)
    {
        const int rows = net.shape[l].rows, cols = net.shape[l].cols;
        const double* in = ws.a[l];
        double* out = ws.a[l + 1];
        for (int n = 0; n < rows; n += 1)
        {
            const double* w = net.row(l, n);
            double s = 0.0;
#pragma omp simd reduction(+ : s)
            for (int k = 0; k < cols; k += 1)
            {
                s += w[k] * in[k];
            }
            out[n] = sigmoid(s);
        }
    }
}

/**
 * Backward pass (errors only). Output layer: (a - y) * a * (1 - a).
 * Hidden layer l: (sum_n W_l[n][k] * delta[l + 1][n]) * a * (1 - a).
 * The hidden-layer sum is written as an axpy over rows so the inner loop is
 * contiguous (upstream walks the columns of W).
 */
void ws_backward(const nn& net, workspace& ws, const double* y)
{
    const int last = (int)net.layers.size() - 1;
    {
        const double* a = ws.a[last];
        double* d = ws.delta[last];
        for (int n = 0; n < net.layers[last]; n += 1)
        {
            d[n] = (a[n] - y[n]) * sig_derivative(a[n]);
        }
    }
    for (int l = last - 1; l >= 1; l -= 1)
    {
        const int rows = net.shape[l].rows;
        const int n_l = net.layers[l] - 1;              /// the bias neuron has no error
        double* d = ws.delta[l];
        const double* d_next = ws.delta[l + 1];
        std::fill(d, d + n_l, 0.0);
        for (int n = 0; n < rows; n += 1)
        {
            const double* w = net.row(l, n);
            const double c = d_next[n];
#pragma omp simd
            for (int k = 0; k < n_l; k += 1)
            {
                d[k] += w[k] * c;
            }
        }
        const double* a = ws.a[l];
        for (int k = 0; k < n_l; k += 1)
        {
            d[k] *= sig_derivative(a[k]);
        }
    }
}

/**
 * SGD update for one example: W_l[n][k] -= (lr * delta[l + 1][n]) * a[l][k].
 * Same expression and evaluation order as upstream optimize().
 */
void ws_update(nn& net, const workspace& ws, double lr)
{
    for (int l = 0; l < net.n_matrices(); l += 1)
    {
        const int rows = net.shape[l].rows, cols = net.shape[l].cols;
        const double* in = ws.a[l];
        const double* d = ws.delta[l + 1];
        for (int n = 0; n < rows; n += 1)
        {
            double* w = net.row(l, n);
            const double g = lr * d[n];
#pragma omp simd
            for (int k = 0; k < cols; k += 1)
            {
                w[k] -= g * in[k];
            }
        }
    }
}

/**
 * Adds this example's gradient to a private buffer laid out like wflat:
 * grad_l[n][k] += delta[l + 1][n] * a[l][k].
 */
void ws_accumulate(const nn& net, const workspace& ws, double* grad)
{
    for (int l = 0; l < net.n_matrices(); l += 1)
    {
        const int rows = net.shape[l].rows, cols = net.shape[l].cols;
        const double* in = ws.a[l];
        const double* d = ws.delta[l + 1];
        double* g = grad + net.shape[l].offset;
        for (int n = 0; n < rows; n += 1)
        {
            const double c = d[n];
            double* gr = g + (size_t)n * cols;
#pragma omp simd
            for (int k = 0; k < cols; k += 1)
            {
                gr[k] += c * in[k];
            }
        }
    }
}

/// Upstream mse_loss(): 0.5 * sum (y - a)^2 over the output layer.
double ws_loss(const nn& net, const workspace& ws, const double* y)
{
    const int last = (int)net.layers.size() - 1;
    const double* a = ws.a[last];
    double s = 0.0;
    for (int i = 0; i < net.layers[last]; i += 1)
    {
        s += (1.0 / 2.0) * (y[i] - a[i]) * (y[i] - a[i]);
    }
    return s;
}

/// Index of the largest output (upstream get_label()).
int ws_argmax(const nn& net, const workspace& ws)
{
    const int last = (int)net.layers.size() - 1;
    const double* a = ws.a[last];
    int best = 0;
    double max_val = -2.0;
    for (int i = 0; i < net.layers[last]; i += 1)
    {
        if (a[i] > max_val)
        {
            max_val = a[i];
            best = i;
        }
    }
    return best;
}

/**
 * Floating-point operations per training example, counted from the loops
 * above (sigmoid evaluations are not counted):
 *   forward   2 per weight (multiply + add)
 *   backward  4 per output neuron; 2 per weight of every matrix except the first
 *             (the input layer needs no error); 3 per hidden neuron
 *   update    1 per row (lr * delta) + 2 per weight (multiply + subtract)
 * The same count is used for every mode, so MFLOP/s measures useful work.
 */
double flops_per_example(const nn& net)
{
    double f = 0.0;
    const int last = (int)net.layers.size() - 1;
    for (int l = 0; l < net.n_matrices(); l += 1)
    {
        const double w = (double)net.shape[l].rows * net.shape[l].cols;
        f += 2.0 * w;                                       /// forward
        f += net.shape[l].rows + 2.0 * w;                   /// update
        if (l >= 1)
        {
            f += 2.0 * net.shape[l].rows * (net.layers[l] - 1);   /// backward sum
            f += 3.0 * (net.layers[l] - 1);                       /// sigmoid derivative
        }
    }
    f += 4.0 * net.layers[last];                            /// output error
    return f;
}

/**
 * Test accuracy: forward pass only, `threads` threads, one workspace per thread.
 */
double evaluate_accuracy(const nn& net, const dataset& test, std::vector<ThreadState*>& ts, int threads)
{
    long correct = 0;
#pragma omp parallel num_threads(threads) reduction(+ : correct)
    {
        workspace& ws = ts[omp_get_thread_num()]->ws;
#pragma omp for schedule(static)
        for (int i = 0; i < test.samples; i += 1)
        {
            ws_set_input(net, ws, test.X[i]);
            ws_forward(net, ws);
            correct += (ws_argmax(net, ws) == test.labels[i]) ? 1 : 0;
        }
    }
    return test.samples > 0 ? (double)correct / test.samples : 0.0;
}
