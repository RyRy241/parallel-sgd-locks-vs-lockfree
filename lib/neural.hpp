/**
 * neural.hpp
 *
 * In this header file, we define
 * a template for the custom neural
 * network.
 *
 * [CSC746] Changes from upstream:
 *   - All weights now live in ONE contiguous, 64-byte-aligned block (`wflat`).
 *     `weights[l][j]` still points to row j of layer l, so the upstream
 *     functions (forward.cpp, optimize.cpp) work unchanged. The flat block is
 *     what the reduction version sums over, and what the Hogwild/locked
 *     versions update.
 *   - `shape` records rows, columns and offset of each weight matrix.
 *   - The random seed is fixed (passed to compile) instead of std::random_device.
 *   - `n_threads` and `learning_rate` replace the old compile-time
 *     N_THREADS and LEARNING_RATE constants (used by the original
 *     neuron-level code path, mode "original").
 *   - fit(), evaluate() and export_weights() were replaced by the training
 *     drivers in train.cpp.
 */

#pragma once

#include "common.hpp"
#include "dataset.hpp"
#include "activation.hpp"

/// [CSC746] Shape of one weight matrix: it maps layer l (cols neurons, incl. bias)
/// to the non-bias neurons of layer l + 1 (rows neurons).
struct layer_shape
{
    int rows;
    int cols;
    size_t offset;      /// Offset of row 0 inside nn::wflat (in doubles)
};

/**
 * Implements a Multi Layer Perceptron model.
 *
 * The neural network works with sigmoid
 * activation function and Mean Squared
 * Error loss function. However, there
 * is potential for support of various
 * activation and loss functions.
 */
class nn
{
public:
    double** z = nullptr, ** a = nullptr, ** delta = nullptr, *** weights = nullptr;

    std::vector<int> layers;

    /// [CSC746] contiguous parameter storage
    double* wflat = nullptr;
    size_t n_weights = 0;
    std::vector<layer_shape> shape;

    /// [CSC746] run-time replacements for N_THREADS and LEARNING_RATE
    int n_threads = 1;
    double learning_rate = 0.1;

    void set_layers(const std::vector<int>& l);
    void set_z(const std::vector<int>& l);
    void set_a(const std::vector<int>& l);
    void set_delta(const std::vector<int>& l);
    void set_weights(const std::vector<int>& l, const double min, const double max, unsigned seed);
    void compile(const std::vector<int>& l, const double min, const double max, unsigned seed);
    void zero_grad(double* (&X));
    void forward(void);
    void back_propagation(double* (&Y));
    void optimize(void);
    int get_label(double* (&y_pred));
    int predict(double* (&X));
    double mse_loss(double* (&Y), int dim);
    int accuracy(double* (&Y), int dim);
    void summary(void);

    /// [CSC746] helpers
    double* row(int l, int j) { return wflat + shape[l].offset + (size_t)j * shape[l].cols; }
    const double* row(int l, int j) const { return wflat + shape[l].offset + (size_t)j * shape[l].cols; }
    int n_matrices() const { return (int)shape.size(); }
    double checksum(double* sum_sq = nullptr) const;

    nn()
    {

    }

    ~nn()
    {
        if (layers.empty()) return;
        for (size_t i = 0; i < layers.size(); i += 1)
        {
            delete[] z[i];
            delete[] a[i];
        }
        delete[] z;
        delete[] a;
        for (size_t i = 0; i < layers.size() - 1; i += 1)
        {
            delete[] delta[i];
        }
        delete[] delta;
        for (size_t i = 0; i + 1 < layers.size(); i += 1)
        {
            delete[] weights[i];                /// [CSC746] rows point into wflat, so only the row-pointer arrays are freed
        }
        delete[] weights;
        free(wflat);

        layers.clear();
        layers.shrink_to_fit();
    }
};
