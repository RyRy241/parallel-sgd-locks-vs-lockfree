
#include "neural.hpp"

/**
 * This function pools the element with the maximum value from the
 * predictions vector.
 *
 * @param[in, out] y_pred the predictions vector
 *
 * @return the index of the element with the maximum value
 * 
 * @note Although passed by reference, `y_pred` is not altered.
 */
int nn::get_label(double* (&y_pred))
{
    int label = 0;                                      /// [CSC746] initialized
    double max_val = -2.0;

    for (int i = 0; i < layers[layers.size() - 1]; i += 1)
    {
        if (y_pred[i] > max_val)
        {
            max_val = y_pred[i];
            label = i;
        }
    }

    return label;
}

/**
 * Uses model to make predictions using custom inputs.
 * 
 * @param[in, out] X the input to be given to the model
 * 
 * @return the predicted class with respect to the given input
 * 
 * @note Although passed by reference, the `X` placeholder is not altered.
 */
int nn::predict(double* (&X))
{
    zero_grad(X);
    forward();
    return get_label(a[layers.size() - 1]);
}

/**
 * Initializes model structure.
 * 
 * @param[in] l the vector containing the model's structure
 */
void nn::set_layers(const std::vector<int>& l)
{
    for (auto& elem : l)
    {
        layers.push_back(elem);
    }
}

/**
 * Allocates memory space for the dynamic matrix that contains the neurons' unfiltered value.
 *
 * @param[in, out] l the neural network layer structure vector
 *
 * @note    The `z` container for each neuron `i` in layer a `u` holds the sum given by the
 *          formula:
 *          \sum_j^L{synapse_{i, j} * value_{j}}, where synapse is the numerical weight
 *          of the synapse between neuron `i`, `j` and the value of `j` is the filtered
 *          output of that neuron and `L` is the number of neurons found in layer `u - 1`.
 *          The filter refers to the activation function used to 'activate' the neurons
 *          in the neural network.
 */
void nn::set_z(const std::vector<int>& l)
{
    z = new double* [l.size()];
    for (int i = 0; i < l.size(); i += 1)
    {
        z[i] = new double[l[i]];
    }
}

/**
 * Allocates memory space for the dynamic matrix that contains the neurons' filtered value.
 *
 * @param[in, out] l the neural network layer structure vector
 *
 * @note    The `a` container for each neuron `i` in layer `l` holds the sum given by the
 *          formula:
 *          f{(z_i)}, \forall i \in `l`, where f is the chosen activation function for every
 *          neuron i the model.
 */
void nn::set_a(const std::vector<int>& l)
{
    a = new double* [l.size()];
    for (int i = 0; i < l.size(); i += 1)
    {
        a[i] = new double[l[i]];
    }
}

/**
 * Allocates memory space for the dynamic matrix that contains the neurons' error.
 *
 * @param[in, out] l the neural network layer structure vector
 */
void nn::set_delta(const std::vector<int>& l)
{
    delta = new double* [l.size() - 1];
    for (int i = 1; i < l.size(); i += 1)
    {
        delta[i - 1] = new double[l[i]];
    }
}

/**
 * Sets model's weights of synapses.
 * 
 * @param[in] l the neural network layer structure vector
 * @param[in] min the minimum weight of a synapse
 * @param[in] max the maximum weight of a synapse
 * @param[in] seed [CSC746] fixed seed for the Mersenne Twister (was std::random_device)
 *
 * @note    [CSC746] All weights are stored in one contiguous 64-byte-aligned block.
 *          `weights[i - 1][j]` points to row j of matrix i - 1 inside that block, so the
 *          upstream indexing `weights[i - 1][j][k]` still works. The values are drawn
 *          in exactly the same order as upstream (layer by layer, row by row).
 */
void nn::set_weights(const std::vector<int>& l, const double min, const double max, unsigned seed)
{
    std::mt19937 gen(seed);                                             /// [CSC746] Seeds mersenne twister with a fixed seed
    std::uniform_real_distribution<> dist(min, max);                    /// Distribute results between `min` and `max` inclusive

    shape.clear();
    n_weights = 0;
    for (size_t i = 1; i < l.size(); i += 1)                            /// [CSC746] Compute the layout of every weight matrix
    {
        layer_shape s;
        s.rows = (i < l.size() - 1) ? l[i] - 1 : l[i];                  /// Hidden layers have a bias neuron with no incoming synapses
        s.cols = l[i - 1];
        s.offset = n_weights;
        n_weights += (size_t)s.rows * s.cols;
        shape.push_back(s);
    }

    size_t bytes = ((n_weights * sizeof(double) + CACHE_LINE - 1) / CACHE_LINE) * CACHE_LINE;
    wflat = (double*)aligned_alloc(CACHE_LINE, bytes);                  /// [CSC746] One aligned block for all weights
    if (wflat == nullptr)
    {
        throw std::runtime_error("could not allocate the weight block");
    }

    weights = new double** [l.size() - 1];                              /// Allocates memory for the weights container
    for (size_t i = 0; i < shape.size(); i += 1)
    {
        weights[i] = new double* [shape[i].rows];                       /// Row pointers into the flat block
        for (int j = 0; j < shape[i].rows; j += 1)
        {
            weights[i][j] = row((int)i, j);
            for (int k = 0; k < shape[i].cols; k += 1)
            {
                weights[i][j][k] = dist(gen);                           /// Uses random generator to initialize synapse
            }
        }
    }
}

void nn::compile(const std::vector<int>& l, const double min, const double max, unsigned seed)
{
    set_layers(l);
    set_z(l);
    set_a(l);
    set_delta(l);
    set_weights(l, min, max, seed);
}

/**
 * [CSC746] Returns the sum of all weights (and optionally the sum of squares).
 * Used by the correctness tests to compare versions bit for bit.
 */
double nn::checksum(double* sum_sq) const
{
    double s = 0.0, s2 = 0.0;
    for (size_t i = 0; i < n_weights; i += 1)
    {
        s += wflat[i];
        s2 += wflat[i] * wflat[i];
    }
    if (sum_sq != nullptr)
    {
        *sum_sq = s2;
    }
    return s;
}

/**
 * Clears the past values computed created during feed forward and/or back propagation processes.
 *
 * @param[in, out] X a vector that has been initialized with a random sample from the training data subset
 *
 * @note This function is called upon both training and evaluation. That's why it also clears past values of the `delta` container.
 */
void nn::zero_grad(double* (&X))
{
    for (int j = 0; j < layers[0] - 1; j += 1)                          /// Prepare - initialize input layer
    {
        z[0][j] = X[j];
        a[0][j] = X[j];
    }
    z[0][layers[0] - 1] = 1.0;
    a[0][layers[0] - 1] = 1.0;

    for (int i = 1; i < layers.size() - 1; i += 1)                      /// Prepare - initialize hidden layers
    {
        for (int j = 0; j < layers[i] - 1; j += 1)
        {
            z[i][j] = 0.0;
            a[i][j] = 0.0;
            delta[i - 1][j] = 0.0;
        }
        z[i][layers[i] - 1] = 1.0;
        a[i][layers[i] - 1] = 1.0;
        delta[i - 1][layers[i] - 1] = 0.0;
    }

    for (int j = 0; j < layers[layers.size() - 1]; j += 1)              /// Prepare - initialize output layer
    {
        z[layers.size() - 1][j] = 0.0;
        a[layers.size() - 1][j] = 0.0;
        delta[layers.size() - 2][j] = 0.0;
    }
}

/**
 * Prints Neural Network layer structure.
 */
void nn::summary(void)
{
    int l = 0;
    if (g_quiet) return;                                                /// [CSC746] --quiet
    
    std::string s(CLI_WINDOW_WIDTH + 10, '-');

    std::cout << "\n\nNeural Network Summary:\t\t[f := Sigmoid]\n" << s << std::endl;
    
    for (auto& elem : layers)
    {
        std::cout << "Layer [" << ++l << "]\t" << std::setw(4) << elem << " neurons\n";
    }
}
