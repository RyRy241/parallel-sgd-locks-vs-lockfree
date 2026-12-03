#include "parser.hpp"
#include "neural.hpp"
#include "interface.hpp"
#include "train.hpp"
#include "counters.hpp"

bool g_quiet = false;                                                                               /// [CSC746] set by --quiet

/**
 * Implements the driver for the Neural Network.
 *
 * @param[in] argc number of user arguments
 * @param[in] argv vector of user arguments
 *
 * @return 0, if the executable was terminated normally
 *
 * @note    [CSC746] The driver now reads its settings from the command line (see usage()),
 *          trains with the selected parallel mode, and evaluates the test set after every epoch.
 *          Example:
 *              OMP_PLACES=cores OMP_PROC_BIND=close ./nn.out --mode hogwild --threads 16 --epochs 2
 */
int main(int argc, char* argv[])
{
    std::vector<int> vec;
    Config cfg;

    parse_arguments(argc, argv, vec, cfg);                                                          /// Parses user arguments

    dataset TRAIN(MNIST_CLASSES, MNIST_TRAIN);                                                      /// Declares training data subset
    dataset TEST(MNIST_CLASSES, MNIST_TEST);                                                        /// Declares evaluation data subset

    const double load_start = omp_get_wtime();
    TRAIN.load(cfg.train_path, 0, MNIST_MAX_VAL);                                                   /// Initializes training data subset
    TEST.load(cfg.test_path, 1, MNIST_MAX_VAL);                                                     /// Initializes evaluation data subset
    if (cfg.train_limit > 0)
    {
        TRAIN.truncate((int)cfg.train_limit);                                                       /// [CSC746] weak scaling uses a prefix of the training set
    }
    const double load_time = omp_get_wtime() - load_start;

    if (TRAIN.dimensions != vec.front() - 1)
    {
        std::cerr << "the data has " << TRAIN.dimensions << " inputs but the network expects " << vec.front() - 1 << "\n";
        return 1;
    }

    if (cfg.papi && !counters_init())
    {
        cfg.papi = false;                                                                           /// [CSC746] keep running without counters
    }

    nn fcn;                                                                                         /// Declares the image of the neural network
    fcn.compile(vec, -1.0, 1.0, cfg.seed);                                                          /// Initializes the neural network's image
    fcn.n_threads = cfg.threads;
    fcn.learning_rate = cfg.lr;
    fcn.summary();                                                                                  /// Prints model structure

    if (!g_quiet)
    {
        std::cout << "\nmode " << mode_name(cfg.mode) << " | threads " << cfg.threads
                  << " | epochs " << cfg.epochs << " | lr " << cfg.lr;
        if (cfg.mode == Mode::reduction) std::cout << " | batch " << cfg.batch;
        std::cout << " | train " << TRAIN.samples << " | test " << TEST.samples
                  << " | weights " << fcn.n_weights
                  << " | " << flops_per_example(fcn) / 1e6 << " MFLOP/example"
                  << " | data loaded in " << std::setprecision(3) << load_time << " s\n"
                  << "OMP_PROC_BIND=" << (getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "unset")
                  << " OMP_PLACES=" << (getenv("OMP_PLACES") ? getenv("OMP_PLACES") : "unset")
                  << " | places " << omp_get_num_places() << "\n" << std::endl;
    }

    return run_training(fcn, TRAIN, TEST, cfg);                                                     /// Trains, evaluates and reports
}
