
#include "parser.hpp"

/**
 * Converts a string argument to integer.
 *
 * @param[in] argv the string to convert
 *
 * @return the integer that corresponds to that string
 *
 * @note    Visual studio has marked the `sscanf()` as deprecated routine.
 *          However, this is just for Windows OS.
 */
int parse_integer(char* argv)
{
    int intvar;

    if (sscanf(argv, "%d", &intvar) != 1)
    {
        fprintf(stderr, "error - not an integer");
    }

    return intvar;
}

/**
 * Parses all user arguments and initializes all necessary project attributes, such as the model's hyperparameters.
 *
 * @param[in] argc the number of user arguments
 * @param[in] argv the vector of the user arguments
 * @param[in, out] vec the container to be given the neural network's structure
 * @param[in, out] cfg [CSC746] the training options
 *
 * @note    [CSC746] Upstream options: -i, -h (repeatable), -o. New long options are listed in usage().
 *          Without -i/-h/-o the network is 784-256-128-10.
 */
void parse_arguments(int argc, char* argv[], std::vector<int>& vec, Config& cfg)
{
    char* filename = argv[0];
    auto need = [&](int i) -> std::string
    {
        if (i + 1 >= argc)
        {
            std::cerr << "missing value for " << argv[i] << "\n";
            usage(filename);
        }
        return std::string(argv[i + 1]);
    };

    for (int i = 1; i < argc; i += 1)
    {
        std::string opt = argv[i];
        if (opt == "-i" || opt == "-h")                                         /// Input layer or one hidden layer (upstream adds the bias neuron)
        {
            vec.push_back(std::stoi(need(i)) + 1);
            i += 1;
        }
        else if (opt == "-o")                                                   /// Output layer (no bias neuron)
        {
            vec.push_back(std::stoi(need(i)));
            i += 1;
        }
        else if (opt == "--mode")
        {
            if (!parse_mode(need(i), cfg.mode))
            {
                std::cerr << "unknown mode " << argv[i + 1] << "\n";
                usage(filename);
            }
            i += 1;
        }
        else if (opt == "--threads") { cfg.threads = std::stoi(need(i)); i += 1; }
        else if (opt == "--epochs") { cfg.epochs = std::stoi(need(i)); i += 1; }
        else if (opt == "--lr") { cfg.lr = std::stod(need(i)); i += 1; }
        else if (opt == "--batch") { cfg.batch = std::stoi(need(i)); i += 1; }
        else if (opt == "--seed") { cfg.seed = (unsigned)std::stoul(need(i)); i += 1; }
        else if (opt == "--train") { cfg.train_path = need(i); i += 1; }
        else if (opt == "--test") { cfg.test_path = need(i); i += 1; }
        else if (opt == "--train-limit") { cfg.train_limit = std::stol(need(i)); i += 1; }
        else if (opt == "--target") { cfg.target = std::stod(need(i)); i += 1; }
        else if (opt == "--stop-at-target") { cfg.stop_at_target = true; }
        else if (opt == "--evals-per-epoch") { cfg.evals_per_epoch = std::stoi(need(i)); i += 1; }
        else if (opt == "--no-eval") { cfg.eval = false; }
        else if (opt == "--out") { cfg.out_csv = need(i); i += 1; }
        else if (opt == "--tag") { cfg.tag = need(i); i += 1; }
        else if (opt == "--rep") { cfg.rep = std::stoi(need(i)); i += 1; }
        else if (opt == "--papi") { cfg.papi = true; }
        else if (opt == "--quiet") { g_quiet = true; }
        else if (opt == "--help") { usage(filename); }
        else
        {
            std::cerr << "unknown option " << opt << "\n";
            usage(filename);                                                    /// If given option is invalid, the program prints the usage and terminates execution
        }
    }

    if (vec.empty())
    {
        vec = { 785, 257, 129, 10 };                                            /// [CSC746] default 784-256-128-10 (+1 bias neuron on input and hidden layers)
    }
    if (vec.size() < 3)
    {
        std::cerr << "the network needs -i, at least one -h, and -o\n";
        usage(filename);
    }
    if (cfg.threads < 1 || cfg.epochs < 1 || cfg.batch < 1 || cfg.evals_per_epoch < 1)
    {
        std::cerr << "--threads, --epochs, --batch and --evals-per-epoch must be positive\n";
        usage(filename);
    }
    if (cfg.mode == Mode::serial && cfg.threads != 1)
    {
        std::cerr << "note: --mode serial always uses 1 thread\n";
        cfg.threads = 1;
    }
}
