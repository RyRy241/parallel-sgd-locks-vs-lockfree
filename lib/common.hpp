
/**
 * common.hpp
 *
 * In this header file, we define the constants
 * used throughout the project. We also
 * include all the header files necessary to
 * make the implementation work.
 *
 * [CSC746] Changes from upstream (AndreasKaratzas/neural-network):
 *   - EPOCHS, N_THREADS, LEARNING_RATE and the dataset paths are no longer
 *     compile-time constants. They are run-time options (see parser.cpp).
 *   - Added <string>, <cstdint> and <memory> for the new training drivers.
 */

#pragma once

#include <cmath>                            /// ceil()
#include <array>                            /// std::array
#include <cerrno>                           /// EINVAL
#include <random>                           /// std::random
#include <vector>                           /// std::vector
#include <limits>                           /// std::numeric_limits
#include <cstdio>                           /// printf()
#include <cstring>                          /// memmove()
#include <iomanip>                          /// std::setw
#include <fstream>                          /// std::ostream
#include <cassert>                          /// assert()
#include <cstdlib>                          /// system()
#include <iostream>                         /// std::cout
#include <stdexcept>                        /// std::runtime_error
#include <algorithm>                        /// std::fill_n
#include <inttypes.h>                       /// intptr_t
#include <string>                           /// [CSC746] std::string
#include <cstdint>                          /// [CSC746] fixed-width integers
#include <memory>                           /// [CSC746] smart pointers

#include <omp.h>                            /// OpenMP Multiprocessing Programming Framework

#define array_sizeof(type) ((char *)(&type+1)-(char*)(&type))
                                            /// Macro that computes the size of an array

constexpr int N_ACTIVATIONS = 2;            /// Declares the number of neuron activation functions declared in the project
constexpr int CLI_WINDOW_WIDTH = 50;        /// Defines the length of the progress bar for the project's CLI
constexpr int MNIST_CLASSES = 10;           /// Declares the number of classes found in the MNIST dataset
constexpr double MNIST_TRAIN = 60000.0;     /// Declares the number of training examples found in the MNIST dataset
constexpr double MNIST_TEST = 10000.0;      /// Declares the number of evaluation examples found in the MNIST dataset
constexpr double EXP = 2.718282;            /// Defines the exponential constant `e` (upstream value, kept so results match the original code)
constexpr double MNIST_MAX_VAL = 255.0;     /// Defines max value found in the input subset of theMNIST dataset

constexpr size_t CACHE_LINE = 64;           /// [CSC746] Cache-line size in bytes, used for alignment and padding

/// [CSC746] Set by --quiet. When true, progress bars and per-epoch banners are not printed.
extern bool g_quiet;
