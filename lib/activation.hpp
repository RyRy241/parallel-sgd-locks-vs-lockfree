/**
 * Activation.hpp
 *
 * In this header file, we define
 * all neuron activation functions.
 * Specifically, there is an
 * implementation of the sigmoid
 * and the ReLU activation function.
 * There are also the corresponding
 * derivatives of those functions
 * to be used during neuron error
 * computation (back propagation
 * algorithm).
 *
 * [CSC746] The upstream Taylor-series `double exp(double)` was renamed to
 * `taylor_exp`. Under its old name it replaced the C library's exp() for the
 * whole program (symbol interposition), which could silently change any other
 * code that calls exp().
 */

#pragma once

#include "common.hpp"

double taylor_exp(double x);
double sigmoid(double x);
double fast_sigmoid(double x);
double sig_derivative(double x);
double relu(double x);
double rel_derivative(double x);
