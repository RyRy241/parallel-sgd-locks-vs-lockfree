/**
 * parser.hpp
 *
 * In this header file, we define the
 * functions that parse the user's
 * command-line arguments.
 *
 * [CSC746] parse_arguments() now also fills a Config with the training options
 * (mode, threads, epochs, learning rate, ...). The upstream -i/-h/-o options
 * for the layer sizes are unchanged.
 */

#pragma once

#include "interface.hpp"
#include "train.hpp"

int parse_integer(char* argv);
void parse_arguments(int argc, char* argv[], std::vector<int>& vec, Config& cfg);
