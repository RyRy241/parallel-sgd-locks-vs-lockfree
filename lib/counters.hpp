/**
 * counters.hpp  [CSC746, new file]
 *
 * Optional hardware counters through PAPI. Build with `make USE_PAPI=1`
 * (on Perlmutter: `module load papi` first) and run with --papi.
 *
 * The events are read from the environment variable NN_PAPI_EVENTS
 * (comma-separated). Events the machine does not have are skipped with a
 * warning, so a wrong name never stops a run. scripts/perlmutter/papi_check.sh
 * prints the event names available on a Perlmutter CPU node.
 *
 * Each thread counts only its own events; the training code starts the
 * counters at the beginning of a training segment and stops them at the end,
 * so evaluation is never counted. The per-thread values are summed.
 */

#pragma once

#include <string>
#include <vector>

/// Default events: cycles, L2 data-cache misses, and the AMD Zen 3 events
/// that count demand data-cache fills by source (local DRAM, remote DRAM,
/// another CCX in the same socket, a cache in the other socket).
extern const char* DEFAULT_PAPI_EVENTS;

/// Call once from the main thread. Returns false (and prints why) when PAPI
/// is not compiled in or cannot be initialized.
bool counters_init(void);

/// Names of the events that were accepted (empty if counters are off).
const std::vector<std::string>& counters_names(void);

/// Called by every thread inside a parallel region.
void counters_thread_start(void);
/// Stops this thread's counters and adds the values to `out` (size = number of events).
void counters_thread_stop(std::vector<long long>& out);
