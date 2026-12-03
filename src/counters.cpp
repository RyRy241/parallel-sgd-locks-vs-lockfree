/**
 * counters.cpp  [CSC746, new file]
 *
 * PAPI wrapper. Without -DUSE_PAPI every function is a no-op.
 */

#include "counters.hpp"
#include "common.hpp"

/// Event names verified against the libpfm4 table for amd64_fam19h_zen3
/// (the PMU PAPI uses on Perlmutter's AMD EPYC 7763). Zen 3 has 6 core counters.
///   CYCLES_NOT_IN_HALT                                  core cycles
///   CORE_TO_L2_CACHEABLE_REQUEST_ACCESS_STATUS:LS_RD_BLK_C   data requests that miss L2
///   ANY_DATA_CACHE_FILLS_FROM_SYSTEM:MEM_IO_LCL         L1D fills from DRAM in the same socket
///   ANY_DATA_CACHE_FILLS_FROM_SYSTEM:MEM_IO_RMT         L1D fills from DRAM in the other socket
///   DEMAND_DATA_CACHE_FILLS_FROM_SYSTEM:EXT_CACHE_LCL   fills from another CCX's cache, same socket
///   DEMAND_DATA_CACHE_FILLS_FROM_SYSTEM:EXT_CACHE_RMT   fills from a cache in the other socket
const char* DEFAULT_PAPI_EVENTS =
    "CYCLES_NOT_IN_HALT,"
    "CORE_TO_L2_CACHEABLE_REQUEST_ACCESS_STATUS:LS_RD_BLK_C,"
    "ANY_DATA_CACHE_FILLS_FROM_SYSTEM:MEM_IO_LCL,"
    "ANY_DATA_CACHE_FILLS_FROM_SYSTEM:MEM_IO_RMT,"
    "DEMAND_DATA_CACHE_FILLS_FROM_SYSTEM:EXT_CACHE_LCL,"
    "DEMAND_DATA_CACHE_FILLS_FROM_SYSTEM:EXT_CACHE_RMT";

static std::vector<std::string> g_names;

const std::vector<std::string>& counters_names(void) { return g_names; }

#ifdef USE_PAPI

#include <papi.h>
#include <pthread.h>

static std::vector<int> g_codes;
static thread_local int t_eventset = PAPI_NULL;
static thread_local bool t_ready = false;

bool counters_init(void)
{
    int rc = PAPI_library_init(PAPI_VER_CURRENT);
    if (rc != PAPI_VER_CURRENT)
    {
        std::cerr << "[papi] PAPI_library_init failed: " << PAPI_strerror(rc) << "\n";
        return false;
    }
    rc = PAPI_thread_init(pthread_self);
    if (rc != PAPI_OK)
    {
        std::cerr << "[papi] PAPI_thread_init failed: " << PAPI_strerror(rc) << "\n";
        return false;
    }

    const char* env = getenv("NN_PAPI_EVENTS");
    std::string list = (env != nullptr && env[0] != '\0') ? env : DEFAULT_PAPI_EVENTS;

    // Translate names to codes, then keep only the events that fit together in one event set.
    int probe = PAPI_NULL;
    if (PAPI_create_eventset(&probe) != PAPI_OK)
    {
        std::cerr << "[papi] could not create an event set\n";
        return false;
    }
    size_t pos = 0;
    while (pos <= list.size())
    {
        size_t comma = list.find(',', pos);
        std::string name = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = (comma == std::string::npos) ? list.size() + 1 : comma + 1;
        if (name.empty()) continue;
        int code = 0;
        rc = PAPI_event_name_to_code(name.c_str(), &code);
        if (rc != PAPI_OK)
        {
            std::cerr << "[papi] skipping unknown event " << name << " (" << PAPI_strerror(rc) << ")\n";
            continue;
        }
        rc = PAPI_add_event(probe, code);
        if (rc != PAPI_OK)
        {
            std::cerr << "[papi] skipping event " << name << " (" << PAPI_strerror(rc) << ")\n";
            continue;
        }
        g_codes.push_back(code);
        g_names.push_back(name);
    }
    PAPI_cleanup_eventset(probe);
    PAPI_destroy_eventset(&probe);
    if (g_codes.empty())
    {
        std::cerr << "[papi] no usable events; counters are off\n";
        return false;
    }
    return true;
}

void counters_thread_start(void)
{
    if (g_codes.empty()) return;
    if (!t_ready)
    {
        PAPI_register_thread();
        t_eventset = PAPI_NULL;
        if (PAPI_create_eventset(&t_eventset) != PAPI_OK) return;
        for (int code : g_codes)
        {
            PAPI_add_event(t_eventset, code);
        }
        t_ready = true;
    }
    int rc = PAPI_start(t_eventset);
    if (rc != PAPI_OK)
    {
        #pragma omp critical(papi_msg)
        std::cerr << "[papi] PAPI_start failed on thread " << omp_get_thread_num() << ": " << PAPI_strerror(rc) << "\n";
    }
}

void counters_thread_stop(std::vector<long long>& out)
{
    if (g_codes.empty() || !t_ready) return;
    std::vector<long long> v(g_codes.size(), 0);
    if (PAPI_stop(t_eventset, v.data()) != PAPI_OK) return;
    out.resize(g_codes.size(), 0);
    for (size_t i = 0; i < v.size(); i += 1)
    {
        out[i] += v[i];
    }
}

#else   // no PAPI: stubs

bool counters_init(void)
{
    std::cerr << "[papi] this binary was built without PAPI (rebuild with `make USE_PAPI=1`)\n";
    return false;
}

void counters_thread_start(void) {}
void counters_thread_stop(std::vector<long long>&) {}

#endif
