#!/bin/bash
# Lists the counter events this project uses, as PAPI sees them on a
# Perlmutter CPU node. Run it on a compute node, for example:
#     salloc -C cpu -q interactive -N 1 -t 00:05:00
#     module load papi
#     bash scripts/perlmutter/papi_check.sh
# If an event name differs, put the right names in NN_PAPI_EVENTS before
# running job_counters.sh, e.g.
#     export NN_PAPI_EVENTS="CYCLES_NOT_IN_HALT,..."
module load papi 2>/dev/null
echo "== PAPI version and counters"
papi_avail | grep -E "PAPI version|Number Hardware Counters|Vendor|Model"
for e in CYCLES_NOT_IN_HALT CORE_TO_L2_CACHEABLE_REQUEST_ACCESS_STATUS \
         ANY_DATA_CACHE_FILLS_FROM_SYSTEM DEMAND_DATA_CACHE_FILLS_FROM_SYSTEM; do
    echo "== $e"
    papi_native_avail -e "$e" 2>&1 | grep -E "Event name|:LS_RD_BLK_C|:MEM_IO_LCL|:MEM_IO_RMT|:EXT_CACHE_LCL|:EXT_CACHE_RMT|not found|error" | head -12
done
echo "== check that the default list fits in one event set"
papi_event_chooser NATIVE CYCLES_NOT_IN_HALT \
    CORE_TO_L2_CACHEABLE_REQUEST_ACCESS_STATUS:LS_RD_BLK_C \
    ANY_DATA_CACHE_FILLS_FROM_SYSTEM:MEM_IO_LCL ANY_DATA_CACHE_FILLS_FROM_SYSTEM:MEM_IO_RMT \
    DEMAND_DATA_CACHE_FILLS_FROM_SYSTEM:EXT_CACHE_LCL 2>&1 | tail -3
