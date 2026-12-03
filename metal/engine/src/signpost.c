#include <os/log.h>
#include <os/signpost.h>
#include <stdint.h>

static os_log_t g_log = NULL;

static inline os_log_t get_log(void) {
    if (__builtin_expect(g_log == NULL, 0)) {
        g_log = os_log_create("com.warpspec.metal", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    }
    return g_log;
}

uint64_t ws_signpost_id_gen(void) {
    return (uint64_t)os_signpost_id_generate(get_log());
}

// Phase codes:
// 0 = level, 1 = expand, 2 = handover, 3 = dedup, 4 = launch_wait,
// 5 = filter, 6 = partition, 7 = sort_merge, 8 = digest, 9 = build
void ws_signpost_begin(uint32_t phase, uint64_t sid, uint64_t depth, uint64_t count) {
    os_log_t log = get_log();
    os_signpost_id_t id = (os_signpost_id_t)sid;
    switch (phase) {
        case 0: os_signpost_interval_begin(log, id, "bfs_level", "depth=%llu width=%llu", depth, count); break;
        case 1: os_signpost_interval_begin(log, id, "expand", "depth=%llu items=%llu", depth, count); break;
        case 2: os_signpost_interval_begin(log, id, "handover", "depth=%llu items=%llu", depth, count); break;
        case 3: os_signpost_interval_begin(log, id, "dedup", "depth=%llu items=%llu", depth, count); break;
        case 4: os_signpost_interval_begin(log, id, "launch_wait", "depth=%llu items=%llu", depth, count); break;
        case 5: os_signpost_interval_begin(log, id, "gpu_filter", "depth=%llu items=%llu", depth, count); break;
        case 6: os_signpost_interval_begin(log, id, "partition", "depth=%llu items=%llu", depth, count); break;
        case 7: os_signpost_interval_begin(log, id, "sort_merge", "depth=%llu items=%llu", depth, count); break;
        case 8: os_signpost_interval_begin(log, id, "digest", "depth=%llu items=%llu", depth, count); break;
        case 9: os_signpost_interval_begin(log, id, "shader_build", "depth=%llu items=%llu", depth, count); break;
        default: break;
    }
}

void ws_signpost_end(uint32_t phase, uint64_t sid, uint64_t depth, uint64_t count) {
    os_log_t log = get_log();
    os_signpost_id_t id = (os_signpost_id_t)sid;
    switch (phase) {
        case 0: os_signpost_interval_end(log, id, "bfs_level", "depth=%llu next=%llu", depth, count); break;
        case 1: os_signpost_interval_end(log, id, "expand", "depth=%llu out=%llu", depth, count); break;
        case 2: os_signpost_interval_end(log, id, "handover", "depth=%llu out=%llu", depth, count); break;
        case 3: os_signpost_interval_end(log, id, "dedup", "depth=%llu added=%llu", depth, count); break;
        case 4: os_signpost_interval_end(log, id, "launch_wait", "depth=%llu out=%llu", depth, count); break;
        case 5: os_signpost_interval_end(log, id, "gpu_filter", "depth=%llu kept=%llu", depth, count); break;
        case 6: os_signpost_interval_end(log, id, "partition", "depth=%llu out=%llu", depth, count); break;
        case 7: os_signpost_interval_end(log, id, "sort_merge", "depth=%llu added=%llu", depth, count); break;
        case 8: os_signpost_interval_end(log, id, "digest", "depth=%llu count=%llu", depth, count); break;
        case 9: os_signpost_interval_end(log, id, "shader_build", "depth=%llu count=%llu", depth, count); break;
        default: break;
    }
}
