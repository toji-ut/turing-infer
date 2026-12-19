// CUPTI activity recorder, loaded by the CUDA driver through CUDA_INJECTION64_PATH.
// Writes one CSV row per kernel or memory copy: kind,start_ns,end_ns,bytes,copy_kind,graph_node,name
//
// Build:  g++-13 -O2 -shared -fPIC tools/cupti_trace.cpp -o target/cupti_trace.so -lcupti
// Use:    CUDA_INJECTION64_PATH=$PWD/target/cupti_trace.so CUPTI_TRACE_OUT=trace.csv PROGRAM ...
// Read:   scripts/analyze_trace.py (decoding) or scripts/analyze_prompt_trace.py (prompts)
//
// Needed because Ubuntu's nsight-systems package lacks the importer that converts .qdstrm files.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>

static FILE* out;
static std::mutex mtx;
static constexpr size_t BUF = 8 << 20;

static void check(CUptiResult r, const char* what) {
    if (r == CUPTI_SUCCESS) return;
    const char* msg = nullptr;
    cuptiGetResultString(r, &msg);
    fprintf(stderr, "cupti_trace: %s failed: %s\n", what, msg ? msg : "?");
}

static void CUPTIAPI requested(uint8_t** buf, size_t* size, size_t* max_records) {
    *buf = static_cast<uint8_t*>(aligned_alloc(8, BUF));
    *size = BUF;
    *max_records = 0;
}

static void CUPTIAPI completed(CUcontext ctx, uint32_t stream, uint8_t* buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> lock(mtx);
    CUpti_Activity* rec = nullptr;
    while (cuptiActivityGetNextRecord(buf, valid, &rec) == CUPTI_SUCCESS) {
        if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto* k = reinterpret_cast<CUpti_ActivityKernel9*>(rec);
            fprintf(out, "K,%llu,%llu,0,0,%d,%s\n", (unsigned long long)k->start,
                    (unsigned long long)k->end, k->graphNodeId != 0, k->name);
        } else if (rec->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto* c = reinterpret_cast<CUpti_ActivityMemcpy5*>(rec);
            fprintf(out, "C,%llu,%llu,%llu,%d,0,memcpy\n", (unsigned long long)c->start,
                    (unsigned long long)c->end, (unsigned long long)c->bytes, (int)c->copyKind);
        }
    }
    size_t dropped = 0;
    cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped);
    if (dropped) fprintf(stderr, "cupti_trace: dropped %zu records\n", dropped);
    free(buf);
}

static void finish() {
    check(cuptiActivityFlushAll(1), "flush");
    std::lock_guard<std::mutex> lock(mtx);
    fflush(out);
}

extern "C" int InitializeInjection() {
    const char* path = getenv("CUPTI_TRACE_OUT");
    out = fopen(path ? path : "cupti_trace.csv", "w");
    if (!out) return 0;
    check(cuptiActivityRegisterCallbacks(requested, completed), "register callbacks");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "enable kernels");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY), "enable copies");
    atexit(finish);
    return 1;
}
