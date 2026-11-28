#include <string>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <thread>
#include <chrono>

#define CHECK(call) do {                             \
    cudaError_t err = (call);                        \
    if (err != cudaSuccess) {                        \
        fprintf(stderr, "%s: %s\n", #call,           \
                cudaGetErrorString(err));            \
        exit(1);                                     \
    }                                                \
} while (0)

constexpr int THREADS = 128;
#ifndef PROBE_LOOPS
#define PROBE_LOOPS 128
#endif

constexpr int LOOPS = PROBE_LOOPS;
constexpr int CHAINS = 4;

template<class T>
struct Acc {
    T x, y, z, w;
};

#define FP_STEP(NAME, TYPES, AV, BV)                 \
struct NAME {                                        \
    using T = float;                                 \
    static constexpr int K = 32;                     \
    __device__ __forceinline__                       \
    static void step(Acc<T>& c) {                    \
        unsigned a = AV, b = BV;                     \
        asm volatile(                                \
            "mma.sync.aligned.m16n8k32.row.col."      \
            TYPES                                    \
            " {%0,%1,%2,%3}, "                       \
            "{%4,%4,%4,%4}, {%5,%5}, "               \
            "{%0,%1,%2,%3};"                         \
            : "+f"(c.x), "+f"(c.y),                  \
              "+f"(c.z), "+f"(c.w)                   \
            : "r"(a), "r"(b));                       \
    }                                                \
};

FP_STEP(E4E4, "f32.e4m3.e4m3.f32",
        0x38383838u, 0x38383838u)

FP_STEP(E4E5, "f32.e4m3.e5m2.f32",
        0x38383838u, 0x3c3c3c3cu)

FP_STEP(E5E4, "f32.e5m2.e4m3.f32",
        0x3c3c3c3cu, 0x38383838u)

FP_STEP(E5E5, "f32.e5m2.e5m2.f32",
        0x3c3c3c3cu, 0x3c3c3c3cu)

#define INT_STEP(NAME, SHAPE, TYPES, KK, VALUE)       \
struct NAME {                                        \
    using T = int;                                   \
    static constexpr int K = KK;                     \
    __device__ __forceinline__                       \
    static void step(Acc<T>& c) {                    \
        unsigned a = VALUE, b = VALUE;               \
        asm volatile(                                \
            "mma.sync.aligned." SHAPE ".row.col."    \
            TYPES                                    \
            " {%0,%1,%2,%3}, "                       \
            "{%4,%4,%4,%4}, {%5,%5}, "               \
            "{%0,%1,%2,%3};"                         \
            : "+r"(c.x), "+r"(c.y),                  \
              "+r"(c.z), "+r"(c.w)                   \
            : "r"(a), "r"(b));                       \
    }                                                \
};

INT_STEP(I4, "m16n8k64",
         "satfinite.s32.s4.s4.s32",
         64, 0x11111111u)

INT_STEP(I8, "m16n8k32",
         "satfinite.s32.s8.s8.s32",
         32, 0x01010101u)


struct Dense4 {
    using T = int;
    static constexpr int K = 128;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x00001111u;
        unsigned b = 0x11111111u;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col."
                "satfinite.s32.s4.s4.s32 "
                "{%0,%1,%2,%3}, "
                "{%4,%4,%4,%4}, {%5,%5}, "
                "{%0,%1,%2,%3};"
                : "+r"(c.x), "+r"(c.y),
                  "+r"(c.z), "+r"(c.w)
                : "r"(a), "r"(b));
        }
    }
};

struct Sparse4 {
    using T = int;
    static constexpr int K = 128;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x11111111u;
        unsigned b = 0x11111111u;
        unsigned meta = 0x44444444u;

        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned."
            "m16n8k128.row.col.satfinite.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, "
            "{%4,%4,%4,%4}, "
            "{%5,%5,%5,%5}, "
            "{%0,%1,%2,%3}, %6, 0;"
            : "+r"(c.x), "+r"(c.y),
              "+r"(c.z), "+r"(c.w)
            : "r"(a), "r"(b), "r"(meta));
    }
};

struct Dense8 {
    using T = int;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x00000101u;
        unsigned b = 0x01010101u;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col."
                "satfinite.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, "
                "{%4,%4,%4,%4}, {%5,%5}, "
                "{%0,%1,%2,%3};"
                : "+r"(c.x), "+r"(c.y),
                  "+r"(c.z), "+r"(c.w)
                : "r"(a), "r"(b));
        }
    }
};

struct Sparse8 {
    using T = int;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x01010101u;
        unsigned b = 0x01010101u;
        unsigned meta = 0x44444444u;

        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned."
            "m16n8k64.row.col.satfinite.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, "
            "{%4,%4,%4,%4}, "
            "{%5,%5,%5,%5}, "
            "{%0,%1,%2,%3}, %6, 0;"
            : "+r"(c.x), "+r"(c.y),
              "+r"(c.z), "+r"(c.w)
            : "r"(a), "r"(b), "r"(meta));
    }
};

struct FP8E4E4Dense {
    using T = float;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x00003838u;
        unsigned b = 0x38383838u;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col."
                "f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, "
                "{%4,%4,%4,%4}, {%5,%5}, "
                "{%0,%1,%2,%3};"
                : "+f"(c.x), "+f"(c.y),
                  "+f"(c.z), "+f"(c.w)
                : "r"(a), "r"(b));
        }
    }
};

struct FP8E4E4Sparse {
    using T = float;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x38383838u;
        unsigned b = 0x38383838u;
        unsigned meta = 0x44444444u;

        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned."
            "m16n8k64.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, "
            "{%4,%4,%4,%4}, "
            "{%5,%5,%5,%5}, "
            "{%0,%1,%2,%3}, %6, 0;"
            : "+f"(c.x), "+f"(c.y),
              "+f"(c.z), "+f"(c.w)
            : "r"(a), "r"(b), "r"(meta));
    }
};

struct FP8E4E5Dense {
    using T = float;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x00003838u;
        unsigned b = 0x3c3c3c3cu;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col."
                "f32.e4m3.e5m2.f32 "
                "{%0,%1,%2,%3}, "
                "{%4,%4,%4,%4}, {%5,%5}, "
                "{%0,%1,%2,%3};"
                : "+f"(c.x), "+f"(c.y),
                  "+f"(c.z), "+f"(c.w)
                : "r"(a), "r"(b));
        }
    }
};

struct FP8E4E5Sparse {
    using T = float;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x38383838u;
        unsigned b = 0x3c3c3c3cu;
        unsigned meta = 0x44444444u;

        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned."
            "m16n8k64.row.col.f32.e4m3.e5m2.f32 "
            "{%0,%1,%2,%3}, "
            "{%4,%4,%4,%4}, "
            "{%5,%5,%5,%5}, "
            "{%0,%1,%2,%3}, %6, 0;"
            : "+f"(c.x), "+f"(c.y),
              "+f"(c.z), "+f"(c.w)
            : "r"(a), "r"(b), "r"(meta));
    }
};

struct FP8E5E4Dense {
    using T = float;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x00003c3cu;
        unsigned b = 0x38383838u;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col."
                "f32.e5m2.e4m3.f32 "
                "{%0,%1,%2,%3}, "
                "{%4,%4,%4,%4}, {%5,%5}, "
                "{%0,%1,%2,%3};"
                : "+f"(c.x), "+f"(c.y),
                  "+f"(c.z), "+f"(c.w)
                : "r"(a), "r"(b));
        }
    }
};

struct FP8E5E4Sparse {
    using T = float;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x3c3c3c3cu;
        unsigned b = 0x38383838u;
        unsigned meta = 0x44444444u;

        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned."
            "m16n8k64.row.col.f32.e5m2.e4m3.f32 "
            "{%0,%1,%2,%3}, "
            "{%4,%4,%4,%4}, "
            "{%5,%5,%5,%5}, "
            "{%0,%1,%2,%3}, %6, 0;"
            : "+f"(c.x), "+f"(c.y),
              "+f"(c.z), "+f"(c.w)
            : "r"(a), "r"(b), "r"(meta));
    }
};

struct FP8E5E5Dense {
    using T = float;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x00003c3cu;
        unsigned b = 0x3c3c3c3cu;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col."
                "f32.e5m2.e5m2.f32 "
                "{%0,%1,%2,%3}, "
                "{%4,%4,%4,%4}, {%5,%5}, "
                "{%0,%1,%2,%3};"
                : "+f"(c.x), "+f"(c.y),
                  "+f"(c.z), "+f"(c.w)
                : "r"(a), "r"(b));
        }
    }
};

struct FP8E5E5Sparse {
    using T = float;
    static constexpr int K = 64;

    __device__ __forceinline__
    static void step(Acc<T>& c) {
        unsigned a = 0x3c3c3c3cu;
        unsigned b = 0x3c3c3c3cu;
        unsigned meta = 0x44444444u;

        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned."
            "m16n8k64.row.col.f32.e5m2.e5m2.f32 "
            "{%0,%1,%2,%3}, "
            "{%4,%4,%4,%4}, "
            "{%5,%5,%5,%5}, "
            "{%0,%1,%2,%3}, %6, 0;"
            : "+f"(c.x), "+f"(c.y),
              "+f"(c.z), "+f"(c.w)
            : "r"(a), "r"(b), "r"(meta));
    }
};

template<class Op>
__global__ void throughput(typename Op::T* out) {
    using T = typename Op::T;

    Acc<T> a{0,0,0,0};
    Acc<T> b{1,1,1,1};
    Acc<T> c{2,2,2,2};
    Acc<T> d{3,3,3,3};

    constexpr int CHUNK = 16;

    #pragma unroll 1
    for (int start = 0; start < LOOPS; start += CHUNK) {

        Acc<T> pa{0,0,0,0};
        Acc<T> pb{0,0,0,0};
        Acc<T> pc{0,0,0,0};
        Acc<T> pd{0,0,0,0};

        int end = start + CHUNK;
        if (end > LOOPS) end = LOOPS;

        #pragma unroll 1
        for (int i = start; i < end; ++i) {
            Op::step(pa);
            Op::step(pb);
            Op::step(pc);
            Op::step(pd);
        }

        a.x = __fadd_rn(a.x, pa.x);
        a.y = __fadd_rn(a.y, pa.y);
        a.z = __fadd_rn(a.z, pa.z);
        a.w = __fadd_rn(a.w, pa.w);
        b.x = __fadd_rn(b.x, pb.x);
        b.y = __fadd_rn(b.y, pb.y);
        b.z = __fadd_rn(b.z, pb.z);
        b.w = __fadd_rn(b.w, pb.w);
        c.x = __fadd_rn(c.x, pc.x);
        c.y = __fadd_rn(c.y, pc.y);
        c.z = __fadd_rn(c.z, pc.z);
        c.w = __fadd_rn(c.w, pc.w);
        d.x = __fadd_rn(d.x, pd.x);
        d.y = __fadd_rn(d.y, pd.y);
        d.z = __fadd_rn(d.z, pd.z);
        d.w = __fadd_rn(d.w, pd.w);
    }

    size_t index =
        (blockIdx.x * blockDim.x + threadIdx.x) * 16;

    out[index+0]  = a.x;
    out[index+1]  = a.y;
    out[index+2]  = a.z;
    out[index+3]  = a.w;

    out[index+4]  = b.x;
    out[index+5]  = b.y;
    out[index+6]  = b.z;
    out[index+7]  = b.w;

    out[index+8]  = c.x;
    out[index+9]  = c.y;
    out[index+10] = c.z;
    out[index+11] = c.w;

    out[index+12] = d.x;
    out[index+13] = d.y;
    out[index+14] = d.z;
    out[index+15] = d.w;
}

template<class Op>
void run(const char* name, int blocks, const char* unit) {
    using T = typename Op::T;

    size_t count =
        (size_t)blocks * THREADS * 16;

    T* device = nullptr;

    CHECK(cudaMalloc(&device, count * sizeof(T)));

    throughput<Op><<<blocks,THREADS>>>(device);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    std::vector<T> host(count);

    CHECK(cudaMemcpy(host.data(), device,
                     count * sizeof(T),
                     cudaMemcpyDeviceToHost));

    size_t correct = 0;

    for (size_t i = 0; i < count; ++i) {
        T expected = T((Op::K / 2) * LOOPS + (i % 16) / 4);
        correct += host[i] == expected;
    }

    auto bounds = std::minmax_element(
        host.begin(), host.end()
    );

    printf("\nACCUMULATION DIAGNOSTIC: %s\n", name);
    printf("Loops: %d\n", LOOPS);

    printf("Actual minimum: %.9g\n",
           (double)*bounds.first);

    printf("Actual maximum: %.9g\n",
           (double)*bounds.second);

    for (int j = 0; j < 16; ++j) {
        T expected = T((Op::K / 2) * LOOPS + j / 4);

        printf(
            "Index %d: actual=%.9g expected=%.9g\n",
            j,
            (double)host[j],
            (double)expected
        );
    }

    fflush(stdout);

    if (correct != count) {
        fprintf(stderr,
                "%s: numerical failure %zu/%zu\n",
                name, correct, count);
        exit(2);
    }

#ifdef DIAGNOSTIC_ONLY
    CHECK(cudaFree(device));
    printf("DIAGNOSTIC PASS: %s\n", name);
    return;
#endif

    cudaEvent_t start, end;

    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));

    auto timed = [&](int launches) {
        CHECK(cudaEventRecord(start));

        for (int j = 0; j < launches; ++j)
            throughput<Op><<<blocks,THREADS>>>(device);

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, end));

        return ms;
    };


    timed(1000);

    const int launches = 10000;

    double operations =
        (double)blocks * (THREADS / 32) *
        LOOPS * CHAINS *
        2.0 * 16 * 8 * Op::K;

    std::vector<double> rates;

    printf("\n===== %s =====\n", name);
    printf("Numerical verification: %zu/%zu PASS\n",
           correct, count);

    for (int repeat = 0; repeat < 5; ++repeat) {

        float ms = timed(launches);

        double rate =
            operations * launches / (ms * 1e9);

        rates.push_back(rate);

        printf("Run %d: %.3f %s | %.2f ms\n",
               repeat + 1, rate, unit, ms);

        fflush(stdout);
    }


    std::vector<T> after(count);

    CHECK(cudaMemcpy(
        after.data(), device,
        count * sizeof(T),
        cudaMemcpyDeviceToHost
    ));

    if (after != host) {
        fprintf(stderr,
                "POST BENCHMARK VERIFICATION FAILED\n");
        exit(2);
    }

    printf("POST BENCHMARK VERIFICATION: PASS\n");

    std::sort(rates.begin(), rates.end());


    printf("RESULT %s %.6f %s\n",
           name, rates[rates.size() / 2], unit);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaFree(device));

    fflush(stdout);

    std::this_thread::sleep_for(
        std::chrono::seconds(2)
    );
}




int main(int argc, char** argv) {
    if (argc != 2) return 1;

    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));

    printf("GPU: %s\n", p.name);
    printf("SM count: %d\n", p.multiProcessorCount);

    int blocks = p.multiProcessorCount * 16;
    std::string mode = argv[1];

    if (mode == "E4-E4-DENSE") {
        run<FP8E4E4Dense>("FP8_E4_E4_DENSE", blocks, "TFLOPS");
        return 0;
    }
    if (mode == "E4-E4-SPARSE") {
        run<FP8E4E4Sparse>("FP8_E4_E4_SPARSE", blocks, "Effective_TFLOPS");
        return 0;
    }
    if (mode == "E4-E5-DENSE") {
        run<FP8E4E5Dense>("FP8_E4_E5_DENSE", blocks, "TFLOPS");
        return 0;
    }
    if (mode == "E4-E5-SPARSE") {
        run<FP8E4E5Sparse>("FP8_E4_E5_SPARSE", blocks, "Effective_TFLOPS");
        return 0;
    }
    if (mode == "E5-E4-DENSE") {
        run<FP8E5E4Dense>("FP8_E5_E4_DENSE", blocks, "TFLOPS");
        return 0;
    }
    if (mode == "E5-E4-SPARSE") {
        run<FP8E5E4Sparse>("FP8_E5_E4_SPARSE", blocks, "Effective_TFLOPS");
        return 0;
    }
    if (mode == "E5-E5-DENSE") {
        run<FP8E5E5Dense>("FP8_E5_E5_DENSE", blocks, "TFLOPS");
        return 0;
    }
    if (mode == "E5-E5-SPARSE") {
        run<FP8E5E5Sparse>("FP8_E5_E5_SPARSE", blocks, "Effective_TFLOPS");
        return 0;
    }
    return 1;
}
