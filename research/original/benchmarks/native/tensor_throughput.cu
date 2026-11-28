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
constexpr int LOOPS = 2048;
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

template<class Op>
__global__ void throughput(typename Op::T* out) {
    using T = typename Op::T;

    Acc<T> a{0,0,0,0};
    Acc<T> b{1,1,1,1};
    Acc<T> c{2,2,2,2};
    Acc<T> d{3,3,3,3};

    #pragma unroll 1
    for (int i = 0; i < LOOPS; ++i) {
        Op::step(a);
        Op::step(b);
        Op::step(c);
        Op::step(d);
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
        T expected = T(Op::K * LOOPS + (i % 16) / 4);
        correct += host[i] == expected;
    }

    if (correct != count) {
        fprintf(stderr,
                "%s: numerical failure %zu/%zu\n",
                name, correct, count);
        exit(2);
    }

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

    timed(5);

    float pilot_ms = timed(10) / 10.0f;

    int launches = std::clamp(
        (int)(300.0f / std::max(pilot_ms, 0.001f)),
        10, 1000
    );

    double operations =
        (double)blocks * (THREADS / 32) *
        LOOPS * CHAINS *
        2.0 * 16 * 8 * Op::K;

    std::vector<double> rates;

    printf("\n===== %s =====\n", name);
    printf("Numerical verification: %zu/%zu PASS\n",
           correct, count);

    for (int repeat = 0; repeat < 3; ++repeat) {

        float ms = timed(launches);

        double rate =
            operations * launches / (ms * 1e9);

        rates.push_back(rate);

        printf("Run %d: %.3f %s | %.2f ms\n",
               repeat + 1, rate, unit, ms);

        fflush(stdout);
    }

    std::sort(rates.begin(), rates.end());

    printf("RESULT %s %.6f %s\n",
           name, rates[1], unit);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaFree(device));

    fflush(stdout);

    std::this_thread::sleep_for(
        std::chrono::seconds(2)
    );
}

int main() {
    cudaDeviceProp p;

    CHECK(cudaGetDeviceProperties(&p, 0));

    printf("GPU: %s\n", p.name);
    printf("Compute capability: %d.%d\n",
           p.major, p.minor);
    printf("SM count: %d\n", p.multiProcessorCount);
    printf("L2 bytes: %d\n", p.l2CacheSize);

    int blocks = p.multiProcessorCount * 16;

    run<E4E4>("FP8_E4_E4", blocks, "TFLOPS");
    run<E4E5>("FP8_E4_E5", blocks, "TFLOPS");
    run<E5E4>("FP8_E5_E4", blocks, "TFLOPS");
    run<E5E5>("FP8_E5_E5", blocks, "TFLOPS");

    run<I4>("INT4_INT32", blocks, "TOPS");
    run<I8>("INT8_INT32", blocks, "TOPS");

    printf("\nNATIVE THROUGHPUT: COMPLETE\n");
}
