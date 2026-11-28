#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do {                              \
    cudaError_t err = (call);                         \
    if (err != cudaSuccess) {                         \
        fprintf(stderr, "%s: %s\n", #call,            \
                cudaGetErrorString(err));             \
        exit(1);                                      \
    }                                                 \
} while (0)

#define FP8_KERNEL(NAME, TYPES, A, B)                 \
__global__ void NAME(float* out) {                    \
    unsigned a = A, b = B;                            \
    float x = 0, y = 0, z = 0, w = 0;                \
    asm volatile(                                    \
        "mma.sync.aligned.m16n8k32.row.col."          \
        TYPES                                        \
        " {%0,%1,%2,%3}, "                            \
        "{%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"      \
        : "+f"(x), "+f"(y), "+f"(z), "+f"(w)           \
        : "r"(a), "r"(b));                            \
    int i = threadIdx.x * 4;                          \
    out[i] = x; out[i+1] = y;                         \
    out[i+2] = z; out[i+3] = w;                       \
}

FP8_KERNEL(e4_e4, "f32.e4m3.e4m3.f32",
           0x38383838u, 0x38383838u)

FP8_KERNEL(e4_e5, "f32.e4m3.e5m2.f32",
           0x38383838u, 0x3c3c3c3cu)

FP8_KERNEL(e5_e4, "f32.e5m2.e4m3.f32",
           0x3c3c3c3cu, 0x38383838u)

FP8_KERNEL(e5_e5, "f32.e5m2.e5m2.f32",
           0x3c3c3c3cu, 0x3c3c3c3cu)

#define INT_KERNEL(NAME, TYPES, VALUE)               \
__global__ void NAME(int* out) {                     \
    unsigned a = VALUE, b = VALUE;                   \
    int x = 0, y = 0, z = 0, w = 0;                  \
    asm volatile(                                    \
        TYPES                                        \
        " {%0,%1,%2,%3}, "                            \
        "{%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"      \
        : "+r"(x), "+r"(y), "+r"(z), "+r"(w)           \
        : "r"(a), "r"(b));                            \
    int i = threadIdx.x * 4;                          \
    out[i] = x; out[i+1] = y;                         \
    out[i+2] = z; out[i+3] = w;                       \
}

INT_KERNEL(probe_int4,
    "mma.sync.aligned.m16n8k64.row.col."
    "satfinite.s32.s4.s4.s32",
    0x11111111u)

INT_KERNEL(probe_int8,
    "mma.sync.aligned.m16n8k32.row.col."
    "satfinite.s32.s8.s8.s32",
    0x01010101u)

template<typename T>
bool verify(const char* name, T* device, T expected) {
    T host[128];

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(host, device, sizeof(host),
                     cudaMemcpyDeviceToHost));

    int correct = 0;

    for (int i = 0; i < 128; ++i)
        correct += host[i] == expected;

    printf("%-24s %s | Correct=%d/128 | Expected=%g\n",
           name,
           correct == 128 ? "PASS" : "FAIL",
           correct, (double)expected);

    return correct == 128;
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("GPU: %s\n", prop.name);
    printf("SM: %d.%d\n", prop.major, prop.minor);
    printf("L2 Cache: %d bytes\n", prop.l2CacheSize);

    float* f;
    int* i;

    CHECK(cudaMalloc(&f, 128 * sizeof(float)));
    CHECK(cudaMalloc(&i, 128 * sizeof(int)));

    bool ok = true;

    e4_e4<<<1,32>>>(f);
    ok &= verify("FP8 E4M3 x E4M3", f, 32.0f);

    e4_e5<<<1,32>>>(f);
    ok &= verify("FP8 E4M3 x E5M2", f, 32.0f);

    e5_e4<<<1,32>>>(f);
    ok &= verify("FP8 E5M2 x E4M3", f, 32.0f);

    e5_e5<<<1,32>>>(f);
    ok &= verify("FP8 E5M2 x E5M2", f, 32.0f);

    probe_int4<<<1,32>>>(i);
    ok &= verify("INT4 x INT4", i, 64);

    probe_int8<<<1,32>>>(i);
    ok &= verify("INT8 x INT8", i, 32);

    CHECK(cudaFree(f));
    CHECK(cudaFree(i));

    printf("NATIVE PROBE: %s\n", ok ? "PASS" : "FAIL");

    return ok ? 0 : 1;
}
