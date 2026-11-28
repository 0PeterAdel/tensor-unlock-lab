#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <vector>

#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

struct Test {
    uint32_t a, b, meta;
    int expected;
};

template<int Bits>
__global__ void validate(const Test* tests, int* out) {
    int id = blockIdx.x;
    int lane = threadIdx.x;

    uint32_t a = tests[id].a;
    uint32_t b = tests[id].b;
    uint32_t m = tests[id].meta;

    int x = 0, y = 1, z = 2, w = 3;

    if constexpr (Bits == 4) {
        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned."
            "m16n8k128.row.col.satfinite.s32.s4.s4.s32 "
            "{%0,%1,%2,%3}, "
            "{%4,%4,%4,%4}, {%5,%5,%5,%5}, "
            "{%0,%1,%2,%3}, %6, 0;"
            : "+r"(x), "+r"(y), "+r"(z), "+r"(w)
            : "r"(a), "r"(b), "r"(m));
    } else {
        asm volatile(
            "mma.sp::ordered_metadata.sync.aligned."
            "m16n8k64.row.col.satfinite.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, "
            "{%4,%4,%4,%4}, {%5,%5,%5,%5}, "
            "{%0,%1,%2,%3}, %6, 0;"
            : "+r"(x), "+r"(y), "+r"(z), "+r"(w)
            : "r"(a), "r"(b), "r"(m));
    }

    int offset = id * 128 + lane * 4;
    out[offset] = x;
    out[offset+1] = y;
    out[offset+2] = z;
    out[offset+3] = w;
}

uint32_t pack(const std::vector<int>& v, int bits) {
    uint32_t result = 0;
    uint32_t mask = (1u << bits) - 1;

    for (size_t i = 0; i < v.size(); ++i)
        result |= (uint32_t(v[i]) & mask) << (i*bits);

    return result;
}

template<int Bits>
bool run() {
    constexpr int pair = Bits == 4 ? 2 : 1;
    constexpr int K = Bits == 4 ? 128 : 64;

    std::mt19937 rng(20261127 + Bits);
    std::uniform_int_distribution<int> dist(
        -(1 << (Bits-1)),
        (1 << (Bits-1)) - 1
    );

    auto nonzero = [&]() {
        int v;
        do { v = dist(rng); } while (v == 0);
        return v;
    };

    std::vector<Test> tests;

    for (int i = 0; i < 4; ++i) {
        for (int j = i+1; j < 4; ++j) {
            for (int sample = 0; sample < 64; ++sample) {

                std::vector<int> a(2*pair);
                std::vector<int> b(4*pair);

                for (auto& v : a) v = nonzero();
                for (auto& v : b) v = dist(rng);

                int expected = 0;

                for (int t = 0; t < pair; ++t) {
                    expected += a[t] * b[i*pair+t];
                    expected += a[pair+t] * b[j*pair+t];
                }

                expected *= K / (4*pair);

                std::vector<int> ap = a;
                ap.insert(ap.end(), a.begin(), a.end());

                uint32_t meta =
                    uint32_t(i | (j << 2)) * 0x11111111u;

                tests.push_back({
                    pack(ap, Bits),
                    pack(b, Bits),
                    meta,
                    expected
                });
            }
        }
    }

    Test* dev;
    int* result;

    size_t n = tests.size();
    std::vector<int> host(n*128);

    CHECK(cudaMalloc(&dev, n*sizeof(Test)));
    CHECK(cudaMalloc(&result, host.size()*sizeof(int)));

    CHECK(cudaMemcpy(
        dev, tests.data(), n*sizeof(Test),
        cudaMemcpyHostToDevice
    ));

    validate<Bits><<<n,32>>>(dev,result);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(
        host.data(), result, host.size()*sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    size_t correct = 0;

    for (size_t i = 0; i < n; ++i) {
        for (int j = 0; j < 128; ++j) {
            int expected = tests[i].expected + j%4;
            int actual = host[i*128+j];

            if (actual == expected) {
                ++correct;
            } else if (i*128+j < 20 ||
                       correct == i*128+j) {
                printf(
                    "Mismatch: INT%d case=%zu "
                    "meta=%08x actual=%d expected=%d\n",
                    Bits,i,tests[i].meta,actual,expected
                );
            }
        }
    }

    printf(
        "INT%d | Cases=%zu | Correct=%zu/%zu | %s\n",
        Bits,n,correct,host.size(),
        correct == host.size() ? "PASS" : "FAIL"
    );

    CHECK(cudaFree(dev));
    CHECK(cudaFree(result));

    return correct == host.size();
}

int main() {
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p,0));

    printf("GPU: %s\n",p.name);

    bool a = run<4>();
    bool b = run<8>();

    return a && b ? 0 : 2;
}
