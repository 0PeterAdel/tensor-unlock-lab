#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <vector>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

struct Test {
    uint32_t dense, sparse, b, meta;
    int loops;
    float expected;
};

template<int A, int B>
__device__ __forceinline__
void step(bool sparse, uint32_t a, uint32_t b,
          uint32_t m, float& x, float& y,
          float& z, float& w);

#define DEFINE_STEP(A,B,AT,BT) \
template<> __device__ __forceinline__ \
void step<A,B>(bool sparse, uint32_t a, uint32_t b, \
               uint32_t m, float& x, float& y, \
               float& z, float& w) { \
    if (sparse) { \
        asm volatile( \
            "mma.sp::ordered_metadata.sync.aligned." \
            "m16n8k64.row.col.f32." #AT "." #BT ".f32 " \
            "{%0,%1,%2,%3}, {%4,%4,%4,%4}, " \
            "{%5,%5,%5,%5}, {%0,%1,%2,%3}, %6, 0;" \
            : "+f"(x), "+f"(y), "+f"(z), "+f"(w) \
            : "r"(a), "r"(b), "r"(m)); \
    } else { \
        _Pragma("unroll") \
        for(int j=0;j<2;++j) { \
            asm volatile( \
                "mma.sync.aligned.m16n8k32.row.col.f32." \
                #AT "." #BT ".f32 " \
                "{%0,%1,%2,%3}, {%4,%4,%4,%4}, " \
                "{%5,%5}, {%0,%1,%2,%3};" \
                : "+f"(x), "+f"(y), "+f"(z), "+f"(w) \
                : "r"(a), "r"(b)); \
        } \
    } \
}

DEFINE_STEP(4,4,e4m3,e4m3)
DEFINE_STEP(4,5,e4m3,e5m2)
DEFINE_STEP(5,4,e5m2,e4m3)
DEFINE_STEP(5,5,e5m2,e5m2)

template<int A, int B>
__global__ void validate(const Test* tests, float* out) {
    int id = blockIdx.x;
    int lane = threadIdx.x;
    Test t = tests[id];

    float d0=0, d1=1, d2=2, d3=3;
    float s0=0, s1=1, s2=2, s3=3;

    for (int l=0; l<t.loops; ++l) {
        step<A,B>(false,t.dense,t.b,t.meta,d0,d1,d2,d3);
        step<A,B>(true,t.sparse,t.b,t.meta,s0,s1,s2,s3);
    }

    int p = id*256 + lane*4;

    out[p]   = d0;
    out[p+1] = d1;
    out[p+2] = d2;
    out[p+3] = d3;

    out[p+128] = s0;
    out[p+129] = s1;
    out[p+130] = s2;
    out[p+131] = s3;
}

// q represents q/2, with q in [-6,6].
uint32_t encode(int q, int fmt) {
    const uint32_t e4[] = {
        0x00,0x30,0x38,0x3c,0x40,0x42,0x44
    };

    const uint32_t e5[] = {
        0x00,0x38,0x3c,0x3e,0x40,0x41,0x42
    };

    uint32_t v = fmt==4 ? e4[abs(q)] : e5[abs(q)];
    return v | (q<0 ? 0x80u : 0u);
}

uint32_t pack(const int* q, int fmt) {
    uint32_t p=0;
    for(int i=0;i<4;++i)
        p |= encode(q[i],fmt) << (8*i);
    return p;
}

template<int A, int B>
bool run() {
    std::mt19937 rng(20261128+A*10+B);
    std::uniform_int_distribution<int> dist(-6,6);

    auto nonzero = [&]() {
        int q;
        do { q=dist(rng); } while(q==0);
        return q;
    };

    std::vector<Test> tests;

    for(int i=0;i<4;++i) {
        for(int j=i+1;j<4;++j) {
            for(int sample=0;sample<64;++sample) {

                int a0=nonzero(), a1=nonzero();

                int d[4]={0,0,0,0};
                d[i]=a0;
                d[j]=a1;

                int a[4]={a0,a1,a0,a1};

                int b[4];
                for(auto& v:b) v=dist(rng);

                uint32_t meta =
                    uint32_t(i | (j<<2))*0x11111111u;

                float expected =
                    4.0f*(a0*b[i]+a1*b[j]);

                tests.push_back({
                    pack(d,A),pack(a,A),pack(b,B),
                    meta,1,expected
                });
            }
        }
    }

    size_t random_count=tests.size();

    int d[4]={2,2,0,0};
    int a[4]={2,2,2,2};
    int b[4]={2,2,2,2};

    for(int loops:{128,256,512,1024,2048}) {
        tests.push_back({
            pack(d,A),pack(a,A),pack(b,B),
            0x44444444u,loops,32.0f*loops
        });
    }

    Test* dev=nullptr;
    float* gpu=nullptr;

    std::vector<float> out(tests.size()*256);

    CHECK(cudaMalloc(&dev,tests.size()*sizeof(Test)));
    CHECK(cudaMalloc(&gpu,out.size()*sizeof(float)));

    CHECK(cudaMemcpy(
        dev,tests.data(),tests.size()*sizeof(Test),
        cudaMemcpyHostToDevice));

    validate<A,B><<<tests.size(),32>>>(dev,gpu);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(
        out.data(),gpu,out.size()*sizeof(float),
        cudaMemcpyDeviceToHost));

    size_t dense_ok=0,sparse_ok=0,matched=0;

    for(size_t i=0;i<random_count;++i) {
        for(int j=0;j<128;++j) {
            float expected=tests[i].expected+j%4;
            float dv=out[i*256+j];
            float sv=out[i*256+128+j];

            dense_ok += dv==expected;
            sparse_ok += sv==expected;
            matched += dv==sv;
        }
    }

    size_t total=random_count*128;

    bool pass=dense_ok==total &&
              sparse_ok==total &&
              matched==total;

    printf("\n===== E%d x E%d =====\n",A,B);

    printf("RANDOM DENSE:  %zu/%zu\n",dense_ok,total);
    printf("RANDOM SPARSE: %zu/%zu\n",sparse_ok,total);
    printf("DENSE MATCH SPARSE: %zu/%zu\n",matched,total);
    printf("RANDOM VERDICT: %s\n",pass?"PASS":"FAIL");

    printf("LONG ACCUMULATION DIAGNOSTIC:\n");

    for(size_t i=random_count;i<tests.size();++i) {
        int dc=0,sc=0;

        for(int j=0;j<128;++j) {
            float expected=tests[i].expected+j%4;
            dc+=out[i*256+j]==expected;
            sc+=out[i*256+128+j]==expected;
        }

        printf(
            "Loops=%d Expected=%.0f "
            "Dense=%.0f Sparse=%.0f "
            "DenseCorrect=%d/128 SparseCorrect=%d/128\n",
            tests[i].loops,tests[i].expected,
            out[i*256],out[i*256+128],dc,sc);
    }

    CHECK(cudaFree(dev));
    CHECK(cudaFree(gpu));

    return pass;
}

int main() {
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p,0));

    printf("GPU: %s\n",p.name);

    bool a=run<4,4>();
    bool b=run<4,5>();
    bool c=run<5,4>();
    bool d=run<5,5>();

    bool pass=a&&b&&c&&d;

    printf("\nFINAL RANDOM ACCURACY: %s\n",
           pass?"PASS":"FAIL");

    return pass?0:2;
}
