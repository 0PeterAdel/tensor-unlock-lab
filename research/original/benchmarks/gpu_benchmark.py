import torch
import statistics
import hashlib
import json

assert torch.cuda.is_available(), "CUDA unavailable"

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

N = 4096
ITERATIONS = 30
REPEATS = 3

results = {
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "matrix_size": N,
    "tests": {}
}

def benchmark(name, dtype, tf32=False):
    torch.set_float32_matmul_precision(
        "high" if tf32 else "highest"
    )
    torch.backends.cuda.matmul.allow_tf32 = tf32

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    a = torch.randn(N, N, device="cuda", dtype=dtype)
    b = torch.randn(N, N, device="cuda", dtype=dtype)
    c = torch.empty_like(a)

    for _ in range(10):
        torch.mm(a, b, out=c)

    torch.cuda.synchronize()
    times = []

    for _ in range(REPEATS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(ITERATIONS):
            torch.mm(a, b, out=c)

        end.record()
        torch.cuda.synchronize()

        times.append(
            start.elapsed_time(end) / ITERATIONS
        )

    ms = statistics.median(times)
    tflops = (2 * N**3) / (ms / 1000) / 1e12

    output = c.cpu().contiguous().view(torch.uint8)
    checksum = hashlib.sha256(
        output.numpy().tobytes()
    ).hexdigest()

    result = {
        "median_ms": round(ms, 4),
        "tflops": round(tflops, 4),
        "finite": bool(torch.isfinite(c).all().item()),
        "checksum": checksum
    }

    results["tests"][name] = result

    print(f"{name:6s}: {tflops:.3f} TFLOPS")
    print(f"        {ms:.3f} ms")
    print(f"        SHA256: {checksum}")

    del a, b, c
    torch.cuda.empty_cache()

print("=" * 50)
print("GPU PERFORMANCE UNLOCK LAB")
print(results["gpu"])
print("=" * 50)

benchmark("FP16", torch.float16)
benchmark("BF16", torch.bfloat16)
benchmark("TF32", torch.float32, True)
benchmark("FP32", torch.float32, False)

print("\nJSON RESULTS")
print(json.dumps(results, indent=2))
