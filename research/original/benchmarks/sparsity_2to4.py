import torch
import statistics
import json
import time

from torch.sparse import to_sparse_semi_structured

torch.manual_seed(42)
torch.set_num_threads(2)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

results = []

def measure(fn, iterations):

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(iterations):
        result = fn()

    end.record()
    end.synchronize()

    return start.elapsed_time(end) / iterations

def prepare(fn):

    for _ in range(10):
        fn()

    torch.cuda.synchronize()

    pilot = measure(fn, 10)

    return max(
        10, min(2000, int(600 / max(pilot, 0.001)))
    )

with torch.inference_mode():

    for dtype in (torch.float16, torch.bfloat16):

        for n in (2048, 4096):

            print(f"\n===== {dtype} N={n} =====")

            a = torch.randint(
                1, 4, (n, n), device="cuda"
            ).to(dtype)

            a[:, 1::4] = 0
            a[:, 3::4] = 0

            b = torch.randint(
                -3, 4, (n, n), device="cuda"
            ).to(dtype)

            assert torch.all(
                a.reshape(n, -1, 4)
                .count_nonzero(dim=-1) == 2
            ).item()

            try:

                sparse = to_sparse_semi_structured(a)

                print("Backend:", type(sparse).__name__)

                dense_result = torch.mm(a, b)
                sparse_result = torch.mm(sparse, b)

            except (RuntimeError, NotImplementedError) as e:

                print("BACKEND FAILED:", str(e))

                results.append({
                    "dtype": str(dtype),
                    "size": n,
                    "status": "backend_failed",
                    "reason": str(e)
                })

                continue

            exact = torch.equal(
                dense_result, sparse_result
            )

            finite = (
                torch.isfinite(dense_result).all().item()
                and
                torch.isfinite(sparse_result).all().item()
            )

            ref = (
                a[:32].float() @ b[:, :32].float()
            ).to(dtype)

            ref_correct = (
                torch.equal(dense_result[:32, :32], ref)
                and
                torch.equal(sparse_result[:32, :32], ref)
            )

            print("Exact dense/sparse match:", exact)
            print("Reference sample match:", ref_correct)
            print("Finite:", finite)

            if not (exact and finite and ref_correct):
                raise RuntimeError(
                    "Numerical verification failed"
                )

            methods = {
                "dense": lambda: torch.mm(a, b),
                "sparse": lambda: torch.mm(sparse, b)
            }

            iterations = {
                key: prepare(fn)
                for key, fn in methods.items()
            }

            samples = {"dense": [], "sparse": []}

            for repeat in range(3):

                order = (
                    ["dense", "sparse"]
                    if repeat % 2 == 0
                    else ["sparse", "dense"]
                )

                for key in order:

                    ms = measure(
                        methods[key], iterations[key]
                    )

                    samples[key].append(ms)

                    print(
                        f"Run {repeat+1} "
                        f"{key}: {ms:.6f} ms"
                    )

                    time.sleep(2)

            dense_ms = statistics.median(samples["dense"])
            sparse_ms = statistics.median(samples["sparse"])

            result = {
                "dtype": str(dtype),
                "size": n,
                "status": "pass",
                "backend": type(sparse).__name__,
                "dense_ms": dense_ms,
                "sparse_ms": sparse_ms,
                "dense_TFLOPS":
                    2*n**3 / (dense_ms*1e9),
                "sparse_effective_TFLOPS":
                    2*n**3 / (sparse_ms*1e9),
                "speedup": dense_ms / sparse_ms,
                "exact": exact,
                "reference_sample_correct": ref_correct,
                "samples": samples
            }

            results.append(result)

            print(
                f"RESULT {dtype} N={n} | "
                f"Dense={result['dense_TFLOPS']:.3f} | "
                f"Sparse Effective="
                f"{result['sparse_effective_TFLOPS']:.3f} | "
                f"Speedup={result['speedup']:.3f}x"
            )

            del methods
            del a, b, sparse, dense_result, sparse_result
            torch.cuda.empty_cache()

print("\n===== JSON RESULTS =====")
print(json.dumps(results, indent=2))
