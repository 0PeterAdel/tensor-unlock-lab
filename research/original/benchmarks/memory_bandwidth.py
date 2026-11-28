import torch
import statistics
import json

results = []

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

with torch.inference_mode():

    for size in (1, 16, 64, 256):

        n = size * 1024**2

        a = torch.full(
            (n,), 17,
            dtype=torch.uint8,
            device="cuda"
        )

        b = torch.zeros_like(a)

        iterations = min(
            500, max(60, 8192 // size)
        )

        for _ in range(10):
            b.copy_(a)

        torch.cuda.synchronize()

        rates = []

        for _ in range(5):

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()

            for _ in range(iterations):
                b.copy_(a)

            end.record()
            end.synchronize()

            seconds = start.elapsed_time(end) / 1000

            gbps = (
                2 * n * iterations
                / seconds / 1e9
            )

            rates.append(gbps)

        correct = torch.equal(a, b)

        result = {
            "size_MiB": size,
            "median_GBps": statistics.median(rates),
            "min_GBps": min(rates),
            "max_GBps": max(rates),
            "correct": correct,
            "samples": rates
        }

        results.append(result)

        print(
            f"{size:4d} MiB | "
            f"{result['median_GBps']:.2f} GB/s | "
            f"Correct={correct}"
        )

        del a, b
        torch.cuda.empty_cache()

print("\n===== JSON RESULTS =====")
print(json.dumps(results, indent=2))
