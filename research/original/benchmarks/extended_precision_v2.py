import torch
import statistics
import hashlib
import json
from pathlib import Path

DEVICE = "cuda"
WARMUP = 5
ITERATIONS = 12
REPEATS = 3

torch.manual_seed(42)
torch.set_num_threads(2)
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False

results = []

def thermal_guard():
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        name = hw / "name"

        if not name.exists():
            continue

        if name.read_text().strip() != "coretemp":
            continue

        for label in hw.glob("temp*_label"):
            if label.read_text().startswith("Package"):
                sensor = Path(
                    str(label).replace("_label", "_input")
                )
                temp = int(sensor.read_text()) / 1000

                if temp >= 90:
                    raise SystemExit(
                        f"STOP: CPU temperature {temp} C"
                    )

def benchmark(name, operation, reference, n, integer=False):
    thermal_guard()

    try:
        output = operation()
        torch.cuda.synchronize()
    except (RuntimeError, NotImplementedError) as exc:
        message = str(exc)
        markers = (
            "not supported", "unsupported",
            "not implemented", "invalid value"
        )

        if not any(x in message.lower() for x in markers):
            raise

        print(f"{name}: UNSUPPORTED — {message}")
        results.append({
            "test": name,
            "size": n,
            "status": "unsupported",
            "reason": message
        })
        return

    sample = output[:32, :32].float()
    ref = reference.float()

    finite = bool(torch.isfinite(output).all().item())
    relative_error = (
        torch.linalg.vector_norm(sample - ref)
        / torch.linalg.vector_norm(ref).clamp_min(1e-12)
    ).item()

    correct = finite and (
        relative_error == 0 if integer
        else relative_error < 0.02
    )

    checksum = hashlib.sha256(
        sample.cpu().contiguous().numpy().tobytes()
    ).hexdigest()

    if not correct:
        print(f"{name}: NUMERICAL CHECK FAILED")
        results.append({
            "test": name,
            "size": n,
            "status": "numerical_failure",
            "relative_error": relative_error
        })
        return

    for _ in range(WARMUP):
        operation()

    torch.cuda.synchronize()
    timings = []

    from datetime import datetime

    thermal_guard()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(ITERATIONS):
        operation()
    end.record()
    end.synchronize()

    pilot_ms = start.elapsed_time(end) / ITERATIONS

    iterations = max(
        12, min(12000, int(1000 / max(pilot_ms, 0.001)))
    )

    print(
        f"START {datetime.now().isoformat()} "
        f"{name} N={n} iterations={iterations}",
        flush=True
    )

    for repeat in range(REPEATS):
        thermal_guard()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(iterations):
            operation()

        end.record()
        end.synchronize()

        thermal_guard()

        elapsed = start.elapsed_time(end)
        timings.append(elapsed / iterations)

        print(
            f"Repeat {repeat + 1}: "
            f"{elapsed:.2f} ms total",
            flush=True
        )

    ms = statistics.median(timings)
    rate = (2 * n**3) / (ms * 1e9)

    unit = "TOPS" if integer else "TFLOPS"

    result = {
        "test": name,
        "size": n,
        "status": "pass",
        "median_ms": ms,
        "throughput": rate,
        "unit": unit,
        "relative_error": relative_error,
        "sample_sha256": checksum,
        "finite": finite
    }

    results.append(result)

    print(
        f"{name:30s} "
        f"N={n} | "
        f"{rate:.3f} {unit} | "
        f"{ms:.4f} ms | "
        f"error={relative_error:.6f}"
    )

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Compute:", torch.cuda.get_device_capability())

print("FP8 schema:")
print(torch.ops.aten._scaled_mm.default._schema)

print("INT8 schema:")
print(torch.ops.aten._int_mm.default._schema)

with torch.inference_mode():

    for n in (2048, 4096):
        print(f"\n===== MATRIX SIZE {n} =====")

        a = torch.randn((n, n), device=DEVICE)
        b = torch.randn((n, n), device=DEVICE)

        scale = torch.ones(
            (), device=DEVICE, dtype=torch.float32
        )

        for dtype in (
            torch.float8_e4m3fn,
            torch.float8_e5m2
        ):
            qa = a.to(dtype).contiguous()
            qb = b.T.contiguous().to(dtype).T

            reference = (
                qa[:32, :].float()
                @ qb[:, :32].float()
            )

            for fast in (False, True):
                benchmark(
                    f"{dtype}_fast={fast}",
                    lambda: torch._scaled_mm(
                        qa, qb,
                        scale_a=scale,
                        scale_b=scale,
                        out_dtype=torch.bfloat16,
                        use_fast_accum=fast
                    ),
                    reference,
                    n
                )

            del qa, qb, reference

        del a, b

        ia = torch.randint(
            -4, 5, (n, n),
            device=DEVICE, dtype=torch.int8
        )

        ib = torch.randint(
            -4, 5, (n, n),
            device=DEVICE, dtype=torch.int8
        ).T

        reference = (
            ia[:32, :].float()
            @ ib[:, :32].float()
        )

        benchmark(
            "INT8_INT32",
            lambda: torch._int_mm(ia, ib),
            reference,
            n,
            integer=True
        )

        del ia, ib, reference
        torch.cuda.empty_cache()

    n = 1024

    a = torch.randn(
        (n, n), device=DEVICE, dtype=torch.float64
    )
    b = torch.randn_like(a)

    reference = a[:32, :] @ b[:, :32]

    benchmark(
        "FP64",
        lambda: a @ b,
        reference,
        n
    )

print("\n===== JSON RESULTS =====")
print(json.dumps(results, indent=2))
