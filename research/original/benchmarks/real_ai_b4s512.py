import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import math
import pathlib
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM

PREC = sys.argv[1]
assert PREC in ("fp16", "bf16")

DTYPE = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16
}[PREC]

MODEL = "HuggingFaceTB/SmolLM2-135M"

BATCH = 4
SEQ = 512
TOKENS = BATCH * SEQ

WARMUP = 3
INFERENCE_STEPS = 20
TRAIN_STEPS = 30
SEED = 20261128

def read(path):
    return pathlib.Path(path).read_text().strip()

def cmd(*args):
    return subprocess.check_output(
        args, text=True
    ).strip()

target = read(
    "/sys/module/gpu_unlock/parameters/targets"
)

if target == "0000:01:00.0":
    MODE = "unlocked"
elif target in ("", "(null)"):
    MODE = "stock"
else:
    raise SystemExit("STOP: Unknown GPU mode")

def gate(initial=False):
    assert read(
        "/sys/devices/system/cpu/intel_pstate/no_turbo"
    ) == "1", "STOP: CPU Turbo setting changed"

    assert int(read(
        "/sys/class/power_supply/BAT1/capacity"
    )) >= 60

    assert read(
        "/sys/class/power_supply/ACAD/online"
    ) == "1"

    assert cmd(
        "powerprofilesctl", "get"
    ) == "balanced"

    if subprocess.run([
        "systemctl", "is-active",
        "--quiet", "nvidia-powerd"
    ]).returncode == 0:
        raise RuntimeError(
            "STOP: Dynamic Boost active"
        )

    gpu = cmd(
        "nvidia-smi",
        "--query-gpu=temperature.gpu,enforced.power.limit,memory.free",
        "--format=csv,noheader,nounits"
    )

    temp, limit, free = map(
        float, gpu.split(",")
    )

    assert 79.9 <= limit <= 80.1
    assert temp < (65 if initial else 85)

    cpu = re.search(
        r"Package id 0:\s*\+?([\d.]+)",
        cmd("sensors", "coretemp-isa-0000")
    )

    assert cpu, "CPU sensor unavailable"

    cpu_temp = float(cpu.group(1))

    assert cpu_temp < 90, \
        "STOP: CPU thermal limit"

    if initial:
        available = int(re.search(
            r"MemAvailable:\s+(\d+)",
            read("/proc/meminfo")
        ).group(1))

        assert available >= 4 * 1024 * 1024, \
            "STOP: Insufficient RAM"

        assert free >= 6000, \
            "STOP: Insufficient VRAM"

    return {
        "cpu_temperature": cpu_temp,
        "gpu_temperature": temp,
        "free_vram_mib": free
    }

gate(initial=True)

torch.set_num_threads(2)
torch.manual_seed(SEED)

assert torch.cuda.is_available()

if PREC == "bf16":
    assert torch.cuda.is_bf16_supported()

torch.backends.cuda.matmul.allow_tf32 = False

folder = pathlib.Path("reports") / (
    f"real-ai-b4s512-{MODE}-{PREC}-" +
    datetime.now().strftime("%Y%m%d-%H%M%S")
)

folder.mkdir(parents=True)

print("Mode:", MODE, flush=True)
print("Precision:", PREC, flush=True)
print("Loading local model...", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    local_files_only=True,
    torch_dtype=torch.float32,
    attn_implementation="sdpa"
).to("cuda")

model.config.use_cache = False

params = sum(
    p.numel() for p in model.parameters()
)

print("Parameters:", params, flush=True)

generator = torch.Generator()
generator.manual_seed(SEED)

inputs = [
    torch.randint(
        0,
        model.config.vocab_size,
        (BATCH, SEQ),
        generator=generator
    ).to("cuda")
    for _ in range(TRAIN_STEPS + WARMUP)
]

metadata = {
    "mode": MODE,
    "precision": PREC,
    "model": MODEL,
    "parameters": params,
    "model_commit": getattr(
        model.config, "_commit_hash", None
    ),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "batch": BATCH,
    "sequence": SEQ,
    "seed": SEED,
    "optimizer": "AdamW",
    "learning_rate": 1e-5
}

(folder / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

telemetry = open(folder / "telemetry.csv", "w")

monitor = subprocess.Popen([
    "nvidia-smi",
    "--query-gpu=timestamp,temperature.gpu,power.draw,enforced.power.limit,clocks.sm,clocks.mem,utilization.gpu,memory.used",
    "--format=csv",
    "-lms", "100"
], stdout=telemetry)

def timed(fn):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()

    start = time.perf_counter()

    a.record()
    result = fn()
    b.record()

    b.synchronize()

    return (
        result,
        a.elapsed_time(b),
        time.perf_counter() - start
    )

inference = []
training = []

try:
    print("\n===== INFERENCE =====", flush=True)

    model.eval()

    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        with torch.autocast(
            "cuda", dtype=DTYPE
        ):
            for x in inputs[:WARMUP]:
                model(
                    input_ids=x,
                    use_cache=False
                )

            torch.cuda.synchronize()

            for i in range(INFERENCE_STEPS):

                if i % 5 == 0:
                    gate()

                output, ms, wall = timed(
                    lambda: model(
                        input_ids=inputs[i],
                        use_cache=False
                    )
                )

                assert torch.isfinite(
                    output.logits
                ).all().item()

                del output

                inference.append({
                    "step": i + 1,
                    "gpu_ms": ms,
                    "wall_seconds": wall,
                    "tokens_per_second":
                        TOKENS * 1000 / ms
                })

                print(
                    f"Inference {i+1}: "
                    f"{TOKENS*1000/ms:.2f} tok/s",
                    flush=True
                )

    inference_peak = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    gate()

    print("\n===== TRAINING =====", flush=True)

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-5,
        fused=True
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(PREC == "fp16"),
        init_scale=1024
    )

    def train_step(x):
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            "cuda", dtype=DTYPE
        ):
            loss = model(
                input_ids=x,
                labels=x,
                use_cache=False
            ).loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        return loss.detach()

    torch.cuda.reset_peak_memory_stats()

    for i in range(TRAIN_STEPS + WARMUP):
        gate()

        old_scale = scaler.get_scale()

        loss, ms, wall = timed(
            lambda: train_step(inputs[i])
        )

        value = loss.item()

        assert math.isfinite(value), \
            "STOP: Non-finite loss"

        assert scaler.get_scale() >= old_scale, \
            "STOP: FP16 gradient overflow"

        if i < WARMUP:
            print(
                f"Warmup {i+1}: loss={value:.6f}",
                flush=True
            )
            continue

        result = {
            "step": i - WARMUP + 1,
            "loss": value,
            "gpu_ms": ms,
            "wall_seconds": wall,
            "tokens_per_second":
                TOKENS * 1000 / ms,
            "steps_per_second":
                1000 / ms
        }

        training.append(result)

        print(
            f"Train {result['step']}: "
            f"loss={value:.6f} | "
            f"{1000/ms:.2f} steps/s | "
            f"{TOKENS*1000/ms:.2f} tok/s",
            flush=True
        )

    gate()

    summary = {
        **metadata,
        "inference_trials": len(inference),
        "training_trials": len(training),
        "median_inference_tps": statistics.median(
            r["tokens_per_second"]
            for r in inference
        ),
        "median_training_tps": statistics.median(
            r["tokens_per_second"]
            for r in training
        ),
        "median_training_steps_per_second":
            statistics.median(
                r["steps_per_second"]
                for r in training
            ),
        "median_training_wall_ms":
            statistics.median(
                r["wall_seconds"] * 1000
                for r in training
            ),
        "initial_measured_loss": training[0]["loss"],
        "final_measured_loss": training[-1]["loss"],
        "inference_peak_allocated_mib":
            inference_peak,
        "training_peak_allocated_mib":
            torch.cuda.max_memory_allocated()
            / 1024**2,
        "training_peak_reserved_mib":
            torch.cuda.max_memory_reserved()
            / 1024**2,
        "status": "PASS"
    }

    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))

finally:
    monitor.terminate()
    monitor.wait()
    telemetry.close()

    (folder / "trials.json").write_text(
        json.dumps({
            "inference": inference,
            "training": training
        }, indent=2)
    )

    print("Reports:", folder)

