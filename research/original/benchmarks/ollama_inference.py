import hashlib
import json
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

BASE = "http://127.0.0.1:11434"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:0.6b"

ALLOWED = {"qwen3:0.6b", "qwen3.5:4b"}
assert MODEL in ALLOWED

def command(*args):
    return subprocess.check_output(
        args, text=True
    ).strip()

def api(path, data=None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)

def read(path):
    return pathlib.Path(path).read_text().strip()

target = read("/sys/module/gpu_unlock/parameters/targets")

if target == "0000:01:00.0":
    mode = "unlocked"
elif target in ("", "(null)"):
    mode = "stock"
else:
    raise SystemExit("STOP: Unknown GPU mode")

def gate(initial=False):
    assert int(read("/sys/class/power_supply/BAT1/capacity")) >= 60
    assert read("/sys/class/power_supply/ACAD/online") == "1"
    assert command("powerprofilesctl", "get") == "balanced"

    if subprocess.run(
        ["systemctl", "is-active", "--quiet", "nvidia-powerd"]
    ).returncode == 0:
        raise RuntimeError("STOP: Dynamic Boost active")

    values = command(
        "nvidia-smi",
        "--query-gpu=temperature.gpu,enforced.power.limit,memory.free",
        "--format=csv,noheader,nounits"
    ).split(",")

    temp, power, free = map(float, values)

    assert 79.9 <= power <= 80.1
    assert temp < (65 if initial else 85)

    sensors = command("sensors")

    import re
    cpu = re.search(
        r"Package id 0:\s*\+?([\d.]+)",
        sensors
    )

    assert cpu, "CPU temperature unavailable"
    assert float(cpu.group(1)) < 90

    if initial:
        meminfo = read("/proc/meminfo")

        available = int(
            re.search(
                r"MemAvailable:\s+(\d+)",
                meminfo
            ).group(1)
        )

        min_ram = 5 if MODEL == "qwen3.5:4b" else 3
        min_vram = 5500 if MODEL == "qwen3.5:4b" else 2500

        assert available >= min_ram * 1024 * 1024, \
            "STOP: Insufficient available RAM"

        assert free >= min_vram, \
            "STOP: Insufficient free VRAM"

gate(initial=True)

if api("/api/ps").get("models"):
    raise SystemExit(
        "STOP: Other Ollama models already resident. "
        "Finish their workloads first."
    )

tags = api("/api/tags")["models"]

model = next(
    (x for x in tags
     if x.get("name") == MODEL or x.get("model") == MODEL),
    None
)

assert model, "Requested model not available locally"

folder = pathlib.Path("reports") / (
    "ollama-inference-" + mode + "-" +
    MODEL.replace(":", "-") + "-" +
    datetime.now().strftime("%Y%m%d-%H%M%S")
)

folder.mkdir(parents=True)

metadata = {
    "mode": mode,
    "model": model,
    "ollama_version": api("/api/version"),
    "gpu": command("nvidia-smi"),
    "kernel": command("uname", "-r"),
    "options": {
        "temperature": 0,
        "seed": 42,
        "num_ctx": 2048,
        "num_predict": 128,
        "num_batch": 512
    }
}

(folder / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("Mode:", mode, flush=True)
print("Model:", MODEL, flush=True)
print("Quantization:", model.get("details"), flush=True)

def generate(prompt):
    gate()

    start = time.perf_counter()

    r = api("/api/generate", {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "keep_alive": "30s",
        "options": metadata["options"]
    })

    elapsed = time.perf_counter() - start

    assert r.get("done")

    gate()

    return r, elapsed

telemetry = open(folder / "telemetry.csv", "w")

monitor = subprocess.Popen([
    "nvidia-smi",
    "--query-gpu=timestamp,temperature.gpu,power.draw,enforced.power.limit,clocks.sm,clocks.mem,utilization.gpu,memory.used",
    "--format=csv",
    "-lms", "100"
], stdout=telemetry)

results = []

try:
    print("WARMUP", flush=True)

    generate(
        "Warmup request. Explain how a CPU "
        "and GPU perform computations."
    )

    residency = api("/api/ps")

    (folder / "residency.json").write_text(
        json.dumps(residency, indent=2)
    )

    print(command("ollama", "ps"), flush=True)

    paragraph = (
        "A computing system processes information using "
        "memory, arithmetic instructions and scheduling. "
        "Parallel processors can execute independent tasks "
        "while maintaining numerical consistency. "
    )

    labels = ["Alpha", "Bravo", "Charlie", "Delta", "Echo"]

    for i, label in enumerate(labels, 1):
        prompt = (
            f"{label} technical assessment.\n"
            + paragraph * 24
            + "\nWrite a detailed 300-word technical explanation "
              "of GPU parallel computing and memory bandwidth."
        )

        r, elapsed = generate(prompt)

        pc = r.get("prompt_eval_count", 0)
        pd = r.get("prompt_eval_duration", 0)
        ec = r.get("eval_count", 0)
        ed = r.get("eval_duration", 0)

        assert pd > 0 and ed > 0 and ec > 0

        result = {
            "trial": i,
            "prompt_sha256": hashlib.sha256(
                prompt.encode()
            ).hexdigest(),
            "prompt_tokens": pc,
            "cached_tokens": r.get("prompt_eval_cached_count"),
            "prefill_reported_tps": pc * 1e9 / pd,
            "generated_tokens": ec,
            "decode_tps": ec * 1e9 / ed,
            "wall_seconds": elapsed,
            "load_duration_ns": r.get("load_duration"),
            "done_reason": r.get("done_reason"),
            "output_sha256": hashlib.sha256(
                r.get("response", "").encode()
            ).hexdigest()
        }

        results.append(result)

        (folder / f"trial-{i}.json").write_text(
            json.dumps({
                "metrics": result,
                "response": r
            }, indent=2)
        )

        print(
            f"Trial {i}: "
            f"Prefill={result['prefill_reported_tps']:.2f} tok/s | "
            f"Decode={result['decode_tps']:.2f} tok/s | "
            f"Tokens={ec} | Time={elapsed:.3f}s",
            flush=True
        )

    summary = {
        "mode": mode,
        "model": MODEL,
        "trials": len(results),
        "median_prefill_reported_tps": statistics.median(
            x["prefill_reported_tps"] for x in results
        ),
        "median_decode_tps": statistics.median(
            x["decode_tps"] for x in results
        ),
        "median_wall_seconds": statistics.median(
            x["wall_seconds"] for x in results
        ),
        "results": results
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

    print("Reports:", folder)

