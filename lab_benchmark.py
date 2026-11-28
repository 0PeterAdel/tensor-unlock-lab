"""Opt-in, bounded execution of selected historical GPU research workloads."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent / "research/original"
MANIFEST_SHA = "de3d3afebf17fc2256e53a3562f4ded1ae40edbf6243d35b9671530c042f39cd"
CASES = {
    "gemm": ("benchmarks/gpu_benchmark.py", "python"),
    "memory": ("benchmarks/memory_bandwidth.py", "python"),
    "tensor-probe": ("benchmarks/native/tensor_probe.cu", "cuda"),
    "fp8-accuracy": ("benchmarks/native/fp8_accuracy_promoted.cu", "cuda"),
    "int-accuracy": ("benchmarks/native/sparse_accuracy.cu", "cuda"),
}

def verified_source(case):
    rel, kind = CASES[case]
    raw = (ROOT / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Historical manifest changed")
    entries = json.loads(raw)["files"]
    row = next(r for r in entries if r["path"] == rel)
    path = ROOT / rel
    data = path.read_bytes()
    if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Historical source hash mismatch")
    return path, kind

def query(args):
    return subprocess.run(args, check=True, capture_output=True, text=True,
                          timeout=5).stdout.strip()

def cpu_temp():
    values = []
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        if (hw / "name").read_text().strip() != "coretemp":
            continue
        for label in hw.glob("temp*_label"):
            if label.read_text().strip().startswith("Package id "):
                values.append(float(label.with_name(label.name.replace("_label", "_input")).read_text()) / 1000)
    if not values or not all(math.isfinite(x) and 0 < x < 120 for x in values):
        raise ValueError("Reliable CPU package temperature unavailable")
    return max(values)

def power_check():
    supplies = Path("/sys/class/power_supply")
    mains, batteries = [], []
    for p in supplies.iterdir():
        kind = (p / "type").read_text().strip()
        if kind == "Mains":
            mains.append((p / "online").read_text().strip() == "1")
        elif kind == "Battery":
            batteries.append(int((p / "capacity").read_text().strip()))
    if not any(mains) or not batteries or any(not 60 <= b <= 100 for b in batteries):
        raise ValueError("Reference laptop requires AC and battery >=60%")

def gate(initial=False):
    if platform.system() != "Linux" or os.geteuid() == 0:
        raise ValueError("Run on Linux as a normal user, not root")
    product = Path("/sys/class/dmi/id/product_name").read_text().strip()
    if "PHN16-72" not in product:
        raise ValueError("Execution limited to reference laptop model PHN16-72")
    fields = "pci.device_id,compute_cap,temperature.gpu,enforced.power.limit,memory.free"
    rows = list(csv.reader(query(["nvidia-smi", "--query-gpu="+fields,
                                  "--format=csv,noheader,nounits"]).splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise ValueError("Exactly one NVIDIA GPU is required")
    pci, arch, g, watts, free = rows[0]
    if pci.lower() != "0x28e010de" or arch != "8.9":
        raise ValueError("GPU is outside reference execution profile")
    g, watts, free = map(float, (g, watts, free))
    c = cpu_temp()
    if not all(math.isfinite(v) for v in (g,watts,free)) or not 0 <= g < (65 if initial else 85):
        raise ValueError("GPU thermal gate failed")
    if c >= (75 if initial else 90):
        raise ValueError("CPU thermal gate failed")
    if not 79.9 <= watts <= 80.1 or (initial and free < 2500):
        raise ValueError("80 W cap or free VRAM gate failed")
    power_check()
    if query(["powerprofilesctl","get"]) != "balanced":
        raise ValueError("Balanced profile required")
    service = subprocess.run(["systemctl","is-active","nvidia-powerd"],
                             capture_output=True,text=True,timeout=5)
    if service.returncode not in (3,4) or service.stdout.strip() not in ("inactive","unknown"):
        raise ValueError("Dynamic Boost must be inactive")
    return {"cpu_c": c, "gpu_c": g, "power_cap_w": watts, "free_vram_mib": free,
            "pci_id":pci, "compute_capability":arch, "system_model":product}

def stop_group(proc):
    # A new session isolates the workload from the calling shell.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)

def monitored(command, out, telemetry, cwd, timeout=90):
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONUNBUFFERED"] = "1"
    gate(initial=True)
    with out.open("x") as log, telemetry.open("a") as trace:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                cwd=cwd, env=env, start_new_session=True)
        start = time.monotonic()
        try:
            while proc.poll() is None:
                if time.monotonic() - start >= timeout:
                    raise ValueError("Workload deadline exceeded")
                sample = gate()
                trace.write(json.dumps({"elapsed_s":time.monotonic()-start, **sample})+"\n")
                trace.flush()
                time.sleep(0.25)
            if proc.returncode != 0:
                raise ValueError(f"Child exited {proc.returncode}; inspect {out.name}")
            sample = gate()
            trace.write(json.dumps({"elapsed_s":time.monotonic()-start, **sample})+"\n")
        finally:
            if proc.poll() is None:
                stop_group(proc)

def check_result(case, output):
    if case in ("gemm","memory"):
        if "JSON RESULTS" not in output:
            raise ValueError("Missing benchmark JSON")
        # The memory script has an optional trailing separator on its marker.
        payload = output.rsplit("JSON RESULTS",1)[1].lstrip(" =\r\n")
        data = json.loads(payload)
        if case == "gemm":
            rows = data["tests"]
            if set(rows) != {"FP16","BF16","TF32","FP32"}:
                raise ValueError("Incomplete GEMM suite")
            if any(r["finite"] is not True or not math.isfinite(r["tflops"]) or r["tflops"] <= 0 for r in rows.values()):
                raise ValueError("Invalid GEMM result")
        else:
            if [r["size_MiB"] for r in data] != [1,16,64,256]:
                raise ValueError("Incomplete memory suite")
            if any(r["correct"] is not True or not math.isfinite(r["median_GBps"]) or r["median_GBps"] <= 0 for r in data):
                raise ValueError("Invalid memory result")
        return data
    if case == "tensor-probe" and "NATIVE PROBE: PASS" not in output:
        raise ValueError("Missing native probe PASS")
    if case == "fp8-accuracy" and "FINAL RANDOM AND LONG ACCURACY: PASS" not in output:
        raise ValueError("Missing FP8 accuracy PASS")
    if case == "int-accuracy" and not all(any(line.startswith(f"INT{bits} |") and line.endswith("| PASS") for line in output.splitlines()) for bits in (4,8)):
        raise ValueError("Missing integer accuracy PASS")
    return {"verification":"PASS","details":"See workload.log"}

def run(case, destination):
    source, kind = verified_source(case)
    initial = gate(initial=True)
    compiler = shutil.which("nvcc") if kind == "cuda" else None
    if kind == "cuda" and not compiler:
        raise ValueError("CUDA toolkit nvcc is required for native workloads")
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    summary = {"case":case,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
               "initial":initial,"status":"INCOMPLETE",
               "notice":"Experimental reference profile; sampled safety checks cannot guarantee hardware stability."}
    try:
        if kind == "cuda":
            binary = dest / "workload"
            monitored([compiler,"-O3","-arch=sm_89",str(source),"-o",str(binary)],
                      dest/"build.log",dest/"telemetry.jsonl",dest)
            command = [str(binary)]
        else:
            command = [sys.executable,str(source)]
        monitored(command,dest/"workload.log",dest/"telemetry.jsonl",dest)
        summary["result"] = check_result(case,(dest/"workload.log").read_text())
        summary["status"] = "PASS"
    except (Exception, KeyboardInterrupt) as exc:
        summary["status"]="FAILED"
        summary["error"]=str(exc) or type(exc).__name__
        raise
    finally:
        (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary
