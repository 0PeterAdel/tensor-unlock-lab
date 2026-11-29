"""Opt-in, bounded execution of selected historical GPU research workloads."""
import csv
import hashlib
import json
import math
import re
import statistics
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
    "bf16-training": ("benchmarks/real_ai_b4s512.py", "python"),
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

class PreflightBlocked(ValueError):
    """A measured condition prevents starting a workload."""

def cpu_ticks():
    row = Path("/proc/stat").read_text().splitlines()[0].split()
    if row[0] != "cpu" or len(row) < 9:
        raise ValueError("CPU utilization unavailable")
    ticks = [int(v) for v in row[1:9]]
    return sum(ticks), ticks[3] + ticks[4]

def cpu_load():
    total_a, idle_a = cpu_ticks()
    time.sleep(1)
    total_b, idle_b = cpu_ticks()
    total, idle = total_b-total_a, idle_b-idle_a
    if total <= 0 or not 0 <= idle <= total:
        raise ValueError("Invalid CPU utilization sample")
    return 100*(total-idle)/total

def throttle_counts():
    paths = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/thermal_throttle/package_throttle_count"))
    if not paths:
        raise ValueError("CPU thermal throttle counter unavailable")
    return {str(p): int(p.read_text().strip()) for p in paths}

def verify_throttle(baseline):
    current = throttle_counts()
    if current != baseline:
        raise ValueError("CPU thermal throttle counter changed")

def cooldown(seconds=0):
    if not 0 <= seconds <= 120:
        raise ValueError("Cooldown must be between 0 and 120 seconds")
    deadline = time.monotonic()+seconds
    consecutive = 0
    while True:
        sample = gate(initial=True, check_temperature=False)
        load = cpu_load()
        sample["cpu_busy_percent"] = round(load, 2)
        # Resample after the CPU-load interval before accepting.
        sample.update(gate(initial=True, check_temperature=False))
        if sample["cpu_c"] <= 70 and sample["gpu_c"] < 65 and load <= 20:
            consecutive += 1
            if consecutive >= (3 if seconds else 1):
                return sample
        else:
            consecutive = 0
        if time.monotonic() >= deadline:
            raise PreflightBlocked(
                f"Cooldown/load gate: CPU {sample['cpu_c']:.1f} C, "
                f"GPU {sample['gpu_c']:.1f} C, CPU busy {load:.1f}%; "
                "requires CPU <=70 C, GPU <65 C and CPU busy <=20%")
        time.sleep(min(2, max(0,deadline-time.monotonic())))

def gate(initial=False, check_temperature=True):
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
    if not all(math.isfinite(v) for v in (g,watts,free)) or not 0 <= g < 120:
        raise ValueError("Invalid GPU sensor reading")
    if check_temperature and g >= (65 if initial else 85):
        raise PreflightBlocked(f"GPU thermal gate failed: {g:.1f} C")
    if check_temperature and c >= (75 if initial else 90):
        raise PreflightBlocked(f"CPU thermal gate failed: {c:.1f} C")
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

def monitored(command, out, telemetry, cwd, timeout=90, baseline=None, extra_guard=None):
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.pop("PYTHONOPTIMIZE", None)
    env["PYTHONUNBUFFERED"] = "1"
    gate(initial=True)
    if extra_guard is not None:
        extra_guard(True)
    if baseline is not None:
        verify_throttle(baseline)
    with out.open("x") as log, telemetry.open("a") as trace:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                cwd=cwd, env=env, start_new_session=True)
        start = time.monotonic()
        try:
            while proc.poll() is None:
                if time.monotonic() - start >= timeout:
                    raise ValueError("Workload deadline exceeded")
                sample = gate()
                if extra_guard is not None:
                    extra_guard(False)
                if baseline is not None:
                    verify_throttle(baseline)
                trace.write(json.dumps({"elapsed_s":time.monotonic()-start, **sample})+"\n")
                trace.flush()
                time.sleep(0.25)
            if proc.returncode != 0:
                raise ValueError(f"Child exited {proc.returncode}; inspect {out.name}")
            sample = gate()
            if extra_guard is not None:
                extra_guard(False)
            if baseline is not None:
                verify_throttle(baseline)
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

def training_mode():
    target=Path("/sys/module/gpu_unlock/parameters/targets").read_text().strip()
    if target=="0000:01:00.0":
        return "unlocked"
    if target in ("","(null)"):
        return "stock"
    raise PreflightBlocked("Unknown training target configuration")

def training_guard(mode, initial=False):
    from lab_optimize import available_ram
    if training_mode()!=mode:
        raise PreflightBlocked("Target configuration changed")
    if Path("/sys/devices/system/cpu/intel_pstate/no_turbo").read_text().strip()!="1":
        raise PreflightBlocked("Historical training requires CPU Turbo already disabled; no setting changed")
    if initial:
        ram=available_ram()
        if ram is None or ram<4096:
            raise PreflightBlocked("Training requires 4096 MiB available host RAM")
        if gate(initial=True)["free_vram_mib"]<6000:
            raise PreflightBlocked("Training requires 6000 MiB free VRAM")

def validate_training(summary, trials, mode):
    from lab_report import positive
    expected={"status":"PASS","mode":mode,"model":"HuggingFaceTB/SmolLM2-135M",
              "precision":"bf16","parameters":134515008,"batch":4,"sequence":512,
              "seed":20261128,"optimizer":"AdamW","learning_rate":1e-5,
              "inference_trials":20,"training_trials":30}
    if any(summary.get(k)!=v for k,v in expected.items()):
        raise ValueError("Unexpected training protocol metadata")
    revision=summary.get("model_commit")
    if not isinstance(revision,str) or not re.fullmatch("[0-9a-f]{40}",revision):
        raise ValueError("Missing exact model revision")
    for key in ("torch","cuda","gpu"):
        if not isinstance(summary.get(key),str) or not summary[key]:
            raise ValueError("Missing training environment metadata")
    for kind,count in (("inference",20),("training",30)):
        rows=trials[kind]
        if not isinstance(rows,list) or [r["step"] for r in rows]!=list(range(1,count+1)):
            raise ValueError("Incomplete training trial sequence")
        for row in rows:
            ms=positive(row,"gpu_ms")
            positive(row,"wall_seconds")
            rate=positive(row,"tokens_per_second")
            if not math.isclose(rate,2048000/ms,rel_tol=1e-8):
                raise ValueError("Inconsistent token rate")
            if kind=="training":
                positive(row,"loss")
        median=statistics.median(r["tokens_per_second"] for r in rows)
        if not math.isclose(positive(summary,"median_"+kind+"_tps"),median,rel_tol=1e-8):
            raise ValueError("Training median differs from trials")
    rows=trials["training"]
    if not math.isclose(positive(summary,"median_training_wall_ms"),statistics.median(r["wall_seconds"]*1000 for r in rows),rel_tol=1e-8):
        raise ValueError("Training wall median differs from trials")
    for key, row in (("initial_measured_loss",rows[0]),("final_measured_loss",rows[-1])):
        if positive(summary,key)!=row["loss"]:
            raise ValueError("Loss summary differs from trials")
    for key in ("inference_peak_allocated_mib","training_peak_allocated_mib","training_peak_reserved_mib"):
        positive(summary,key)
    return summary

def training_result(dest, mode):
    from lab_report import load
    reports=list((dest/"reports").glob("real-ai-b4s512-*/summary.json"))
    if len(reports)!=1:
        raise ValueError("Expected exactly one training report")
    data,_=load(reports[0])
    trials,_=load(reports[0].with_name("trials.json"))
    result=validate_training(data,trials,mode)
    return {"training_summary":result,"summary_path":str(reports[0].relative_to(dest)),
            "notice":"Synthetic-input real-model experiment; no model quality or automatic tuning claim."}

def run(case, destination, cooldown_seconds=0):
    source, kind = verified_source(case)
    compiler = shutil.which("nvcc") if kind == "cuda" else None
    if kind == "cuda" and not compiler:
        raise ValueError("CUDA toolkit nvcc is required for native workloads")
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    summary = {"case":case,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
               "phase":"preflight","status":"INCOMPLETE",
               "notice":"Experimental reference profile; sampled safety checks cannot guarantee hardware stability."}
    try:
        summary["initial"] = cooldown(cooldown_seconds)
        mode = None
        extra_guard = None
        if case == "bf16-training":
            mode = training_mode()
            training_guard(mode, True)
            extra_guard = lambda initial: training_guard(mode, initial)
        baseline = throttle_counts()
        summary["throttle_counter_values_before"] = sorted(baseline.values())
        if kind == "cuda":
            summary["phase"] = "build"
            binary = dest / "workload"
            monitored([compiler,"-O3","-arch=sm_89",str(source),"-o",str(binary)],
                      dest/"build.log",dest/"telemetry.jsonl",dest,baseline=baseline)
            summary["phase"] = "post-build cooldown"
            cooldown(cooldown_seconds)
            verify_throttle(baseline)
            command = [str(binary)]
        else:
            command = [sys.executable,str(source)]
            if case == "bf16-training":
                command.append("bf16")
        summary["phase"] = "workload"
        monitored(command,dest/"workload.log",dest/"telemetry.jsonl",dest,baseline=baseline,extra_guard=extra_guard)
        summary["phase"] = "verification"
        verify_throttle(baseline)
        summary["result"] = training_result(dest,mode) if case == "bf16-training" else check_result(case,(dest/"workload.log").read_text())
        summary["status"] = "PASS"
        summary["phase"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        summary["status"]="BLOCKED" if isinstance(exc, PreflightBlocked) and summary["phase"] in ("preflight", "post-build cooldown") else "FAILED"
        summary["error"]=str(exc) or type(exc).__name__
        raise
    finally:
        (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary
