"""Bounded portable CUDA GEMM pilot and evidence-scoped configuration report."""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from lab_community import inventory, cpu_temp, readiness, target_state
from lab_hardware import ARCHITECTURES, power_state
from lab_benchmark import cpu_load
from lab_optimize import available_ram
from lab_report import load

SOURCE=Path(__file__).resolve()
SAMPLES=5
SIZES=(256,512,1024,2048)
MAX_SECONDS=45
MIN_GAIN=0.03


def protocol(g):
    free=g["memory_free_mib"]
    arch=ARCHITECTURES.get(g["compute_capability"])
    if arch is None or free is None or free<2048:
        raise ValueError("Known architecture and at least 2048 MiB free VRAM required")
    # Conservative pilot tiers, not a maximum allocatable size estimate.
    limit=512 if free<3072 else 1024 if free<6144 else 2048
    precisions=["fp32","fp16"]
    if g["architecture_candidates"]["bf16_tensor_candidate"]:
        precisions.append("bf16")
    if g["architecture_candidates"]["tf32_tensor_candidate"]:
        precisions.append("tf32")
    return {"sizes":[s for s in SIZES if s<=limit],"precisions":precisions,
            "samples":SAMPLES,"seed":42,"input":"integer[-1,1]",
            "scope":"synthetic-gemm-only","deadline_seconds":MAX_SECONDS}


def identity(g):
    return {k:g[k] for k in ("name","pci_device_id","compute_capability","driver","memory_total_mib","power_cap_w")}


def guard(initial=True, expected=None):
    if platform.system()!="Linux" or os.geteuid()==0:
        raise ValueError("Portable benchmark requires non-root Linux")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None,"0"):
        raise ValueError("Custom CUDA device selection requires review")
    if power_state() not in ("ac_connected","no_battery_detected"):
        raise ValueError("AC/desktop power state unavailable")
    g=readiness(inventory(),cpu_temp(),initial=initial)
    if expected is not None and identity(g)!=expected:
        raise ValueError("GPU identity or measured power cap changed")
    if initial:
        ram=available_ram()
        if ram is None or ram<4096 or cpu_load()>20:
            raise ValueError("Requires idle CPU and 4096 MiB available host RAM")
        protocol(g)
    return g


def validate_rows(plan, rows):
    expected=[(n,p) for n in plan["sizes"] for p in plan["precisions"]]
    if not isinstance(rows,list) or [(r["size"],r["precision"]) for r in rows]!=expected:
        raise ValueError("Incomplete or unordered benchmark grid")
    output=[]
    for row in rows:
        n=row["size"]
        if type(n) is not int or type(row["exact_match"]) is not bool or type(row["finite"]) is not bool:
            raise ValueError("Invalid result metadata")
        times=row["wall_seconds"]
        if not isinstance(times,list) or len(times)!=SAMPLES or any(type(t) not in (int,float) or not math.isfinite(t) or t<=0 for t in times):
            raise ValueError("Invalid timings")
        peak=row["peak_allocated_mib"]
        if type(peak) not in (int,float) or not math.isfinite(peak) or peak<=0:
            raise ValueError("Invalid memory")
        output.append({**row,"median_wall_tflops":2*n**3/statistics.median(times)/1e12})
    return output


def recommend(rows, sizes):
    choices=[]
    for n in sizes:
        group=[r for r in rows if r["size"]==n and r["finite"] and r["exact_match"]]
        base=next((r for r in group if r["precision"]=="fp32"),None)
        if base is None:
            raise ValueError("FP32 correctness baseline failed")
        best=max(group,key=lambda r:r["median_wall_tflops"])
        if best["median_wall_tflops"]<base["median_wall_tflops"]*(1+MIN_GAIN):
            best=base
        choices.append({"matrix_size":n,"precision":best["precision"],
                        "median_wall_tflops":best["median_wall_tflops"],
                        "gain_vs_fp32_percent":100*(best["median_wall_tflops"]/base["median_wall_tflops"]-1),
                        "peak_allocated_mib":best["peak_allocated_mib"]})
    return choices


def worker(plan_path):
    # Parent-selected protocol is immutable for this run; recheck live headroom.
    requested,_=load(plan_path)
    g=guard()
    live=protocol(g)
    plan=requested["protocol"]
    if requested["identity"]!=identity(g) or plan["precisions"]!=live["precisions"] or any(n not in live["sizes"] for n in plan["sizes"]):
        raise ValueError("Parent plan no longer fits current device")
    if plan!={**live,"sizes":plan["sizes"]} or plan["sizes"] not in [list(SIZES[:i]) for i in (2,3,4)]:
        raise ValueError("Invalid parent protocol")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError("Existing CUDA-enabled PyTorch with one visible device required")
    if "%d.%d"%torch.cuda.get_device_capability(0)!=g["compute_capability"]:
        raise ValueError("CUDA capability mismatch")
    if "bf16" in plan["precisions"] and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Native BF16 runtime support unavailable")
    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(42)
    rows=[]
    with torch.inference_mode():
        for n in plan["sizes"]:
            a=torch.randint(-1,2,(n,n),generator=gen,dtype=torch.int32).float()
            b=torch.randint(-1,2,(n,n),generator=gen,dtype=torch.int32).float()
            # FP32 CPU sums of these integer values are exact.
            ref=a@b
            for p in plan["precisions"]:
                guard(initial=False,expected=identity(g))
                torch.set_float32_matmul_precision("high" if p=="tf32" else "highest")
                torch.backends.cuda.matmul.allow_tf32=p=="tf32"
                dtype={"fp32":torch.float32,"tf32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}[p]
                x=a.to(device="cuda",dtype=dtype)
                y=b.to(device="cuda",dtype=dtype)
                # BF16 output rounds integer sums above 256; compare against
                # correctly rounded reference in the actual output dtype.
                expected=ref.to(dtype).float()
                z=x@y
                torch.cuda.synchronize()
                exact=bool(torch.equal(z.float().cpu(),expected))
                finite=bool(torch.isfinite(z).all().item())
                del z
                torch.cuda.reset_peak_memory_stats()
                times=[]
                for _ in range(SAMPLES):
                    start=time.perf_counter()
                    z=x@y
                    torch.cuda.synchronize()
                    times.append(time.perf_counter()-start)
                    exact=exact and bool(torch.equal(z.float().cpu(),expected))
                    finite=finite and bool(torch.isfinite(z).all().item())
                    del z
                rows.append({"size":n,"precision":p,"wall_seconds":times,
                             "peak_allocated_mib":torch.cuda.max_memory_allocated()/1024**2,
                             "exact_match":exact,"finite":finite})
                del x,y
    print(json.dumps({"protocol":plan,"identity":identity(g),"torch":str(torch.__version__),
                      "cuda":torch.version.cuda,"rows":rows},allow_nan=False))


def run_portable(destination):
    import signal
    dest=Path(destination).resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    summary={"schema":1,"case":"portable-gemm","status":"BLOCKED","settings_applied":False,
             "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
    try:
        g=guard()
        plan=protocol(g)
        ident=identity(g)
        mode=target_state()
        summary.update(identity=ident,protocol=plan,unlock_target_state=mode,status="FAILED")
        with (dest/"plan.json").open("x") as f:
            json.dump({"identity":ident,"protocol":plan},f,allow_nan=False)
        env=dict(os.environ)
        env.pop("PYTHONOPTIMIZE",None)
        env["CUDA_VISIBLE_DEVICES"]="0"
        env["PYTHONUNBUFFERED"]="1"
        with (dest/"worker.json").open("x") as out,(dest/"worker.log").open("x") as err,(dest/"telemetry.jsonl").open("x") as trace:
            proc=subprocess.Popen([sys.executable,"-B",str(SOURCE),"--worker",str(dest/"plan.json")],
                                  stdout=out,stderr=err,env=env,start_new_session=True)
            started=time.monotonic()
            try:
                while proc.poll() is None:
                    if time.monotonic()-started>=MAX_SECONDS:
                        raise ValueError("Portable workload deadline exceeded")
                    observed=guard(initial=False,expected=ident)
                    if target_state()!=mode:
                        raise ValueError("Unlock target state changed")
                    trace.write(json.dumps({"elapsed_s":time.monotonic()-started,
                                            "gpu_c":observed["gpu_c"],"cpu_c":cpu_temp()})+"\n")
                    trace.flush()
                    time.sleep(.25)
                if proc.returncode:
                    raise ValueError("Worker failed; inspect private worker.log")
                guard(initial=False,expected=ident)
                if target_state()!=mode:
                    raise ValueError("Unlock target state changed")
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait(timeout=5)
        data,digest=load(dest/"worker.json")
        if data["protocol"]!=plan or data["identity"]!=ident:
            raise ValueError("Worker protocol or identity mismatch")
        for k in ("torch","cuda"):
            if not isinstance(data.get(k),str) or not data[k]:
                raise ValueError("Missing runtime metadata")
        rows=validate_rows(plan,data["rows"])
        summary.update(rows=rows,torch=data["torch"],cuda=data["cuda"],worker_sha256=digest)
        summary["recommendations"]=recommend(rows,plan["sizes"])
        summary["status"]="PASS" if all(r["finite"] and r["exact_match"] for r in rows) else "PARTIAL"
        summary["notice"]="Small synthetic GEMM pilot only; TF32 is a requested math mode, not proof of native instruction use. Not a training, model quality, unlock or sustained performance claim."
    except (Exception,KeyboardInterrupt) as exc:
        summary["error"]=str(exc) or type(exc).__name__
        raise
    finally:
        (dest/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


def export_profile(path):
    data,digest=load(path)
    if data.get("schema")!=1 or data.get("case")!="portable-gemm" or data.get("status") not in ("PASS","PARTIAL") or data.get("settings_applied") is not False:
        raise ValueError("Completed portable report required")
    if data.get("source_sha256")!=hashlib.sha256(SOURCE.read_bytes()).hexdigest():
        raise ValueError("Report source revision differs; use matching checkout")
    plan=data["protocol"]
    sizes=plan["sizes"]
    precisions=plan["precisions"]
    if sizes not in [list(SIZES[:i]) for i in (2,3,4)] or precisions not in (["fp32","fp16"],["fp32","fp16","bf16","tf32"]):
        raise ValueError("Unrecognized protocol")
    if plan!={"sizes":sizes,"precisions":precisions,"samples":SAMPLES,"seed":42,
              "input":"integer[-1,1]","scope":"synthetic-gemm-only","deadline_seconds":MAX_SECONDS}:
        raise ValueError("Unrecognized protocol")
    rows=validate_rows(plan,data["rows"])
    choices=recommend(rows,sizes)
    if choices!=data["recommendations"]:
        raise ValueError("Recommendation mismatch")
    return {"schema":1,"kind":"portable-gemm-profile","evidence_sha256":digest,
            "identity":data["identity"],"torch":data["torch"],"cuda":data["cuda"],
            "recommendations":choices,"settings_applied":False,"execution_allowed":False,
            "notice":"Offline report-derived suggestions, not an authenticated report or authorization. Recheck device, driver and workload before use."}


if __name__=="__main__":
    if len(sys.argv)!=3 or sys.argv[1]!="--worker":
        raise SystemExit("Use tensorctl portable-benchmark --run --out NEW_DIRECTORY")
    worker(sys.argv[2])
