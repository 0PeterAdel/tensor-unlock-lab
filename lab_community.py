"""Portable opt-in capability inventory and tiny CUDA correctness smoke test.

No firmware, driver, boot, power, security or model changes. No dependencies installed.
This is deliberately separate from the reference-device performance runner.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

FIELDS=("name","pci.device_id","compute_cap","driver_version","memory.total",
        "memory.free","temperature.gpu","enforced.power.limit","utilization.gpu")
SOURCE=Path(__file__).resolve()


def number(value):
    try:
        n=float(value)
        return n if math.isfinite(n) and n>=0 else None
    except (ValueError,TypeError):
        return None


def parse_inventory(output):
    rows=list(csv.reader(output.splitlines(),skipinitialspace=True))
    if not 1<=len(rows)<=32 or any(len(r)!=len(FIELDS) for r in rows):
        raise ValueError("Unexpected NVIDIA inventory")
    result=[]
    for r in rows:
        name,pci,cc,driver,*metrics=r
        if not re.fullmatch(r"[A-Za-z0-9 ._()+/-]{1,120}",name) or not re.fullmatch(r"0x[0-9a-fA-F]{8}",pci) or not re.fullmatch(r"[0-9]+\.[0-9]+",cc) or not re.fullmatch(r"[0-9.]{1,40}",driver):
            raise ValueError("Invalid GPU identity")
        major,minor=map(int,cc.split("."))
        native={"fp32":True,"fp16_tensor_candidate":major>=7,
                "bf16_tensor_candidate":major>=8,"tf32_tensor_candidate":major>=8,
                "fp8_tensor_candidate":(major,minor) in ((8,9),(9,0),(10,0),(10,3),(12,0),(12,1))}
        result.append({"name":name,"pci_device_id":pci.lower(),"compute_capability":cc,
                       "driver":driver,"memory_total_mib":number(metrics[0]),
                       "memory_free_mib":number(metrics[1]),"gpu_c":number(metrics[2]),
                       "power_cap_w":number(metrics[3]),"gpu_busy_percent":number(metrics[4]),
                       "architecture_candidates":native})
    return result


def inventory():
    result=subprocess.run(["nvidia-smi","--query-gpu="+",".join(FIELDS),
                           "--format=csv,noheader,nounits"],capture_output=True,text=True,
                          check=True,timeout=10)
    return parse_inventory(result.stdout)


def target_state():
    if platform.system()!="Linux":
        return "unknown"
    path=Path("/sys/module/gpu_unlock/parameters/targets")
    try:
        value=path.read_text().strip()
    except FileNotFoundError:
        return "not_detected" if not path.parent.parent.exists() else "unknown"
    except OSError:
        return "unknown"
    return "not_configured" if value in ("","(null)") else "configured"


def report():
    return {"schema":1,"kind":"community-inventory","status":"INVENTORY_ONLY",
            "os":platform.system(),"kernel":platform.release(),
            "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "unlock_target_state":target_state(),"gpus":inventory(),
            "settings_applied":False,
            "notice":"Architecture candidates are not execution tests or unlock support. Review before sharing."}


def cpu_temp():
    readings=[]
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            name=(hw/"name").read_text().strip()
            if name not in ("coretemp","k10temp","zenpower"):
                continue
            for label in hw.glob("temp*_label"):
                if label.read_text().strip().startswith(("Package id ","Tctl","Tdie")):
                    readings.append(float(label.with_name(label.name.replace("_label","_input")).read_text())/1000)
        except (OSError,ValueError):
            continue
    if not readings or any(not math.isfinite(v) or not 0<v<120 for v in readings):
        raise ValueError("Reliable CPU package/control temperature unavailable")
    return max(readings)


def readiness(gpus,cpu,initial=True):
    if len(gpus)!=1:
        raise ValueError("Smoke requires exactly one visible NVIDIA GPU")
    g=gpus[0]
    for key in ("gpu_c","memory_free_mib","power_cap_w","gpu_busy_percent"):
        if g.get(key) is None:
            raise ValueError("Missing required sensor: "+key)
    if not 0<cpu<(70 if initial else 85) or not 0<=g["gpu_c"]<(60 if initial else 75):
        raise ValueError("Community smoke thermal gate blocked")
    if g["power_cap_w"]<=0 or (initial and (g["memory_free_mib"]<1024 or g["gpu_busy_percent"]>20)):
        raise ValueError("Community smoke power or idle-resource gate blocked")
    if tuple(map(int,g["compute_capability"].split(".")))<(7,0):
        raise ValueError("Community smoke requires CUDA capability >= 7.0")
    return g


def worker():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError("Exactly one CUDA GPU and existing CUDA PyTorch required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    # Small exact integer-valued products; all sums are within [-256,256].
    gen=torch.Generator().manual_seed(42)
    a=torch.randint(-1,2,(256,256),generator=gen,dtype=torch.int32)
    b=torch.randint(-1,2,(256,256),generator=gen,dtype=torch.int32)
    reference=a.float()@b.float()
    rows=[]
    dtypes=[("fp32",torch.float32),("fp16",torch.float16)]
    try:
        native_bf16=torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native_bf16=False
    if native_bf16:
        dtypes.append(("bf16",torch.bfloat16))
    with torch.inference_mode():
        for name,dtype in dtypes:
            x=a.to(device="cuda",dtype=dtype)
            y=b.to(device="cuda",dtype=dtype)
            out=(x@y).float().cpu()
            rows.append({"precision":name,"exact_match":bool(torch.equal(out,reference)),
                         "finite":bool(torch.isfinite(out).all().item())})
    print(json.dumps({"torch":str(torch.__version__),"cuda":torch.version.cuda,
                      "compute_capability":"%d.%d"%torch.cuda.get_device_capability(0),
                      "bf16_native_reported":bool(native_bf16),"rows":rows}))


def smoke():
    if platform.system()!="Linux" or os.geteuid()==0:
        raise ValueError("Smoke is limited to non-root Linux; inventory is available separately")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None,"0"):
        raise ValueError("Custom CUDA device selection requires review")
    # Fail closed on battery power; desktops without batteries need no laptop AC sensor.
    supplies=Path("/sys/class/power_supply")
    if not supplies.is_dir():
        raise ValueError("Power supply state unavailable")
    entries=[((p/"type").read_text().strip(),p) for p in supplies.iterdir()]
    if any(t=="Battery" for t,p in entries):
        if not any(t=="Mains" and (p/"online").read_text().strip()=="1" for t,p in entries):
            raise ValueError("Connect laptop AC power before smoke")
    before=report()
    g=readiness(before["gpus"],cpu_temp())
    result=subprocess.run([sys.executable,"-B",str(SOURCE),"--worker"],capture_output=True,text=True,
                          timeout=30,check=True)
    after=readiness(inventory(),cpu_temp(),initial=False)
    if any(g[k]!=after[k] for k in ("pci_device_id","compute_capability","driver","power_cap_w")):
        raise ValueError("GPU identity or cap changed")
    data=json.loads(result.stdout)
    if data["compute_capability"]!=g["compute_capability"]:
        raise ValueError("CUDA identity mismatch")
    expected=["fp32","fp16"]+(["bf16"] if data["bf16_native_reported"] is True else [])
    rows=data["rows"]
    if [r["precision"] for r in rows]!=expected:
        raise ValueError("Incomplete smoke grid")
    passed=all(r["exact_match"] is True and r["finite"] is True for r in rows)
    return {**before,"kind":"community-smoke","status":"PASS" if passed else "FAIL",
            "cuda_test":data,"matrix_size":256,"gpu_after_c":after["gpu_c"],
            "notice":"Tiny exact-value matmul only; no performance, unlock, native instruction or sustained stability claim."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true",help="opt in to a tiny CUDA correctness test")
    args=parser.parse_args()
    try:
        data=smoke() if args.smoke else report()
        print(json.dumps(data,indent=2,allow_nan=False))
        return 1 if data["status"]=="FAIL" else 0
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        # Avoid publishing subprocess stderr, paths or private system logs.
        reason=str(exc) if isinstance(exc,ValueError) else type(exc).__name__
        print(json.dumps({"schema":1,"status":"BLOCKED","reason":reason,
                          "settings_applied":False},indent=2))
        return 1


if __name__=="__main__":
    if sys.argv[1:]==["--worker"]:
        worker()
    else:
        raise SystemExit(main())
