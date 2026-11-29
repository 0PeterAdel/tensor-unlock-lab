"""Read-only adaptive hardware routing; never execution authorization."""
import argparse
import importlib.util
import json
import os
import platform
import subprocess
from pathlib import Path

from lab_community import report, cpu_temp, readiness
from lab_optimize import available_ram

ARCHITECTURES={"7.0":"volta","7.2":"volta","7.5":"turing",
               "8.0":"ampere","8.6":"ampere","8.7":"ampere","8.9":"ada",
               "9.0":"hopper","10.0":"blackwell","10.3":"blackwell",
               "12.0":"blackwell","12.1":"blackwell"}


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def power_state():
    if platform.system()!="Linux":
        return "unknown"
    supplies=Path("/sys/class/power_supply")
    try:
        if not supplies.is_dir():
            return "unknown"
        entries=[((p/"type").read_text().strip(),p) for p in supplies.iterdir()]
        if not any(t=="Battery" for t,p in entries):
            return "no_battery_detected"
        if any(t=="Mains" and (p/"online").read_text().strip()=="1" for t,p in entries):
            return "ac_connected"
        return "battery_or_ac_unknown"
    except OSError:
        return "unknown"


def host_environment():
    system=platform.system()
    cpu=None
    if system=="Linux":
        try:
            cpu=cpu_temp()
        except (OSError,ValueError):
            pass
    try:
        torch_present=importlib.util.find_spec("torch") is not None
    except (ImportError,ValueError):
        torch_present=False
    return {"os":system,"machine":platform.machine(),"kernel":platform.release(),
            "system_model":read("/sys/class/dmi/id/product_name") if system=="Linux" else None,
            "logical_cpus":os.cpu_count(),
            "available_ram_mib":available_ram() if system=="Linux" else None,
            "cpu_c":cpu,"power_state":power_state(),
            "cpu_no_turbo":read("/sys/devices/system/cpu/intel_pstate/no_turbo") if system=="Linux" else None,
            "torch_present":torch_present,"cuda_verified":False,
            "normal_user":bool(hasattr(os,"geteuid") and os.geteuid()!=0),
            "custom_cuda_selection":os.environ.get("CUDA_VISIBLE_DEVICES") not in (None,"0")}


def choose_route(host,gpus,inventory_error=None):
    """Pure policy: unknown values never grant access."""
    devices=[]
    for gpu in gpus:
        arch=ARCHITECTURES.get(gpu["compute_capability"],"unknown")
        precision=["fp32"]
        for name in ("fp16","bf16","tf32","fp8"):
            if arch!="unknown" and gpu["architecture_candidates"].get(name+"_tensor_candidate") is True:
                precision.append(name)
        devices.append({**gpu,"architecture":arch,"precision_candidates":precision,
                        "precision_execution_verified":False})
    profile="offline-only"
    route="offline-only"
    blockers=[]
    next_command=None
    reference=False
    if inventory_error:
        blockers.append(inventory_error)
    if devices:
        profile=devices[0]["architecture"] if len(devices)==1 else "multi-gpu"
        route="inventory-only"
        next_command="tensorctl community-probe"
        g=devices[0]
        reference=(len(devices)==1 and host["os"]=="Linux"
                   and g["pci_device_id"]=="0x28e010de" and g["compute_capability"]=="8.9"
                   and "PHN16-72" in (host.get("system_model") or ""))
        if reference:
            profile="ada-reference"
        if host["os"]!="Linux" or not host["normal_user"]:
            blockers.append("GPU execution requires non-root Linux in this release")
        if len(devices)!=1:
            blockers.append("Multiple GPUs: inventory only until device selection is validated")
        if g["architecture"]=="unknown":
            blockers.append("Unreviewed compute capability")
        if host["custom_cuda_selection"]:
            blockers.append("Custom CUDA device selection requires review")
        if host["power_state"] not in ("ac_connected","no_battery_detected"):
            blockers.append("AC or desktop power state not established")
        if not host["torch_present"]:
            blockers.append("Existing PyTorch is not discoverable; no automatic dependency install")
        if host.get("cpu_c") is None:
            blockers.append("Reliable CPU temperature unavailable")
        else:
            try:
                readiness(gpus,host["cpu_c"])
            except ValueError as exc:
                blockers.append(str(exc))
        if not blockers:
            route="community-smoke"
            next_command="tensorctl community-smoke --run"
        if reference and not blockers and g["power_cap_w"] is not None and 79.9<=g["power_cap_w"]<=80.1:
            route="reference-preflight"
            next_command="tensorctl preflight"
    else:
        blockers.append("No usable NVIDIA inventory; offline commands remain available")
    return {"schema":1,"status":"PLAN_ONLY","profile":profile,"recommended_route":route,
            "host":host,"gpus":devices,"reference_identity_match":reference,
            "blockers":blockers,"next_command":next_command,
            "execution_allowed":False,"settings_applied":False,"unlock_installed":False,
            "notice":"Fresh read-only route, not proof of unlock support or optimal performance. Runtime gates remain independent."}


def discover():
    host=host_environment()
    try:
        inv=report()
        result=choose_route(host,inv["gpus"])
        result["unlock_target_state"]=inv["unlock_target_state"]
        return result
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        return choose_route(host,[],inventory_error="NVIDIA inventory unavailable: "+type(exc).__name__)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(discover(),indent=2,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
