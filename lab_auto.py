"""Unified adaptive workflow: read-only planning, explicitly opted-in GEMM pilot."""
import json
from pathlib import Path
from lab_hardware import discover
from lab_portable import run_portable, export_profile, protocol

def auto_plan():
    result=discover()
    route=result["recommended_route"]
    result["portable_candidate"]=False
    result["portable_protocol"]=None
    if route in ("community-smoke","reference-preflight"):
        try:
            result["portable_protocol"]=protocol(result["gpus"][0])
            ram=result["host"]["available_ram_mib"]
            if ram is None or ram<4096:
                raise ValueError("At least 4096 MiB available RAM required")
            result["portable_candidate"]=True
        except ValueError as exc:
            result["portable_protocol"]=None
            result["blockers"].append(str(exc))
    result["auto_next_command"]="tensorctl auto --run --out NEW_DIRECTORY" if result["portable_candidate"] else "tensorctl hardware-plan"
    return result

def write_json(path,value):
    with path.open("x") as handle:
        json.dump(value,handle,indent=2,allow_nan=False)
        handle.write("\n")

def run_auto(destination):
    root=Path(destination).resolve()
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    result={"schema":1,"case":"adaptive-gemm","status":"BLOCKED",
            "phase":"discovery","settings_applied":False,"unlock_installed":False}
    try:
        plan=auto_plan()
        write_json(root/"hardware-plan.json",plan)
        if not plan["portable_candidate"]:
            result["blockers"]=plan["blockers"]
            return result
        result.update(status="FAILED",phase="benchmark")
        data=run_portable(root/"benchmark")
        result["benchmark_status"]=data["status"]
        result["phase"]="export"
        profile=export_profile(root/"benchmark"/"summary.json")
        write_json(root/"profile.json",profile)
        result.update(status=data["status"],phase="complete",
                      recommendations=profile["recommendations"],
                      notice="GEMM-specific advice only. No installation of unlock, system or model setting changes.")
        return result
    except (Exception,KeyboardInterrupt) as exc:
        result["error"]=str(exc) or type(exc).__name__
        raise
    finally:
        write_json(root/"summary.json",result)
