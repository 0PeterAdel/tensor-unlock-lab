"""Evidence-scoped workload profiles; no launch, power change or dependency install."""
import math
from pathlib import Path

PROFILES = {
    "bf16-training": {
        "model":"HuggingFaceTB/SmolLM2-135M",
        "settings":{"autocast":"bf16","weights":"fp32","batch":4,"sequence":512,
                    "optimizer":"AdamW","learning_rate":1e-5,"attention":"sdpa","use_cache":False},
        "min_free_vram_mib":6000,"min_available_ram_mib":4096,"turbo_disabled_required":True,
        "evidence":"Short historical synthetic-input training, one stock and three unlocked runs; not general model training advice.",
        "historical_gain_percent":16.30,
        "validation":"Guarded historical training runner passed an author-reported reference-device run."
    },
    "qwen-small": {
        "model":"qwen3:0.6b","settings":{"quantization":"Q4_K_M","num_ctx":2048,"num_batch":512,"num_predict":128,"temperature":0,"seed":42,"think":False},
        "min_free_vram_mib":2500,"min_available_ram_mib":3072,"turbo_disabled_required":False,
        "evidence":"Historical five-prompt Ollama test; output hash equivalence pending.",
        "historical_gain_percent":1.57,
        "validation":"Decode gain only; not a demonstrated useful acceleration."
    },
    "qwen-4b": {
        "model":"qwen3.5:4b","settings":{"quantization":"Q4_K_M","num_ctx":2048,"num_batch":512,"num_predict":128,"temperature":0,"seed":42,"think":False},
        "min_free_vram_mib":5500,"min_available_ram_mib":5120,"turbo_disabled_required":False,
        "evidence":"Historical five-prompt Ollama test; output hash equivalence pending.",
        "historical_gain_percent":-0.28,
        "validation":"Decode did not improve; no acceleration recommendation."
    }
}

def numeric(value):
    try:
        n=float(value)
        return n if math.isfinite(n) and n>=0 else None
    except (ValueError,TypeError):
        return None

def optimization_plan(inventory, setup, workload, ram_mib, turbo, preflight_error):
    profile=PROFILES[workload]
    gpu=inventory["gpus"][0] if len(inventory["gpus"])==1 else {}
    free=numeric(gpu.get("memory.free"))
    power=numeric(gpu.get("enforced.power.limit"))
    ram=numeric(ram_mib)
    blockers=[]
    if not setup["reference_profile_match"]:
        blockers.append("Outside historical reference device profile")
    if power is None or not 79.9<=power<=80.1:
        blockers.append("Measured power limit differs from historical 80 W condition")
    if free is None or free<profile["min_free_vram_mib"]:
        blockers.append("Insufficient or unknown free VRAM for historical workload")
    if ram is None or ram<profile["min_available_ram_mib"]:
        blockers.append("Insufficient or unknown available RAM for historical workload")
    if profile["turbo_disabled_required"] and turbo!="1":
        blockers.append("Historical training used CPU Turbo disabled; no automatic change")
    if preflight_error:
        blockers.append("Reference preflight: "+preflight_error)
    return {"status":"BLOCKED" if blockers else "PROFILE_CANDIDATE",
            "workload":workload,"profile":profile,"observed":{"free_vram_mib":free,
            "power_cap_w":power,"available_ram_mib":ram,"cpu_no_turbo":turbo},
            "configuration_state":setup["configuration_state"],
            "blockers":blockers,"execution_allowed":False,"settings_applied":False,
            "notice":"Historical candidate, not an automatic tuner, readiness authorization or expected speedup. No workload or system change."}

def available_ram():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                parts=line.split()
                if len(parts)==3 and parts[2]=="kB":
                    return int(parts[1])/1024
    except (OSError,ValueError):
        pass
    return None
