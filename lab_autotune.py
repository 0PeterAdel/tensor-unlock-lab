"""Experimental fixed-input BF16 forward microbatch sweep; no system tuning."""
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

from lab_benchmark import (cooldown, monitored, throttle_counts, verify_throttle,
                           training_mode, training_guard, gate)

MODEL="HuggingFaceTB/SmolLM2-135M"
REVISION="93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
BATCHES=(1,2,4)
ROUNDS=5
TOKENS=2048
RTOL=0.01
ATOL=0.125
MIN_GAIN=0.03

def select(rows):
    if not isinstance(rows,list) or [r["microbatch"] for r in rows]!=list(BATCHES):
        raise ValueError("Incomplete candidate grid")
    result=[]
    for row in rows:
        if type(row["microbatch"]) is not int or type(row["accuracy_pass"]) is not bool:
            raise ValueError("Invalid candidate metadata")
        times=row["wall_seconds"]
        if not isinstance(times,list) or len(times)!=ROUNDS or any(
            type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in times):
            raise ValueError("Invalid timing samples")
        peak=row["peak_allocated_mib"]
        if type(peak) not in (int,float) or not math.isfinite(peak) or peak<=0:
            raise ValueError("Invalid memory measurement")
        result.append({**row,"median_wall_tps":TOKENS/statistics.median(times)})
    baseline=result[-1]
    if not baseline["accuracy_pass"]:
        raise ValueError("Reference output validation failed")
    best=max((r for r in result if r["accuracy_pass"]),key=lambda r:r["median_wall_tps"])
    gain=best["median_wall_tps"]/baseline["median_wall_tps"]-1
    chosen=best if gain>=MIN_GAIN else baseline
    return {"selected_microbatch":chosen["microbatch"],
            "gain_vs_batch4_percent":100*(chosen["median_wall_tps"]/baseline["median_wall_tps"]-1),
            "minimum_gain_percent":MIN_GAIN*100,"candidates":result,
            "settings_applied":False,
            "notice":"Candidate choice for this fixed-input forward workload only; no training, decode or quality claim."}

def worker():
    import os
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    mode=training_mode()
    training_guard(mode,True)
    baseline=throttle_counts()
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(2)
    torch.manual_seed(20261128)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA BF16 required")
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,
        local_files_only=True,torch_dtype=torch.float32,attn_implementation="sdpa").to("cuda").eval()
    if getattr(model.config,"_commit_hash",None)!=REVISION:
        raise ValueError("Unexpected local model revision")
    if sum(p.numel() for p in model.parameters())!=134515008:
        raise ValueError("Unexpected model parameter count")
    model.config.use_cache=False
    x=torch.randint(0,model.config.vocab_size,(4,512),
                    generator=torch.Generator().manual_seed(20261128)).to("cuda")
    rows={b:{"microbatch":b,"wall_seconds":[],"peak_allocated_mib":0} for b in BATCHES}
    def check():
        gate()
        training_guard(mode,False)
        verify_throttle(baseline)
    def forward(part):
        return model(input_ids=part,use_cache=False).logits
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        check()
        reference=forward(x).clone()
        if not torch.isfinite(reference).all().item():
            raise ValueError("Non-finite reference logits")
        # Compare all logits and all top-1 positions against the BF16 batch-4 reference.
        for b in BATCHES:
            check()
            good=True
            for i in range(0,4,b):
                actual=forward(x[i:i+b])
                expected=reference[i:i+b]
                good=good and bool(torch.isfinite(actual).all().item()) and bool(
                    torch.allclose(actual,expected,rtol=RTOL,atol=ATOL)) and bool(
                    torch.equal(actual.argmax(-1),expected.argmax(-1)))
                del actual,expected
            rows[b]["accuracy_pass"]=good
        del reference
        # Rotate candidate order; each sample processes the same four sequences.
        for r in range(ROUNDS):
            order=BATCHES[r%len(BATCHES):]+BATCHES[:r%len(BATCHES)]
            for b in order:
                check()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                for i in range(0,4,b):
                    output=forward(x[i:i+b])
                    del output
                torch.cuda.synchronize()
                rows[b]["wall_seconds"].append(time.perf_counter()-start)
                rows[b]["peak_allocated_mib"]=max(rows[b]["peak_allocated_mib"],
                    torch.cuda.max_memory_allocated()/1024**2)
    check()
    data={"schema":1,"model":MODEL,"revision":REVISION,"mode":mode,
          "torch":str(torch.__version__),"cuda":torch.version.cuda,
          "gpu":torch.cuda.get_device_name(0),"sequence":512,"total_sequences":4,
          "seed":20261128,"precision":"bf16","rtol":RTOL,"atol":ATOL,
          "rows":[rows[b] for b in BATCHES]}
    with Path("candidate-results.json").open("x") as f:
        json.dump(data,f,indent=2)
    print(json.dumps(data,indent=2),flush=True)

def run_tune(destination,cooldown_seconds=0):
    from lab_report import load
    dest=Path(destination).resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    summary={"status":"INCOMPLETE","phase":"preflight",
             "case":"bf16-forward-microbatch","settings_applied":False,
             "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        summary["initial"]=cooldown(cooldown_seconds)
        mode=training_mode()
        training_guard(mode,True)
        baseline=throttle_counts()
        summary["phase"]="workload"
        monitored([sys.executable,"-B",str(Path(__file__).resolve()),"--worker"],
                  dest/"workload.log",dest/"telemetry.jsonl",dest,
                  baseline=baseline,extra_guard=lambda initial:training_guard(mode,initial))
        summary["phase"]="verification"
        verify_throttle(baseline)
        data,digest=load(dest/"candidate-results.json")
        expected={"schema":1,"model":MODEL,"revision":REVISION,"mode":mode,
                  "sequence":512,"total_sequences":4,"seed":20261128,"precision":"bf16",
                  "rtol":RTOL,"atol":ATOL}
        if any(data.get(k)!=v for k,v in expected.items()):
            raise ValueError("Unexpected candidate protocol")
        for key in ("torch","cuda","gpu"):
            if not isinstance(data.get(key),str) or not data[key]:
                raise ValueError("Missing environment metadata")
        summary["result"]=select(data["rows"])
        summary["candidate_sha256"]=digest
        summary["status"]="PASS"
        summary["phase"]="complete"
    except (Exception,KeyboardInterrupt) as exc:
        summary["status"]="BLOCKED" if summary["phase"]=="preflight" else "FAILED"
        summary["error"]=str(exc) or type(exc).__name__
        raise
    finally:
        (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary

if __name__=="__main__":
    if sys.argv[1:]!=["--worker"]:
        raise SystemExit("Use tensorctl tune --run --out NEW_DIRECTORY")
    worker()
