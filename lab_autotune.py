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

def validate_accuracy(row, vocab_size):
    """Validate diagnostic counters before trusting the reported verdict."""
    d=row["accuracy"]
    if type(vocab_size) is not int or not 1<=vocab_size<=1000000:
        raise ValueError("Invalid vocabulary size")
    total=TOKENS*vocab_size
    for key,limit in (("logit_values",total),("positions",TOKENS),
                      ("nonfinite_values",total),("outside_tolerance_values",total),
                      ("top1_mismatches",TOKENS)):
        if type(d[key]) is not int or not 0<=d[key]<=limit:
            raise ValueError("Invalid accuracy counter")
    if d["logit_values"]!=total or d["positions"]!=TOKENS:
        raise ValueError("Incomplete accuracy coverage")
    for key in ("max_abs_error","mean_abs_error"):
        v=d[key]
        if d["nonfinite_values"]:
            if v is not None:
                raise ValueError("Nonfinite outputs require null error metrics")
        elif type(v) not in (int,float) or not math.isfinite(v) or v<0:
            raise ValueError("Invalid accuracy error metric")
    if not d["nonfinite_values"] and d["mean_abs_error"]>d["max_abs_error"]:
        raise ValueError("Inconsistent error statistics")
    expected=not any(d[k] for k in ("nonfinite_values","outside_tolerance_values","top1_mismatches"))
    if row["accuracy_pass"] is not expected:
        raise ValueError("Accuracy verdict inconsistent with diagnostics")


def compare_logits(torch, actual, expected, counters, fp32_compare=False):
    """Bound temporary buffers by comparing at most 64 token positions at once."""
    if actual.shape!=expected.shape or actual.ndim!=3:
        raise ValueError("Unexpected logits shape")
    vocab=actual.shape[-1]
    a=actual.reshape(-1,vocab)
    e=expected.reshape(-1,vocab)
    for start in range(0,a.shape[0],64):
        av=a[start:start+64]
        ev=e[start:start+64]
        if fp32_compare:
            av,ev=av.float(),ev.float()
        finite=torch.isfinite(av)&torch.isfinite(ev)
        counters["logit_values"]+=av.numel()
        counters["positions"]+=av.shape[0]
        counters["nonfinite_values"]+=int((~finite).sum().item())
        counters["outside_tolerance_values"]+=int((~torch.isclose(av,ev,rtol=RTOL,atol=ATOL)).sum().item())
        counters["top1_mismatches"]+=int((av.argmax(-1)!=ev.argmax(-1)).sum().item())
        delta=(av.float()-ev.float()).abs().masked_fill(~finite,0)
        counters["max_abs_error"]=max(counters["max_abs_error"],float(delta.max().item()))
        counters["abs_error_sum"]+=float(delta.sum(dtype=torch.float64).item())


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

def audit_grid():
    return [(precision,b) for precision in ("fp32","bf16") for b in BATCHES]


def validate_audit(rows, vocab_size):
    if not isinstance(rows,list) or [(r["precision"],r["microbatch"]) for r in rows]!=audit_grid():
        raise ValueError("Incomplete precision audit grid")
    for row in rows:
        if type(row["microbatch"]) is not int:
            raise ValueError("Invalid audit microbatch")
        validate_accuracy(row,vocab_size)
        digest=row["output_sha256"]
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid output digest")
    return {"reference":"fp32-batch4","comparisons":rows,
            "settings_applied":False,"selection_performed":False,
            "notice":"Diagnostic agreement with a same-device FP32 reference, not a model-quality or hardware-causation verdict."}


def precision_audit(torch, model, x, check):
    # Full FP32 model forward with TF32 disabled; same SDPA policy as tuner.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.inference_mode(),torch.autocast("cuda",enabled=False):
        check()
        reference=model(input_ids=x,use_cache=False).logits
        if reference.dtype!=torch.float32:
            raise ValueError("FP32 reference dtype required")
        if not torch.isfinite(reference).all().item():
            raise ValueError("Nonfinite FP32 reference")
    rows=[]
    for precision,b in audit_grid():
        check()
        counters={"logit_values":0,"positions":0,"nonfinite_values":0,
                  "outside_tolerance_values":0,"top1_mismatches":0,
                  "max_abs_error":0.0,"abs_error_sum":0.0}
        digest=hashlib.sha256()
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,enabled=precision=="bf16"):
            for i in range(0,4,b):
                check()
                actual=model(input_ids=x[i:i+b],use_cache=False).logits
                compare_logits(torch,actual,reference[i:i+b],counters,fp32_compare=True)
                # Hash ordered FP32-cast logits without writing raw model outputs.
                flat=actual.reshape(-1,actual.shape[-1])
                for start in range(0,flat.shape[0],64):
                    digest.update(flat[start:start+64].float().cpu().contiguous().numpy().tobytes())
                del flat,actual
        total_error=counters.pop("abs_error_sum")
        if counters["nonfinite_values"]:
            counters["max_abs_error"]=None
            counters["mean_abs_error"]=None
        else:
            counters["mean_abs_error"]=total_error/counters["logit_values"]
        rows.append({"precision":precision,"microbatch":b,"accuracy":counters,
                     "accuracy_pass":not any(counters[k] for k in
                         ("nonfinite_values","outside_tolerance_values","top1_mismatches")),
                     "output_sha256":digest.hexdigest()})
    return rows


def worker(audit=False):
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
    if audit:
        data={"schema":1,"audit":"fp32-reference","model":MODEL,"revision":REVISION,
              "mode":mode,"torch":str(torch.__version__),"cuda":torch.version.cuda,
              "gpu":torch.cuda.get_device_name(0),"sequence":512,"total_sequences":4,
              "seed":20261128,"vocab_size":model.config.vocab_size,"rtol":RTOL,"atol":ATOL,
              "reference":"fp32-batch4","tf32":False,
              "input_sha256":hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest(),
              "rows":precision_audit(torch,model,x,check)}
        check()
        with Path("candidate-results.json").open("x") as f:
            json.dump(data,f,indent=2)
        print(json.dumps(data,indent=2),flush=True)
        return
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
            counters={"logit_values":0,"positions":0,"nonfinite_values":0,
                      "outside_tolerance_values":0,"top1_mismatches":0,
                      "max_abs_error":0.0,"abs_error_sum":0.0}
            for i in range(0,4,b):
                actual=forward(x[i:i+b])
                expected=reference[i:i+b]
                compare_logits(torch,actual,expected,counters)
                del actual,expected
            total_error=counters.pop("abs_error_sum")
            if counters["nonfinite_values"]:
                counters["max_abs_error"]=None
                counters["mean_abs_error"]=None
            else:
                counters["mean_abs_error"]=total_error/counters["logit_values"]
            rows[b]["accuracy"]=counters
            rows[b]["accuracy_pass"]=not any(counters[k] for k in
                ("nonfinite_values","outside_tolerance_values","top1_mismatches"))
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
    data={"schema":2,"vocab_size":model.config.vocab_size,"model":MODEL,"revision":REVISION,"mode":mode,
          "torch":str(torch.__version__),"cuda":torch.version.cuda,
          "gpu":torch.cuda.get_device_name(0),"sequence":512,"total_sequences":4,
          "seed":20261128,"precision":"bf16","rtol":RTOL,"atol":ATOL,
          "rows":[rows[b] for b in BATCHES]}
    with Path("candidate-results.json").open("x") as f:
        json.dump(data,f,indent=2)
    print(json.dumps(data,indent=2),flush=True)

def run_tune(destination,cooldown_seconds=0,audit=False):
    from lab_report import load
    dest=Path(destination).resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    summary={"status":"INCOMPLETE","phase":"preflight",
             "case":"fp32-reference-audit" if audit else "bf16-forward-microbatch","settings_applied":False,
             "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        summary["initial"]=cooldown(cooldown_seconds)
        mode=training_mode()
        training_guard(mode,True)
        baseline=throttle_counts()
        summary["phase"]="workload"
        monitored([sys.executable,"-B",str(Path(__file__).resolve()),"--audit-worker" if audit else "--worker"],
                  dest/"workload.log",dest/"telemetry.jsonl",dest,
                  baseline=baseline,extra_guard=lambda initial:training_guard(mode,initial))
        summary["phase"]="verification"
        verify_throttle(baseline)
        data,digest=load(dest/"candidate-results.json")
        expected={"schema":2,"model":MODEL,"revision":REVISION,"mode":mode,
                  "sequence":512,"total_sequences":4,"seed":20261128,"precision":"bf16",
                  "rtol":RTOL,"atol":ATOL}
        if audit:
            expected.pop("precision")
            expected.update(schema=1,audit="fp32-reference",reference="fp32-batch4",tf32=False)
        if any(data.get(k)!=v for k,v in expected.items()):
            raise ValueError("Unexpected candidate protocol")
        for key in ("torch","cuda","gpu"):
            if not isinstance(data.get(key),str) or not data[key]:
                raise ValueError("Missing environment metadata")
        if audit:
            summary["result"]=validate_audit(data["rows"],data["vocab_size"])
            digest_input=data["input_sha256"]
            if not isinstance(digest_input,str) or len(digest_input)!=64 or any(c not in "0123456789abcdef" for c in digest_input):
                raise ValueError("Invalid input digest")
            summary["protocol"]={k:v for k,v in data.items() if k!="rows"}
        else:
            for row in data["rows"]:
                validate_accuracy(row,data["vocab_size"])
            summary["result"]=select(data["rows"])
        summary["vocab_size"]=data["vocab_size"]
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
    if sys.argv[1:] not in (["--worker"],["--audit-worker"]):
        raise SystemExit("Use tensorctl tune or precision-audit --run --out NEW_DIRECTORY")
    worker(audit=sys.argv[1:] == ["--audit-worker"])
