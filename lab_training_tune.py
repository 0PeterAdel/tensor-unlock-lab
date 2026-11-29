"""Guarded, synthetic BF16 training microbatch pilot. No settings applied."""
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

from lab_autotune import MODEL, REVISION
from lab_benchmark import (cooldown, gate, monitored, throttle_counts,
                           training_guard, training_mode, verify_throttle)
from lab_report import load

BATCHES=(4,2,1)
WARMUP=2
STEPS=5
TOTAL=WARMUP+STEPS
LOSS_LIMIT=0.05
UPDATE_LIMIT=0.10
GAIN_LIMIT=0.03
TOKENS=2048


def finite(value, positive=False):
    return type(value) in (int,float) and math.isfinite(value) and (value>0 if positive else value>=0)


def select_training(rows):
    if not isinstance(rows,list) or [r["microbatch"] for r in rows]!=list(BATCHES):
        raise ValueError("Incomplete training grid")
    output=[]
    for row in rows:
        b=row["microbatch"]
        if type(b) is not int or row["accumulation_steps"]!=4//b:
            raise ValueError("Invalid effective batch")
        times=row["wall_seconds"]
        losses=row["losses"]
        if not isinstance(times,list) or len(times)!=STEPS or not all(finite(v,True) for v in times):
            raise ValueError("Invalid training times")
        if not isinstance(losses,list) or len(losses)!=TOTAL or not all(finite(v,True) for v in losses):
            raise ValueError("Invalid loss trajectory")
        if not finite(row["peak_allocated_mib"],True) or not finite(row["peak_reserved_mib"],True) or row["peak_reserved_mib"]<row["peak_allocated_mib"]:
            raise ValueError("Invalid training memory")
        if not finite(row["update_relative_l2"]) or not finite(row["update_l2"],True):
            raise ValueError("Invalid parameter update metrics")
        if row["finite_gradients"] is not True or row["finite_parameters"] is not True:
            raise ValueError("Nonfinite training state")
        delta=max(abs(x-y) for x,y in zip(losses,rows[0]["losses"]))
        accepted=delta<=LOSS_LIMIT and row["update_relative_l2"]<=UPDATE_LIMIT
        output.append({**row,"max_loss_delta":delta,"agreement_pass":accepted,
                       "median_wall_tps":TOKENS/statistics.median(times)})
    baseline=output[0]
    if baseline["update_relative_l2"]!=0 or not baseline["agreement_pass"]:
        raise ValueError("Invalid training reference")
    best=max((r for r in output if r["agreement_pass"]),key=lambda r:r["median_wall_tps"])
    chosen=best if best["median_wall_tps"]>=baseline["median_wall_tps"]*(1+GAIN_LIMIT) else baseline
    return {"candidates":output,"selected_microbatch":chosen["microbatch"],
            "accumulation_steps":chosen["accumulation_steps"],"effective_batch":4,
            "gain_percent":100*(chosen["median_wall_tps"]/baseline["median_wall_tps"]-1),
            "settings_applied":False,"loss_limit":LOSS_LIMIT,"update_relative_l2_limit":UPDATE_LIMIT,
            "notice":"Exploratory short synthetic training pilot; agreement is not model quality or convergence equivalence."}


def update_metrics(torch, model, initial, reference, check):
    update_sq=0.0
    difference_sq=0.0
    # Compare all unique trainable parameters in bounded chunks.
    with torch.no_grad():
        for index,(name,p) in enumerate(model.named_parameters()):
            current=p.detach().reshape(-1)
            original=initial[name].reshape(-1)
            target=reference[name].reshape(-1) if reference is not None else None
            for start in range(0,current.numel(),1048576):
                end=start+1048576
                value=current[start:end]
                delta=value-original[start:end].to(value.device)
                update_sq+=float(delta.square().sum(dtype=torch.float64).item())
                if target is not None:
                    diff=value-target[start:end].to(value.device)
                    difference_sq+=float(diff.square().sum(dtype=torch.float64).item())
            if index%16==0:
                check()
    check()
    if not finite(update_sq,True) or not finite(difference_sq):
        raise ValueError("Invalid full parameter update")
    return math.sqrt(update_sq), math.sqrt(difference_sq)


def worker():
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    mode=training_mode()
    training_guard(mode,True)
    baseline=throttle_counts()
    def check():
        gate()
        training_guard(mode,False)
        verify_throttle(baseline)
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(2)
    torch.manual_seed(20261128)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA BF16 required")
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,
        local_files_only=True,torch_dtype=torch.float32,attn_implementation="sdpa")
    if getattr(model.config,"_commit_hash",None)!=REVISION or sum(p.numel() for p in model.parameters())!=134515008:
        raise ValueError("Unexpected model")
    initial={n:p.detach().clone() for n,p in model.named_parameters()}
    model=model.to("cuda").train()
    model.config.use_cache=False
    gen=torch.Generator().manual_seed(20261128)
    inputs=[torch.randint(0,model.config.vocab_size,(4,512),generator=gen) for _ in range(TOTAL)]
    input_hash=hashlib.sha256()
    for x in inputs:
        input_hash.update(x.contiguous().numpy().tobytes())
    inputs=[x.to("cuda") for x in inputs]
    rows=[]
    reference=None
    reference_norm=None
    for b in BATCHES:
        check()
        torch.manual_seed(20261128)
        with torch.no_grad():
            for n,p in model.named_parameters():
                p.copy_(initial[n])
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,fused=True)
        torch.cuda.reset_peak_memory_stats()
        losses=[]
        times=[]
        for i,x in enumerate(inputs):
            check()
            torch.cuda.synchronize()
            start=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            measured=0.0
            for j in range(0,4,b):
                part=x[j:j+b]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=model(input_ids=part,labels=part,use_cache=False).loss/(4//b)
                measured+=float(loss.detach().item())
                loss.backward()
                del loss
            # Include finite-gradient checks in wall-time measurements.
            gradients=[p.grad for p in model.parameters() if p.requires_grad]
            if any(g is None for g in gradients):
                raise ValueError("Missing gradient")
            if not torch.stack([torch.isfinite(g).all() for g in gradients]).all().item() or not finite(measured,True):
                raise ValueError("Nonfinite training step")
            optimizer.step()
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            losses.append(measured)
            if i>=WARMUP:
                times.append(elapsed)
        peak=torch.cuda.max_memory_allocated()/1024**2
        reserved=torch.cuda.max_memory_reserved()/1024**2
        optimizer.zero_grad(set_to_none=True)
        del gradients,optimizer
        # The full update norm also detects nonfinite final parameters.
        norm,difference=update_metrics(torch,model,initial,reference,check)
        if reference is None:
            reference={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
            reference_norm=norm
        rows.append({"microbatch":b,"accumulation_steps":4//b,"wall_seconds":times,
                     "losses":losses,"peak_allocated_mib":peak,"peak_reserved_mib":reserved,
                     "finite_gradients":True,"finite_parameters":True,
                     "update_l2":norm,"update_relative_l2":difference/reference_norm})
        torch.cuda.empty_cache()
        check()
        print("Completed microbatch",b,flush=True)
    data={"schema":1,"model":MODEL,"revision":REVISION,"mode":mode,"precision":"bf16",
          "effective_batch":4,"sequence":512,"warmup":WARMUP,"steps":STEPS,
          "optimizer":"AdamW","learning_rate":1e-5,"seed":20261128,
          "input_sha256":input_hash.hexdigest(),"torch":str(torch.__version__),
          "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),"rows":rows}
    with Path("training-candidates.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def run_training_tune(destination,cooldown_seconds=0):
    dest=Path(destination).resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    summary={"case":"bf16-training-microbatch","status":"INCOMPLETE","phase":"preflight",
             "settings_applied":False,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        summary["initial"]=cooldown(cooldown_seconds)
        mode=training_mode()
        training_guard(mode,True)
        baseline=throttle_counts()
        summary["phase"]="workload"
        monitored([sys.executable,"-B",str(Path(__file__).resolve()),"--worker"],
                  dest/"workload.log",dest/"telemetry.jsonl",dest,baseline=baseline,
                  extra_guard=lambda initial:training_guard(mode,initial))
        summary["phase"]="verification"
        verify_throttle(baseline)
        data,digest=load(dest/"training-candidates.json")
        expected={"schema":1,"model":MODEL,"revision":REVISION,"mode":mode,"precision":"bf16",
                  "effective_batch":4,"sequence":512,"warmup":WARMUP,"steps":STEPS,
                  "optimizer":"AdamW","learning_rate":1e-5,"seed":20261128}
        if any(data.get(k)!=v for k,v in expected.items()):
            raise ValueError("Training protocol mismatch")
        for key in ("torch","cuda","gpu"):
            if not isinstance(data.get(key),str) or not data[key]:
                raise ValueError("Missing environment metadata")
        h=data.get("input_sha256")
        if not isinstance(h,str) or len(h)!=64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("Invalid input digest")
        summary["result"]=select_training(data["rows"])
        summary["protocol"]={k:v for k,v in data.items() if k!="rows"}
        summary["candidate_sha256"]=digest
        summary["phase"]="complete"
        summary["status"]="PASS"
    except (Exception,KeyboardInterrupt) as exc:
        summary["status"]="BLOCKED" if summary["phase"]=="preflight" else "FAILED"
        summary["error"]=str(exc) or type(exc).__name__
        raise
    finally:
        (dest/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    if sys.argv[1:]!=["--worker"]:
        raise SystemExit("Use tensorctl training-tune --run --out NEW_DIRECTORY")
    worker()
