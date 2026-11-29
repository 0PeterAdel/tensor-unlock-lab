"""Offline comparison of local benchmark summary.json files."""
import hashlib
import json
import math
import statistics
from pathlib import Path

TRAIN_FIELDS = ("model", "parameters", "model_commit", "torch", "cuda", "gpu",
                "precision", "batch", "sequence", "seed", "optimizer",
                "learning_rate", "inference_trials", "training_trials")
TRAIN_METRICS = ("median_training_tps", "median_inference_tps", "median_training_wall_ms")
OLLAMA_METRICS = ("median_prefill_reported_tps", "median_decode_tps", "median_wall_seconds")
PROMPT_FIELDS = ("trial", "prompt_sha256", "prompt_tokens", "cached_tokens",
                 "generated_tokens", "done_reason")

def load(path):
    with Path(path).open('rb') as handle:
        raw = handle.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("Summary exceeds 2 MiB")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data, hashlib.sha256(raw).hexdigest()

def positive(data, key):
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid positive metric: {key}")
    return value

def signature(data, kind):
    if kind == "training":
        if data.get("status") != "PASS":
            raise ValueError("Training summary must have PASS status")
        return {key: data[key] for key in TRAIN_FIELDS}
    trials = data["results"]
    if not isinstance(trials, list) or not trials or data["trials"] != len(trials):
        raise ValueError("Invalid Ollama trial count")
    if [row["trial"] for row in trials] != list(range(1, len(trials)+1)):
        raise ValueError("Unexpected trial ordering")
    return {"model": data["model"], "trials": [
        {key: row[key] for key in PROMPT_FIELDS} for row in trials]}

def compare(stock_paths, unlocked_paths):
    if not stock_paths or not unlocked_paths:
        raise ValueError("Both modes require at least one summary")
    groups = {}
    for mode, paths in (("stock", stock_paths), ("unlocked", unlocked_paths)):
        groups[mode] = [load(path) for path in paths]
        if len({digest for _, digest in groups[mode]}) != len(paths):
            raise ValueError(f"Duplicate summary in {mode} arm")
        if any(data.get("mode") != mode for data, _ in groups[mode]):
            raise ValueError(f"Incorrect mode in {mode} arm")
    reference = groups["stock"][0][0]
    kind = "training" if "median_training_tps" in reference else "ollama"
    metrics = TRAIN_METRICS if kind == "training" else OLLAMA_METRICS
    expected = signature(reference, kind)
    for entries in groups.values():
        for data, _ in entries:
            if signature(data, kind) != expected:
                raise ValueError("Workload metadata differs; comparison rejected")
    results = {}
    for metric in metrics:
        values = {mode: [positive(data, metric) for data, _ in entries]
                  for mode, entries in groups.items()}
        s = statistics.median(values["stock"])
        u = statistics.median(values["unlocked"])
        results[metric] = {"stock": s, "unlocked": u, "change_percent": (u/s-1)*100,
                           "stock_runs": values["stock"], "unlocked_runs": values["unlocked"]}
    audit = None
    if kind == "ollama":
        ref = [r["output_sha256"] for r in reference["results"]]
        audit = {mode: [sum(a == b["output_sha256"] for a,b in zip(ref,data["results"]))
                        for data,_ in entries] for mode,entries in groups.items()}
    return {"kind": kind, "workload": expected, "metrics": results,
            "run_counts": {mode:len(entries) for mode,entries in groups.items()},
            "summary_sha256": {mode:[digest for _,digest in entries] for mode,entries in groups.items()},
            "exact_output_matches_vs_first_stock": audit,
            "limitations": ["Median of run medians, not pooled samples.",
                "Metadata match does not independently verify power, thermals, driver state or model digest.",
                "No statistical significance or long-term stability claim.",
                "Output hash equality is not a model-quality evaluation."]}

def markdown(report):
    lines = ["# Stock vs Unlocked", "", "Workload: " + report["kind"],
             "Runs: stock={stock}, unlocked={unlocked}".format(**report["run_counts"]), "",
             "| Metric | Stock | Unlocked | Change |", "|---|---:|---:|---:|"]
    for key, row in report["metrics"].items():
        lines.append(f"| {key} | {row['stock']:.4f} | {row['unlocked']:.4f} | {row['change_percent']:+.2f}% |")
    if report["exact_output_matches_vs_first_stock"] is not None:
        lines += ["", "Exact output matches vs first Stock run: " +
                  json.dumps(report["exact_output_matches_vs_first_stock"])]
    lines += ["", "## Limitations", ""] + ["- " + item for item in report["limitations"]]
    return "\n".join(lines)


def compare_precision(stock_path, unlocked_path):
    """Compare reported errors against per-run FP32 references; no GPU access."""
    from lab_autotune import validate_audit, MODEL, REVISION, RTOL, ATOL
    def digest_valid(s):
        return isinstance(s,str) and len(s)==64 and all(c in "0123456789abcdef" for c in s)
    def arm(path, mode):
        data,digest=load(path)
        if (data.get("case")!="fp32-reference-audit" or data.get("phase")!="complete"
                or data.get("status")!="PASS" or data.get("settings_applied") is not False):
            raise ValueError("Expected completed precision audit")
        protocol=data["protocol"]
        expected={"schema":1,"audit":"fp32-reference","model":MODEL,"revision":REVISION,
                  "mode":mode,"sequence":512,"total_sequences":4,"seed":20261128,
                  "vocab_size":49152,"rtol":RTOL,"atol":ATOL,"reference":"fp32-batch4","tf32":False}
        if any(protocol.get(k)!=v for k,v in expected.items()):
            raise ValueError("Unexpected precision audit protocol or mode")
        for k in ("torch","cuda","gpu"):
            if not isinstance(protocol.get(k),str) or not protocol[k]:
                raise ValueError("Missing environment metadata")
        if not all(digest_valid(v) for v in (protocol.get("input_sha256"),
                data.get("source_sha256"),data.get("candidate_sha256"))):
            raise ValueError("Missing or invalid evidence digest")
        result=data["result"]
        if (result.get("reference")!="fp32-batch4" or result.get("settings_applied") is not False
                or result.get("selection_performed") is not False or data.get("vocab_size")!=49152):
            raise ValueError("Invalid audit result metadata")
        rows=validate_audit(result["comparisons"],49152)["comparisons"]
        initial=data["initial"]
        if not 79.9<=positive(initial,"power_cap_w")<=80.1:
            raise ValueError("Unexpected power limit")
        if initial.get("pci_id","").lower()!="0x28e010de" or initial.get("compute_capability")!="8.9" or initial.get("system_model")!="Predator PHN16-72":
            raise ValueError("Unexpected reference device")
        return data,digest,rows
    stock,stock_digest,a=arm(stock_path,"stock")
    unlocked,unlocked_digest,b=arm(unlocked_path,"unlocked")
    if stock_digest==unlocked_digest:
        raise ValueError("Duplicate audit")
    if stock["source_sha256"]!=unlocked["source_sha256"]:
        raise ValueError("Audit source mismatch")
    if {k:v for k,v in stock["protocol"].items() if k!="mode"}!={k:v for k,v in unlocked["protocol"].items() if k!="mode"}:
        raise ValueError("Audit protocol mismatch")
    rows=[]
    for x,y in zip(a,b):
        p,q=x["accuracy"],y["accuracy"]
        rows.append({"precision":x["precision"],"microbatch":x["microbatch"],
                     "output_hash_equal":x["output_sha256"]==y["output_sha256"],
                     "stock_accuracy_pass":x["accuracy_pass"],
                     "unlocked_accuracy_pass":y["accuracy_pass"],
                     "stock_top1_mismatches":p["top1_mismatches"],
                     "unlocked_top1_mismatches":q["top1_mismatches"],
                     "delta_top1_mismatches":q["top1_mismatches"]-p["top1_mismatches"],
                     "stock_outside_tolerance":p["outside_tolerance_values"],
                     "unlocked_outside_tolerance":q["outside_tolerance_values"],
                     "stock_nonfinite":p["nonfinite_values"],"unlocked_nonfinite":q["nonfinite_values"],
                     "stock_max_abs_error":p["max_abs_error"],"unlocked_max_abs_error":q["max_abs_error"],
                     "stock_mean_abs_error":p["mean_abs_error"],"unlocked_mean_abs_error":q["mean_abs_error"]})
    return {"status":"PASS","kind":"precision-audit-comparison",
            "stock_summary_sha256":stock_digest,"unlocked_summary_sha256":unlocked_digest,
            "fp32_batch4_reference_hash_equal":rows[2]["output_hash_equal"],
            "comparisons":rows,"settings_applied":False,
            "notice":"Compared reported per-run metrics and output hashes only. Unequal hashes do not quantify cross-mode error; references are per-run FP32 repeats. Matching recorded metadata is not proof of identical driver, kernel, hardware state or causal attribution. No raw logits audited; no quality or speedup claim."}
