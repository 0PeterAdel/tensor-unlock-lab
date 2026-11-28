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
    raw = Path(path).read_bytes()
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
