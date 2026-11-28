#!/usr/bin/env python3
"""Stage selected original lab sources for manual review; never upload or execute them."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

SOURCE_PATHS = (
    "benchmarks/gpu_benchmark.py",
    "benchmarks/extended_precision_v2.py",
    "benchmarks/memory_bandwidth.py",
    "benchmarks/sparsity_2to4.py",
    "benchmarks/ollama_inference.py",
    "benchmarks/real_ai_training.py",
    "benchmarks/run_ai_monitored.py",
    "benchmarks/real_ai_batch4.py",
    "benchmarks/run_ai_batch4_monitored.py",
    "benchmarks/real_ai_b4s512.py",
    "benchmarks/run_ai_b4s512_monitored.py",
    "benchmarks/analyze_native_telemetry.py",
    "benchmarks/run_fp8_sparse.sh",
    "benchmarks/run_tf32_sparse.sh",
    "benchmarks/run_int_sparse_matched.sh",
    "benchmarks/native/tensor_probe.cu",
    "benchmarks/native/tensor_throughput.cu",
    "benchmarks/native/int_sparse.cu",
    "benchmarks/native/sparse_accuracy.cu",
    "benchmarks/native/fp8_sparse.cu",
    "benchmarks/native/fp8_sparse_promoted.cu",
    "benchmarks/native/fp8_accuracy.cu",
    "benchmarks/native/fp8_accuracy_promoted.cu",
    "benchmarks/native/tf32_sparse.cu",
)
MAX_BYTES = 2 * 1024 * 1024

def collect(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Lab root is not a directory")
    staged, missing, rejected = {}, [], []
    for rel in SOURCE_PATHS:
        path = root / rel
        if any(p.is_symlink() for p in (path, *path.parents) if p != root and root in p.parents):
            rejected.append({"path": rel, "reason": "symlink"})
            continue
        if not path.exists():
            missing.append(rel)
            continue
        if not path.is_file() or path.stat().st_size > MAX_BYTES:
            rejected.append({"path": rel, "reason": "not a regular file or exceeds size limit"})
            continue
        with path.open("rb") as handle:
            data = handle.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES or b"\x00" in data:
            rejected.append({"path": rel, "reason": "oversize or binary content"})
            continue
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            rejected.append({"path": rel, "reason": "not UTF-8"})
            continue
        staged[rel] = data
    if not staged:
        raise ValueError("No allowlisted lab sources found")
    return staged, missing, rejected

def stage(root, out):
    staged, missing, rejected = collect(root)
    manifest = {
        "schema": 1,
        "status": "UNREVIEWED_LOCAL_SOURCE",
        "files": [{"path": p, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                  for p, data in sorted(staged.items())],
        "missing": missing,
        "rejected": rejected,
        "notice": "Hashes identify staged bytes, not license, correctness or safety. Review all content before sharing."
    }
    out = Path(out)
    # Exclusive create: never overwrite an existing file.
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel, data in sorted(staged.items()):
            archive.writestr("source/" + rel, data)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = stage(args.source, args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Staging failed: {exc}\n")
    print(json.dumps(manifest, indent=2))
    print("Archive created locally. Review before sharing:", args.out)

if __name__ == "__main__":
    main()
