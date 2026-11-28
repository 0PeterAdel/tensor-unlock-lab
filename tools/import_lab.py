#!/usr/bin/env python3
"""Import the exact inspected historical source archive; never execute its files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from stage_lab import SOURCE_PATHS, MAX_BYTES

ARCHIVE_SHA256 = "935eda51bc3d943f8e5c6720839d12ff42a9b800c4f14c27b3d77c7ca5aa657b"
MANIFEST_SHA256 = "de3d3afebf17fc2256e53a3562f4ded1ae40edbf6243d35b9671530c042f39cd"
MAX_ARCHIVE = 2 * 1024 * 1024

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify(archive, archive_sha=ARCHIVE_SHA256, manifest_sha=MANIFEST_SHA256):
    path = Path(archive)
    if path.stat().st_size > MAX_ARCHIVE:
        raise ValueError("Archive too large")
    with path.open("rb") as handle:
        raw = handle.read(MAX_ARCHIVE + 1)
    if len(raw) > MAX_ARCHIVE or digest(raw) != archive_sha:
        raise ValueError("Archive SHA-256 mismatch")
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = ["manifest.json"] + ["source/" + rel for rel in SOURCE_PATHS]
        if sorted(z.namelist()) != sorted(names):
            raise ValueError("Unexpected or duplicate archive entries")
        if any(i.file_size > MAX_BYTES for i in z.infolist()):
            raise ValueError("Oversized archive member")
        manifest_bytes = z.read("manifest.json")
        if digest(manifest_bytes) != manifest_sha:
            raise ValueError("Manifest SHA-256 mismatch")
        manifest = json.loads(manifest_bytes)
        if manifest.get("schema") != 1 or manifest.get("missing") != [] or manifest.get("rejected") != []:
            raise ValueError("Incomplete source manifest")
        rows = manifest["files"]
        if sorted(row["path"] for row in rows) != sorted(SOURCE_PATHS):
            raise ValueError("Manifest allowlist mismatch")
        result = {}
        for row in rows:
            rel = row["path"]
            data = z.read("source/" + rel)
            if len(data) != row["bytes"] or digest(data) != row["sha256"]:
                raise ValueError("Source integrity mismatch: " + rel)
            if b"\x00" in data:
                raise ValueError("Binary data rejected: " + rel)
            data.decode("utf-8")
            result[rel] = data
        result["manifest.json"] = manifest_bytes
    return result

def install(archive, repo, **kwargs):
    content = verify(archive, **kwargs)
    repo = Path(repo).resolve(strict=True)
    research = repo / "research"
    dest = research / "original"
    if research.is_symlink() or dest.exists() or dest.is_symlink():
        raise ValueError("Destination already exists or is a symlink")
    research.mkdir(exist_ok=True)
    if not research.is_dir():
        raise ValueError("Research path is not a directory")
    temp = Path(tempfile.mkdtemp(prefix=".original-", dir=research))
    try:
        for name, data in content.items():
            target = temp / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if dest.exists() or dest.is_symlink():
            raise ValueError("Destination appeared during import")
        temp.rename(dest)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return len(content)-1

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.verify_only:
            count = len(verify(args.archive))-1
            print(f"Verified {count} source files. No changes made.")
        else:
            count = install(args.archive, Path(__file__).resolve().parents[1])
            print(f"Imported {count} source files into research/original. Review before committing.")
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Import rejected: {exc}\n")

if __name__ == "__main__":
    main()
