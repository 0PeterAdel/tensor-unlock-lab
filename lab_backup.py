"""Private, bounded configuration snapshots. No restoration or system writes."""
import hashlib
import json
import os
import stat
from pathlib import Path
from lab_setup import CONFIGS

LIMIT = 1024 * 1024
SCHEMA = "tensorctl-config-snapshot-v1"

def read_regular(path, limit=LIMIT):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError(f"Not a bounded regular file: {path.name}")
        data = f.read(limit + 1)
        after = os.fstat(f.fileno())
        if (len(data) > limit or len(data) != before.st_size or
            (before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
            (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError(f"File changed or exceeded limit: {path.name}")
        return data, stat.S_IMODE(before.st_mode)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def private_write(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

def collect(root):
    rows, contents = [], {}
    for i, source in enumerate(CONFIGS, 1):
        path = root / source.lstrip("/")
        if path.is_symlink():
            raise ValueError(f"Symlink requires manual review: {source}")
        try:
            data, mode = read_regular(path)
        except FileNotFoundError:
            rows.append({"source":source, "state":"absent"})
            continue
        name = f"config-{i:02d}.bin"
        rows.append({"source":source,"state":"captured","file":name,
                     "bytes":len(data),"sha256":digest(data),"source_mode":mode})
        contents[name] = data
    return rows, contents

def create_snapshot(destination, root=Path("/")):
    rows, contents = collect(root)
    if not contents:
        raise ValueError("No configuration files available")
    destination = Path(destination)
    destination.mkdir(mode=0o700, exist_ok=False)
    for name, data in contents.items():
        private_write(destination / name, data)
    # Detect changes before publishing the manifest. Not an atomic system snapshot.
    if collect(root)[0] != rows:
        raise ValueError("Configuration changed during snapshot; incomplete output retained")
    manifest = {"schema":SCHEMA,"scope":"current_configuration_only",
                "recovery_verified":False,"entries":rows}
    private_write(destination/"manifest.json",
                  (json.dumps(manifest,indent=2)+"\n").encode())
    return verify_snapshot(destination)

def verify_snapshot(destination):
    destination = Path(destination)
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError("Snapshot must be a real directory")
    if destination.stat().st_mode & 0o077:
        raise ValueError("Snapshot directory is not private")
    raw, mode = read_regular(destination/"manifest.json")
    if mode & 0o077:
        raise ValueError("Manifest is not private")
    manifest = json.loads(raw)
    if (manifest.get("schema") != SCHEMA or
        manifest.get("scope") != "current_configuration_only" or
        manifest.get("recovery_verified") is not False):
        raise ValueError("Invalid snapshot scope")
    rows = manifest["entries"]
    if not isinstance(rows,list) or len(rows)!=len(CONFIGS):
        raise ValueError("Incomplete snapshot inventory")
    expected = {"manifest.json"}
    captured = 0
    for i,(source,row) in enumerate(zip(CONFIGS,rows),1):
        if row["source"] != source:
            raise ValueError("Unexpected snapshot source")
        if row["state"] == "absent":
            if set(row) != {"source","state"}:
                raise ValueError("Invalid absent entry")
            continue
        name = f"config-{i:02d}.bin"
        if row["state"] != "captured" or row["file"] != name:
            raise ValueError("Unexpected snapshot entry")
        data, mode = read_regular(destination/name)
        if mode & 0o077 or len(data)!=row["bytes"] or digest(data)!=row["sha256"]:
            raise ValueError(f"Snapshot integrity failed: {name}")
        expected.add(name)
        captured += 1
    if not captured or set(p.name for p in destination.iterdir()) != expected:
        raise ValueError("Snapshot files missing or unexpected")
    return {"status":"PASS","scope":"current_configuration_only",
            "captured":captured,"absent":len(CONFIGS)-captured,
            "manifest_sha256":digest(raw),"recovery_verified":False,
            "execution_allowed":False,
            "notice":"Integrity against local manifest only; not a stock backup or verified recovery image."}
