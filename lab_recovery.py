"""Read-only recovery inventory and configuration difference planning."""
import json
import os
import platform
import stat
import subprocess
from pathlib import Path
from lab_backup import collect, read_regular, verify_snapshot
from lab_setup import CONFIGS

BOOT_ROOTS = ("/boot", "/efi", "/boot/efi")
MAX_ENTRIES = 4096
MAX_DEPTH = 8

def mount_info(path):
    # Never expose device UUIDs, mount options or other source identifiers.
    try:
        proc = subprocess.run(["findmnt", "--json", "--target", path,
                               "--output", "TARGET,FSTYPE"], capture_output=True,
                              text=True, timeout=5, check=True)
        rows = json.loads(proc.stdout)["filesystems"]
        if len(rows) != 1:
            return None
        return {"target": rows[0]["target"], "fstype": rows[0]["fstype"]}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None

def scan_boot(root, relative):
    base = root / relative.lstrip("/")
    result = {"root":relative,"state":"absent","artifacts":[],"issues":[]}
    # exists() can suppress permission errors on newer Python versions.
    try:
        mode = base.lstat().st_mode
    except FileNotFoundError:
        return result
    except OSError as exc:
        result["state"]="review_required"
        result["issues"].append(str(exc))
        return result
    if not stat.S_ISDIR(mode):
        result["state"]="review_required"
        result["issues"].append("Boot root is not a real directory")
        return result
    result["state"]="scanned"
    pending=[(base,0)]
    visited=0
    try:
        while pending:
            directory, depth = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    visited+=1
                    if visited>MAX_ENTRIES:
                        raise ValueError("Boot inventory entry limit exceeded")
                    p=Path(entry.path)
                    rel="/"+p.relative_to(root).as_posix()
                    if entry.is_symlink():
                        result["issues"].append("Symlink requires review: "+rel)
                    elif entry.is_dir(follow_symlinks=False):
                        if depth>=MAX_DEPTH:
                            result["issues"].append("Depth limit: "+rel)
                        else:
                            pending.append((p,depth+1))
                    elif entry.is_file(follow_symlinks=False):
                        name=entry.name.lower()
                        if (name.endswith((".efi",".conf",".cfg",".img")) or
                            name.startswith(("vmlinuz","initramfs","initrd","limine"))):
                            s=entry.stat(follow_symlinks=False)
                            result["artifacts"].append({"path":rel,"bytes":s.st_size,
                                                        "mode":stat.S_IMODE(s.st_mode)})
    except (OSError, ValueError) as exc:
        result["issues"].append(str(exc))
    result["artifacts"].sort(key=lambda x:x["path"])
    if result["issues"]:
        result["state"]="review_required"
    return result

def kernel_inventory(root):
    base=root/"usr/lib/modules"
    try:
        return sorted(p.name for p in base.iterdir()
                      if not p.name.startswith(".") and p.is_dir() and not p.is_symlink())
    except OSError:
        return []

def boot_inventory(root=Path("/")):
    if platform.system()!="Linux" or os.geteuid()==0:
        raise ValueError("Run on Linux as a normal user")
    scans=[scan_boot(root,p) for p in BOOT_ROOTS]
    if root==Path("/"):
        for scan in scans:
            if scan["state"]!="absent":
                scan["mount"]=mount_info(scan["root"])
    return {"status":"INVENTORY_ONLY","running_kernel":platform.release(),
            "installed_kernel_directories":kernel_inventory(root),"boot_roots":scans,
            "recovery_verified":False,"execution_allowed":False,
            "notice":"Metadata only; paths may overlap. No boot files copied or verified. Package ownership, ESP coverage and recovery boot require independent review."}

def rollback_plan(snapshot, root=Path("/")):
    verified=verify_snapshot(snapshot)
    raw,_=read_regular(Path(snapshot)/"manifest.json")
    import hashlib
    if hashlib.sha256(raw).hexdigest()!=verified["manifest_sha256"]:
        raise ValueError("Snapshot manifest changed during planning")
    baseline=json.loads(raw)["entries"]
    live,_=collect(root)
    changes=[]
    for old,new in zip(baseline,live):
        if old["source"]!=new["source"] or old["source"] not in CONFIGS:
            raise ValueError("Unexpected configuration source")
        if old["state"]=="absent" and new["state"]=="absent":
            action="UNCHANGED_ABSENT"
        elif old["state"]=="absent":
            action="REVIEW_NEW_FILE"
        elif new["state"]=="absent":
            action="REVIEW_MISSING_FILE"
        elif old["sha256"]!=new["sha256"] or old["source_mode"]!=new["source_mode"]:
            action="REVIEW_CHANGED_FILE"
        else:
            action="UNCHANGED"
        changes.append({"path":old["source"],"action":action})
    if verify_snapshot(snapshot)["manifest_sha256"]!=verified["manifest_sha256"]:
        raise ValueError("Snapshot changed during planning")
    return {"status":"PLAN_ONLY","scope":"current_configuration_only",
            "manifest_sha256":verified["manifest_sha256"],"changes":changes,
            "recovery_verified":False,"execution_allowed":False,
            "notice":"No restore actions are executed. This is not a stock rollback or complete boot recovery."}
