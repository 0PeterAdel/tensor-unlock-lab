#!/usr/bin/env python3
"""Install/remove only the user-local Tensor Unlock Lab CLI. Never changes GPU/boot state."""
import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from lab_version import VERSION

SOURCE = Path(__file__).resolve().parent
MANIFEST_SHA = "de3d3afebf17fc2256e53a3562f4ded1ae40edbf6243d35b9671530c042f39cd"
CORE_V1 = ("tensorctl","lab_report.py","lab_benchmark.py","lab_setup.py","lab_backup.py",
        "lab_recovery.py","lab_boot_archive.py","lab_packages.py","lab_package_bundle.py",
        "lab_rehearsal.py","LICENSE","NOTICE")
CORE = CORE_V1 + ("lab_optimize.py","lab_autotune.py","lab_training_tune.py","lab_community.py","lab_hardware.py","lab_portable.py","lab_auto.py","lab_version.py")
RESEARCH = "research/original/"
MARKER = "install-manifest.json"

def digest(data):
    return hashlib.sha256(data).hexdigest()

def regular(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as f:
        info=os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size>16*1024**2:
            raise ValueError("Not a bounded regular file")
        data=f.read(16*1024**2+1)
        if len(data)!=info.st_size:
            raise ValueError("File size changed")
        return data

def payload(source, target):
    items={p:regular(source/p) for p in CORE}
    raw=regular(source/RESEARCH/"manifest.json")
    if digest(raw)!=MANIFEST_SHA:
        raise ValueError("Research manifest mismatch")
    items[RESEARCH+"manifest.json"]=raw
    for row in json.loads(raw)["files"]:
        name=row["path"]
        p=Path(name)
        if p.is_absolute() or ".." in p.parts or not name.startswith("benchmarks/") or RESEARCH+name in items:
            raise ValueError("Unexpected research path")
        data=regular(source/RESEARCH/p)
        if digest(data)!=row["sha256"] or len(data)!=row["bytes"]:
            raise ValueError("Historical source mismatch")
        items[RESEARCH+name]=data
    items["launch"]=("#!/bin/sh\nexec python3 -B "+shlex.quote(str(target/"tensorctl"))+' "$@"\n').encode()
    return items

def real_dir(path):
    if path.is_symlink() or not path.is_dir() or path.stat().st_uid!=os.getuid() or path.stat().st_mode&0o022:
        raise ValueError("Unsafe installation directory: "+str(path))

def locations(home):
    home=Path(home).resolve()
    real_dir(home)
    local=home/".local"
    share=local/"share"
    bin_dir=local/"bin"
    for path in (local,share,bin_dir):
        path.mkdir(mode=0o755,exist_ok=True)
        real_dir(path)
    return share/"tensor-unlock-lab",bin_dir/"tensorctl"

def absent(path):
    return not os.path.lexists(path)

def stage_payload(source,target):
    items=payload(source,target)
    manifest={name:digest(data) for name,data in sorted(items.items())}
    stage=Path(tempfile.mkdtemp(prefix=".tensorctl-",dir=target.parent))
    try:
        for name,data in items.items():
            path=stage/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o700 if name=="launch" else 0o600)
        (stage/MARKER).write_text(json.dumps({"schema":1,"files":manifest},indent=2)+"\n")
        (stage/MARKER).chmod(0o600)
        subprocess.run([sys.executable,"-B",str(stage/"tensorctl"),"--help"],
                       check=True,capture_output=True,text=True,timeout=20)
        verify_install(stage)
        return stage,len(items)
    except BaseException:
        shutil.rmtree(stage)
        raise

def install(source,home):
    target,link=locations(home)
    if not absent(target) or not absent(link):
        raise ValueError("Install destination already exists; no overwrite")
    stage,count=stage_payload(source,target)
    try:
        if not absent(target) or not absent(link):
            raise ValueError("Install destination changed")
        stage.rename(target)
        try:
            link.symlink_to(target/"launch")
        except OSError:
            # Leave the complete, verified tree for explicit inspection/removal.
            raise ValueError("Launcher creation failed; installed directory retained")
        return {"status":"INSTALLED","launcher":str(link),"files":count,
                "gpu_unlock_changed":False}
    finally:
        if stage.exists():
            shutil.rmtree(stage)

def verify_install(target):
    real_dir(target)
    doc=json.loads(regular(target/MARKER))
    if doc.get("schema")!=1 or not isinstance(doc.get("files"),dict):
        raise ValueError("Unrecognized installation")
    files=doc["files"]
    if not set(CORE_V1).union({"launch",RESEARCH+"manifest.json"}).issubset(files):
        raise ValueError("Incomplete installation manifest")
    actual=set()
    for path in target.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected symlink in installation")
        if path.is_file():
            actual.add(path.relative_to(target).as_posix())
        elif not path.is_dir():
            raise ValueError("Unexpected installation entry")
    if actual!=set(files)|{MARKER}:
        raise ValueError("Unexpected or missing installation files")
    for name,expected in files.items():
        p=Path(name)
        if p.is_absolute() or ".." in p.parts or digest(regular(target/p))!=expected:
            raise ValueError("Installation changed; manual review required")
    return files

def upgrade(source,home):
    target,link=locations(home)
    old=verify_install(target)
    if not link.is_symlink() or os.readlink(link)!=str(target/"launch"):
        raise ValueError("Launcher is not owned by this installation")
    stage,count=stage_payload(source,target)
    # Keep the previous tree in a private directory, including on interruption.
    recovery=Path(tempfile.mkdtemp(prefix=".tensorctl-previous-",dir=target.parent))
    previous=recovery/"installation"
    try:
        if verify_install(target)!=old or not link.is_symlink() or os.readlink(link)!=str(target/"launch"):
            raise ValueError("Installation changed during upgrade")
        target.rename(previous)
        try:
            stage.rename(target)
            verify_install(target)
            subprocess.run([sys.executable,"-B",str(target/"tensorctl"),"--help"],
                           check=True,capture_output=True,text=True,timeout=20)
        except BaseException:
            if not absent(target):
                target.rename(recovery/"failed-installation")
            previous.rename(target)
            raise
        return {"status":"UPGRADED","launcher":str(link),"files":count,
                "previous_installation":str(previous),"gpu_unlock_changed":False}
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if not any(recovery.iterdir()):
            recovery.rmdir()

def uninstall(home):
    target,link=locations(home)
    verify_install(target)
    if not absent(link):
        if not link.is_symlink() or os.readlink(link)!=str(target/"launch"):
            raise ValueError("Launcher is not owned by this installation")
        link.unlink()
    shutil.rmtree(target)
    return {"status":"REMOVED","gpu_unlock_changed":False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("install","upgrade","uninstall"),nargs="?",default="install")
    parser.add_argument("--no-discovery",action="store_true",help="skip read-only hardware routing after install/upgrade")
    parser.add_argument("--version",action="version",version=VERSION)
    args=parser.parse_args()
    if platform.system()!="Linux" or os.geteuid()==0 or sys.version_info<(3,11):
        parser.exit(1,"Linux, Python 3.11+ and a normal user required. Do not use sudo.\n")
    try:
        if args.command=="install":
            result=install(SOURCE,Path.home())
        elif args.command=="upgrade":
            result=upgrade(SOURCE,Path.home())
        else:
            result=uninstall(Path.home())
        if args.command!="uninstall" and not args.no_discovery:
            # Discovery is best effort and cannot invalidate a completed CLI install.
            try:
                target,_=locations(Path.home())
                probe=subprocess.run([sys.executable,"-B",str(target/"lab_hardware.py")],
                                     check=True,capture_output=True,text=True,timeout=20)
                result["hardware_plan"]=json.loads(probe.stdout)
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                result["hardware_plan"]={"status":"UNAVAILABLE","recommended_route":"offline-only",
                                         "execution_allowed":False,"reason":type(exc).__name__}
        result["version"]=VERSION
        print(json.dumps(result,indent=2))
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        parser.exit(1,f"CLI setup stopped: {exc}\n")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
