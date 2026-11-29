"""Private selected-package bundle, never an installation or signature trust decision."""
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
from pathlib import Path
from lab_backup import private_write, read_regular
from lab_packages import cache_candidates, parse_packages, PKG, VERSION

SCHEMA = "tensorctl-package-bundle-v1"
MAX_FILE = 4 * 1024**3
MAX_TOTAL = 12 * 1024**3
MAX_PACKAGES = 256
CHUNK = 1024**2

def query(args):
    return subprocess.run(args, check=True, capture_output=True, text=True,
                          timeout=60, env={**os.environ, "LC_ALL":"C"}).stdout.strip()

def identity(path):
    result = query(["pacman", "-Qp", "--", str(path.resolve())]).split()
    if len(result)!=2:
        raise ValueError("Unexpected package metadata")
    return tuple(result)

def stream_file(source, target=None):
    fd=os.open(source,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as src:
        before=os.fstat(src.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0<before.st_size<=MAX_FILE:
            raise ValueError("Invalid package file")
        h=hashlib.sha256()
        n=0
        def transfer(out):
            nonlocal n
            while True:
                block=src.read(CHUNK)
                if not block:
                    break
                n+=len(block)
                if n>before.st_size:
                    raise ValueError("Package grew during read")
                h.update(block)
                if out is not None:
                    out.write(block)
        if target is None:
            transfer(None)
        else:
            dst=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(dst,"wb") as out:
                transfer(out)
                out.flush()
                os.fsync(out.fileno())
        after=os.fstat(src.fileno())
        if n!=before.st_size or (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):
            raise ValueError("Package changed during read")
        return {"bytes":n,"sha256":h.hexdigest()}

def validate_private(path, directory=False):
    s=path.lstat()
    kind=stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode & 0o077:
        raise ValueError("Bundle must contain only private user-owned files/directories")

def name_valid(name):
    return isinstance(name,str) and Path(name).name==name and name not in (".","..") and name.endswith((".pkg.tar.zst",".pkg.tar.xz",".pkg.tar.gz",".pkg.tar.bz2",".pkg.tar.lrz",".pkg.tar.lzo",".pkg.tar.Z"))

def verify_bundle(directory):
    directory=Path(directory)
    validate_private(directory,True)
    validate_private(directory/"manifest.json")
    raw,_=read_regular(directory/"manifest.json")
    doc=json.loads(raw)
    if doc.get("schema")!=SCHEMA or doc.get("scope")!="selected_packages_only":
        raise ValueError("Invalid package bundle schema")
    rows=doc["packages"]
    if not isinstance(rows,list) or not 0<len(rows)<=MAX_PACKAGES:
        raise ValueError("Invalid package inventory")
    seen=set()
    expected={"manifest.json"}
    copied=0
    total=0
    for row in rows:
        name,version=row["name"],row["version"]
        if not PKG.fullmatch(name) or not VERSION.fullmatch(version) or name in seen:
            raise ValueError("Invalid or duplicate package identifier")
        seen.add(name)
        if row["state"]=="MISSING":
            if set(row)!={"name","version","state"}:
                raise ValueError("Invalid missing package row")
            continue
        filename=row["filename"]
        if row["state"]!="COPIED" or not name_valid(filename) or filename in expected:
            raise ValueError("Invalid package filename or state")
        path=directory/filename
        validate_private(path)
        if stream_file(path)!=row["integrity"] or identity(path)!=(name,version):
            raise ValueError("Package identity or integrity mismatch")
        total+=row["integrity"]["bytes"]
        expected.add(filename)
        if row["signature"] is not None:
            sig=directory/(filename+".sig")
            validate_private(sig)
            if stream_file(sig)!=row["signature"]:
                raise ValueError("Signature file integrity mismatch")
            total+=row["signature"]["bytes"]
            expected.add(sig.name)
        copied+=1
    if total>MAX_TOTAL or set(p.name for p in directory.iterdir())!=expected:
        raise ValueError("Unexpected bundle files or size")
    return {"status":"PASS" if copied==len(rows) else "PARTIAL",
            "scope":"selected_packages_only","copied":copied,"missing":len(rows)-copied,
            "missing_packages":[r["name"] for r in rows if r["state"]=="MISSING"],
            "bytes":total,"manifest_sha256":hashlib.sha256(raw).hexdigest(),
            "signature_trust_verified":False,"dependency_closure_verified":False,
            "recovery_verified":False,"execution_allowed":False,
            "notice":"Integrity and package name/version checks only; no package install or recovery authorization."}

def create_bundle(destination, packages, directories, arch):
    if not 0<len(packages)<=MAX_PACKAGES:
        raise ValueError("Invalid package count")
    destination=Path(destination)
    sources=[]
    rows=[]
    total=0
    for name,version in sorted(packages.items()):
        found=None
        for directory in directories:
            candidates=cache_candidates(name,version,directory,arch)
            for candidate in candidates:
                p=directory/candidate["filename"]
                if identity(p)==(name,version):
                    found=p
                    break
            if found is not None:
                break
        if found is None:
            rows.append({"name":name,"version":version,"state":"MISSING"})
            continue
        sig=found.with_name(found.name+".sig")
        sig=sig if sig.is_file() and not sig.is_symlink() else None
        for p in (found,sig):
            if p is not None:
                size=p.stat().st_size
                if not 0<size<=MAX_FILE:
                    raise ValueError("Package or signature size outside bounds")
                total+=size
        sources.append((name,version,found,sig))
    if total>MAX_TOTAL or shutil.disk_usage(destination.parent).free<total+64*1024**2:
        raise ValueError("Insufficient storage or bundle exceeds size bound")
    destination.mkdir(mode=0o700,exist_ok=False)
    for name,version,p,sig in sources:
        target=destination/p.name
        integrity=stream_file(p,target)
        if identity(target)!=(name,version):
            raise ValueError("Copied package metadata differs")
        signature=stream_file(sig,destination/(p.name+".sig")) if sig is not None else None
        rows.append({"name":name,"version":version,"state":"COPIED","filename":p.name,
                     "integrity":integrity,"signature":signature})
    doc={"schema":SCHEMA,"scope":"selected_packages_only",
         "packages":sorted(rows,key=lambda r:r["name"])}
    private_write(destination/"manifest.json",(json.dumps(doc,indent=2)+"\n").encode())
    return verify_bundle(destination)

def bundle_current(destination, additional_dirs=()):
    if platform.system()!="Linux" or os.geteuid()==0:
        raise ValueError("Run on Linux as a normal user")
    packages=parse_packages(query(["pacman","-Q"]))
    dirs=[Path("/var/cache/pacman/pkg"),*map(Path,additional_dirs)]
    if any(not d.is_dir() or d.is_symlink() for d in dirs):
        raise ValueError("Package source directories must be real directories")
    return create_bundle(destination,packages,dirs,platform.machine())
