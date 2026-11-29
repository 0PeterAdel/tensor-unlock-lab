"""Offline, read-only verification of a private uncompressed boot archive."""
import hashlib
import os
import re
import stat
import tarfile
from pathlib import Path
from lab_backup import read_regular

MAX_BYTES = 8 * 1024**3
MAX_MEMBERS = 4096
CHUNK = 1024**2
ARCHIVE = "boot-current.tar"

def safe_name(name):
    if name in (".", "./"):
        return "."
    if name.startswith("./"):
        name = name[2:]
    name = name.rstrip("/")
    if (not name or name.startswith("/") or "\\" in name or
        any(ord(c)<32 or ord(c)==127 for c in name) or
        any(p in ("", ".", "..") for p in name.split("/"))):
        raise ValueError("Unsafe archive member name")
    return name

def verify_boot_archive(directory):
    directory = Path(directory)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Boot backup must be a private user-owned directory")
    raw, mode = read_regular(directory/"SHA256SUMS", limit=4096)
    if mode & 0o077:
        raise ValueError("Checksum file must be private")
    match = re.fullmatch(rb"([0-9a-f]{64})  boot-current[.]tar\n?",raw)
    if not match:
        raise ValueError("Unexpected checksum format")
    expected=match.group(1).decode("ascii")
    fd=os.open(directory/ARCHIVE,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as stream:
        before=os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or before.st_uid!=os.getuid() or
            before.st_mode & 0o077 or not 1024<=before.st_size<=MAX_BYTES or
            before.st_size%512):
            raise ValueError("Invalid or non-private boot archive")
        digest=hashlib.sha256()
        for block in iter(lambda:stream.read(CHUNK),b""):
            digest.update(block)
        if digest.hexdigest()!=expected:
            raise ValueError("Boot archive SHA-256 mismatch")
        stream.seek(0)
        names={}
        total=0
        efi=0
        try:
            with tarfile.open(fileobj=stream,mode="r:") as archive:
                for member in archive:
                    if len(names)>=MAX_MEMBERS:
                        raise ValueError("Archive entry limit exceeded")
                    name=safe_name(member.name)
                    # VFAT paths are case insensitive.
                    key=name.casefold()
                    if key in names:
                        raise ValueError("Duplicate archive path")
                    if member.isdir():
                        if member.size!=0:
                            raise ValueError("Invalid directory entry")
                        names[key]="directory"
                    elif member.type in (tarfile.REGTYPE,tarfile.AREGTYPE) and name!="." and not member.sparse:
                        names[key]="file"
                        total+=member.size
                        if member.size<0 or total>MAX_BYTES or member.offset_data+member.size>before.st_size:
                            raise ValueError("Invalid archive payload size")
                        if key.endswith(".efi"):
                            efi+=1
                    else:
                        raise ValueError("Unsupported archive member type")
                end=archive.offset
            for name in names:
                if name==".":
                    continue
                parts=name.split("/")
                for i in range(1,len(parts)):
                    if names.get("/".join(parts[:i]))=="file":
                        raise ValueError("Archive file used as parent directory")
            # GNU tar includes at least two zero blocks at the end.
            stream.seek(end)
            tail=stream.read(1024)
            if tail!=bytes(1024):
                raise ValueError("Missing archive end marker")
            for block in iter(lambda:stream.read(CHUNK),b""):
                if any(block):
                    raise ValueError("Unexpected data after archive end")
        except tarfile.TarError as exc:
            raise ValueError("Invalid tar archive") from exc
        after=os.fstat(stream.fileno())
        if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):
            raise ValueError("Archive changed during verification")
    if not efi:
        raise ValueError("No EFI file found; manual review required")
    return {"status":"PASS","scope":"boot_file_archive_only","sha256":expected,
            "archive_bytes":before.st_size,"entries":len(names),
            "regular_files":sum(v=="file" for v in names.values()),"efi_files":efi,
            "payload_bytes":total,"recovery_verified":False,"execution_allowed":False,
            "notice":"Offline archive integrity and path checks only. No extraction, signature verification or recovery boot."}
