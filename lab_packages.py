"""Read-only Arch package and DKMS recovery inventory. No package operations."""
import os
import platform
import re
import subprocess
from pathlib import Path

PREFIXES = ("linux", "nvidia", "gpu-unlock", "limine", "mkinitcpio", "dkms")
PKG = re.compile(r"[a-zA-Z0-9@._+:-]+")
VERSION = re.compile(r"[a-zA-Z0-9@._+~:-]+")
DKMS_ROW = re.compile(r"([^/ ,]+)/([^, :]+), ([^, ]+), ([^: ]+): (.+)")
FORMATS = ("zst", "xz", "gz", "bz2", "lrz", "lzo", "Z")

def parse_packages(output):
    result = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) != 2 or not PKG.fullmatch(parts[0]) or not VERSION.fullmatch(parts[1]):
            raise ValueError("Malformed package inventory")
        name, version = parts
        if name.startswith(PREFIXES):
            if name in result:
                raise ValueError("Duplicate package")
            result[name] = version
    if not result:
        raise ValueError("No relevant installed packages found")
    return result

def cache_candidates(name, version, cache, arch):
    if not PKG.fullmatch(name) or not VERSION.fullmatch(version) or arch not in ("x86_64", "aarch64"):
        raise ValueError("Unsupported package identifier or architecture")
    # Epoch is part of pacman's installed version, not the package filename.
    filename_version = version.split(":", 1)[-1]
    rows = []
    for a in (arch, "any"):
        for ext in FORMATS:
            p = cache / f"{name}-{filename_version}-{a}.pkg.tar.{ext}"
            if p.is_symlink() or not p.is_file():
                continue
            sig = p.with_name(p.name + ".sig")
            rows.append({"filename":p.name,"bytes":p.stat().st_size,
                         "signature_file_present":not sig.is_symlink() and sig.is_file()})
    return rows

def parse_dkms(output, kernels):
    rows = []
    for line in output.splitlines():
        if not line.strip():
            continue
        m = DKMS_ROW.fullmatch(line.strip())
        if m:
            module, version, kernel, arch, status = m.groups()
            rows.append({"module":module,"version":version,"kernel":kernel,
                         "arch":arch,"status":status,"current_kernel_directory":kernel in kernels,
                         "clean_installed":status=="installed"})
        else:
            rows.append({"unparsed_or_non_kernel_status":line.strip()[:512],
                         "clean_installed":False})
    return rows

def inventory(package_text, dkms_text, kernels, cache, arch, running_kernel):
    packages = parse_packages(package_text)
    rows = []
    for name, version in sorted(packages.items()):
        candidates = cache_candidates(name,version,cache,arch)
        rows.append({"name":name,"version":version,"cache_candidates":candidates,
                     "state":"CACHE_CANDIDATE" if candidates else "NOT_FOUND_IN_DEFAULT_CACHE"})
    dkms = parse_dkms(dkms_text,kernels)
    matrix = []
    for kernel in sorted(kernels):
        matrix.append({"kernel":kernel,**{
            mod: ("CLEAN_INSTALLED" if any(r.get("module")==mod and r.get("kernel")==kernel
                   and r.get("arch")==arch and r["clean_installed"] for r in dkms)
                   else "REVIEW_REQUIRED") for mod in ("gpu-unlock","nvidia")}})
    return {"status":"INVENTORY_ONLY","running_kernel":running_kernel,
            "packages":rows,"packages_with_cache_candidates":sum(bool(r["cache_candidates"]) for r in rows),
            "packages_without_cache_candidates":sum(not r["cache_candidates"] for r in rows),
            "dkms":dkms,"kernel_module_matrix":matrix,
            "recovery_verified":False,"execution_allowed":False,
            "notice":"Default cache filename candidates only; package contents, signatures, dependencies and stock recovery are not verified. No changes performed."}

def package_inventory():
    if platform.system()!="Linux" or os.geteuid()==0:
        raise ValueError("Run on Linux as a normal user")
    from lab_recovery import kernel_inventory
    def query(cmd):
        return subprocess.run(cmd, check=True, capture_output=True,text=True,timeout=15).stdout
    return inventory(query(["pacman","-Q"]),query(["dkms","status"]),
                     kernel_inventory(Path("/")),Path("/var/cache/pacman/pkg"),
                     platform.machine(),platform.release())
