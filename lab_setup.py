"""Read-only setup planning; never installs, downloads or changes boot state."""
import hashlib
import os
import platform
import re
import shutil
from pathlib import Path

UPSTREAM_REVISION = "7eb51bccae0a0b7e599e084d971170e9a1e82d0c"
PCI = re.compile(r"^(?:[0-9a-fA-F]{4}|[0-9a-fA-F]{8}):[0-9a-fA-F]{2}:[01][0-9a-fA-F][.][0-7]$")
CONFIGS = ("/etc/default/limine", "/etc/mkinitcpio.conf",
           "/etc/mkinitcpio.conf.d/zz-gpu-unlock.conf", "/etc/kernel/cmdline")

def read_text(root, path):
    try:
        return (root / path.lstrip("/")).read_text().strip()
    except OSError:
        return None

def normalize_pci(value):
    if not isinstance(value, str) or not PCI.fullmatch(value):
        raise ValueError("Invalid PCI bus address")
    domain, rest = value.split(":", 1)
    if int(domain, 16) > 65535:
        raise ValueError("PCI domain out of range")
    return f"{int(domain,16):04x}:{rest.lower()}"

def parse_targets(cmdline):
    if cmdline is None:
        return {"state": "unknown", "targets": []}
    values = [x.split("=",1)[1] for x in cmdline.split()
              if x.startswith("gpu_unlock.targets=")]
    if not values:
        return {"state": "absent", "targets": []}
    if len(values) != 1 or not values[0]:
        return {"state": "ambiguous", "targets": []}
    if values[0] == "all":
        return {"state": "all", "targets": []}
    try:
        targets = [normalize_pci(x) for x in values[0].split(",")]
    except ValueError:
        return {"state": "invalid", "targets": []}
    if len(set(targets)) != len(targets):
        return {"state": "ambiguous", "targets": []}
    return {"state": "explicit", "targets": targets}

def fingerprint(root, path):
    p = root / path.lstrip("/")
    if p.is_symlink():
        return {"path":path, "state":"symlink_review_required"}
    try:
        with p.open("rb") as f:
            data = f.read(1024*1024+1)
    except FileNotFoundError:
        return {"path":path, "state":"absent"}
    except OSError:
        return {"path":path, "state":"unreadable"}
    if len(data) > 1024*1024:
        return {"path":path, "state":"oversize"}
    return {"path":path, "state":"readable", "bytes":len(data),
            "sha256":hashlib.sha256(data).hexdigest()}

def secure_boot(root):
    if not (root/"sys/firmware/efi").is_dir():
        return "not_detected"
    paths = list((root/"sys/firmware/efi/efivars").glob(
        "SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c"))
    if len(paths) != 1:
        return "unknown"
    try:
        data = paths[0].read_bytes()
    except OSError:
        return "unknown"
    return {0:"disabled",1:"enabled"}.get(data[4],"unknown") if len(data)==5 else "unknown"

def plan(inventory, root=Path("/")):
    if platform.system() != "Linux" or os.geteuid() == 0:
        raise ValueError("Run planning on Linux as a normal user")
    gpus = inventory.get("gpus", [])
    gpu = gpus[0] if len(gpus)==1 else {}
    try:
        address = normalize_pci(gpu.get("pci.bus_id"))
    except ValueError:
        address = None
    model = read_text(root,"/sys/class/dmi/id/product_name")
    module_target = read_text(root,"/sys/module/gpu_unlock/parameters/targets")
    module_loaded = (root/"sys/module/gpu_unlock").is_dir()
    boot = parse_targets(read_text(root,"/proc/cmdline"))
    sb = secure_boot(root)
    configs = [fingerprint(root,p) for p in CONFIGS]
    tools = {name:bool(shutil.which(name)) for name in
             ("git","make","dkms","mkinitcpio","limine-mkinitcpio","pacman")}
    blockers = ["Installation and recovery have not been validated; execution is disabled."]
    reference = (len(gpus)==1 and address is not None and
                 gpu.get("pci.device_id","").lower()=="0x28e010de" and
                 model is not None and "PHN16-72" in model)
    if not reference:
        blockers.append("Outside single-unit reference profile.")
    if sb != "disabled":
        blockers.append("Secure Boot/EFI state requires review; do not disable security.")
    if boot["state"] not in ("absent","explicit"):
        blockers.append("Boot target configuration requires manual review.")
    if boot["state"]=="explicit" and boot["targets"] != [address]:
        blockers.append("Boot targets do not match sole GPU.")
    if any(c["state"] not in ("readable","absent") for c in configs):
        blockers.append("Configuration fingerprint incomplete.")
    try:
        normalized_module_target = normalize_pci(module_target)
    except ValueError:
        normalized_module_target = None
    matching_target = address is not None and normalized_module_target == address
    if module_loaded and matching_target and boot["targets"] == [address]:
        state = "TARGET_CONFIGURED"
    elif not module_loaded and boot["state"] == "absent":
        state = "NO_TARGET_DETECTED"
    else:
        state = "REVIEW_REQUIRED"
    return {"status":"PLAN_ONLY","execution_allowed":False,
            "reference_profile_match":reference,"system_model":model,
            "kernel":inventory.get("kernel"),"gpu_pci_address":address,
            "upstream":{"repository":"https://github.com/Zagitta/gpu-unlock",
                        "revision":UPSTREAM_REVISION},
            "boot_target":boot,"module_loaded":module_loaded,
            "module_target_matches_gpu":matching_target,
            "configuration_state":state,"secure_boot":sb,
            "tools_present":tools,"configuration_fingerprints":configs,
            "blockers":blockers,
            "required_before_apply":["Review boot layout, all kernels and installed package versions",
                 "Create and verify private backup of configuration and boot artifacts",
                 "Verify independent recovery boot and rollback path",
                 "Review pinned upstream licensing and package installation side effects",
                 "Explicit operator approval and reference-device validation"],
            "notice":"Target configuration is not proof of effective unlock. No system files written."}
