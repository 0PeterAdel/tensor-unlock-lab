"""Configuration recovery rehearsal in a newly created private temporary directory.

No caller-selected restoration target, boot writes, package operations or reboot.
"""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from lab_backup import collect, read_regular, verify_snapshot
from lab_recovery import rollback_plan
from lab_setup import CONFIGS

def load_snapshot(snapshot):
    verified=verify_snapshot(snapshot)
    raw,_=read_regular(Path(snapshot)/"manifest.json")
    if hashlib.sha256(raw).hexdigest()!=verified["manifest_sha256"]:
        raise ValueError("Snapshot changed before rehearsal")
    rows=json.loads(raw)["entries"]
    contents={}
    for index,(source,row) in enumerate(zip(CONFIGS,rows),1):
        if row["source"]!=source:
            raise ValueError("Unexpected source")
        if row["state"]=="captured":
            mode=row["source_mode"]
            if type(mode) is not int or not 0<=mode<=0o777 or not mode&0o400:
                raise ValueError("Unsupported source mode for unprivileged rehearsal")
            data,_=read_regular(Path(snapshot)/f"config-{index:02d}.bin")
            if len(data)!=row["bytes"] or hashlib.sha256(data).hexdigest()!=row["sha256"]:
                raise ValueError("Snapshot payload changed")
            contents[source]=(data,mode)
    if verify_snapshot(snapshot)["manifest_sha256"]!=verified["manifest_sha256"]:
        raise ValueError("Snapshot changed during rehearsal intake")
    return rows,contents,verified["manifest_sha256"]

def restore_fixture(root, contents):
    # Private fixture only. Never exposed as a public command with an arbitrary root.
    for source in CONFIGS:
        path=root/source.lstrip("/")
        if source not in contents:
            path.unlink(missing_ok=True)
            continue
        data,mode=contents[source]
        path.parent.mkdir(parents=True,exist_ok=True)
        fd,temp=tempfile.mkstemp(prefix=".restore-",dir=path.parent)
        try:
            with os.fdopen(fd,"wb") as f:
                f.write(data)
                f.flush()
                os.fchmod(f.fileno(),mode)
                os.fsync(f.fileno())
            os.replace(temp,path)
        finally:
            Path(temp).unlink(missing_ok=True)

def rehearse(snapshot):
    baseline,contents,digest=load_snapshot(snapshot)
    scenarios=[]
    with tempfile.TemporaryDirectory(prefix="tensorctl-rehearsal-") as directory:
        root=Path(directory)/"fixture"
        root.mkdir(mode=0o700)
        for scenario in ("changed_content","missing_files","mode_drift","new_files"):
            restore_fixture(root,contents)
            if collect(root)[0]!=baseline:
                raise ValueError("Fixture initialization differs from snapshot")
            affected=0
            for source in CONFIGS:
                path=root/source.lstrip("/")
                if scenario=="changed_content" and source in contents:
                    path.write_bytes(b"synthetic drift")
                    # Guarantee a difference even for an artificial matching fixture.
                    if contents[source][0]==b"synthetic drift":
                        path.write_bytes(b"alternate synthetic drift")
                    affected+=1
                elif scenario=="missing_files" and source in contents:
                    path.unlink()
                    affected+=1
                elif scenario=="mode_drift" and source in contents:
                    path.chmod(contents[source][1]^0o100)
                    affected+=1
                elif scenario=="new_files" and source not in contents:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(b"synthetic unexpected file")
                    affected+=1
            before=rollback_plan(snapshot,root)
            drift=sum(x["action"].startswith("REVIEW_") for x in before["changes"])
            if drift!=affected:
                raise ValueError("Fixture drift was not detected")
            restore_fixture(root,contents)
            if collect(root)[0]!=baseline:
                raise ValueError("Restoration did not match snapshot")
            restore_fixture(root,contents)
            if collect(root)[0]!=baseline:
                raise ValueError("Repeated restoration changed fixture")
            scenarios.append({"scenario":scenario,"affected":affected,
                              "status":"PASS" if affected else "NOT_APPLICABLE"})
    if verify_snapshot(snapshot)["manifest_sha256"]!=digest:
        raise ValueError("Snapshot changed during rehearsal")
    return {"status":"PASS","scope":"temporary_configuration_fixture_only",
            "manifest_sha256":digest,"scenarios":scenarios,
            "recovery_verified":False,"execution_allowed":False,
            "notice":"Rehearsal only: selected bytes and modes restored in a private temporary fixture; no boot, package, ownership or real system restoration tested."}
