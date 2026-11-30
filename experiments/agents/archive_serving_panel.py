"""Archive a replay manifest and its hash-verified graph or serving fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def archive(panel,dest):
    data=json.loads(panel.read_text())
    entries=[(panel.name,panel)]
    records=data["graphs"] if "graphs" in data else data["records"]
    for rec in records:
        if "path" not in rec:
            continue
        p=panel.parent/rec["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=rec["sha256"]:
            raise ValueError("unexpected trace fingerprint")
        entries.append((rec["path"],p))
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in entries:
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,path.read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    archive(a.panel,a.dest)
