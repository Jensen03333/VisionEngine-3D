"""Verify and install the official Open3D 0.19.0 Windows release SDK into the project cache."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

NAME = "open3d-devel-windows-amd64-0.19.0"
DIGEST = "a39a205e4d9db029e2a98313acae20d8cc8e3f60f89437ee4f3f00cdc231dc87"
URL = f"https://github.com/isl-org/Open3D/releases/download/v0.19.0/{NAME}.zip"


def install(root):
    root.mkdir(exist_ok=True, parents=True)
    archive = root/"sdk.zip"
    if not archive.is_file() or sha256(archive.read_bytes()).hexdigest() != DIGEST:
        with NamedTemporaryFile(dir=root, delete=False) as temp:
            name = Path(temp.name)
        try:
            with urlopen(Request(URL, headers={"User-Agent": "VisionEngine-3D"}), timeout=120) as source, name.open("wb") as out:
                shutil.copyfileobj(source, out)
            if sha256(name.read_bytes()).hexdigest() != DIGEST:
                raise ValueError("Open3D release SHA-256 mismatch")
            name.replace(archive)
        finally:
            name.unlink(missing_ok=True)
    with ZipFile(archive) as z:
        # Size and CRC of each cached member protect against partial extraction on a previous run.
        import zlib
        for member in z.infolist():
            if member.is_dir():
                continue
            dest = root / member.filename
            if dest.is_file() and dest.stat().st_size == member.file_size:
                with dest.open("rb") as f:
                    crc=0
                    for block in iter(lambda:f.read(1024*1024),b""):
                        crc=zlib.crc32(block,crc)
                if crc==member.CRC:
                    continue
            z.extract(member, root)
    print(f"Open3D 0.19.0 {DIGEST} {root/NAME/'CMake'}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk",type=Path,default=Path(".cache/phase8-open3d"))
    install(p.parse_args().sdk.resolve())
