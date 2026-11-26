"""Read the engine's binary little-endian xyz, normal and RGB PLY contract."""
from pathlib import Path

import numpy as np


VERTEX = np.dtype([("xyz", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)])
PROPERTIES = [f"property float {key}" for key in ("x", "y", "z", "nx", "ny", "nz")]
PROPERTIES += [f"property uchar {key}" for key in ("red", "green", "blue")]


def read_cloud(path: Path):
    with path.open("rb") as file:
        header = []
        while len(header) < 64:
            line = file.readline(1024).decode("ascii").strip()
            if line == "end_header":
                break
            if not line:
                raise ValueError(f"Truncated PLY header in {path}")
            header.append(line)
        else:
            raise ValueError(f"Missing end_header in {path}")
        if header[:2] != ["ply", "format binary_little_endian 1.0"]:
            raise ValueError(f"Unexpected PLY encoding in {path}")
        if [line for line in header if line.startswith("property ")] != PROPERTIES:
            raise ValueError(f"Unexpected PLY vertex fields in {path}")
        count, = [int(line.split()[-1]) for line in header if line.startswith("element vertex ")]
        data = np.frombuffer(file.read(), dtype=VERTEX)
        if len(data) != count:
            raise ValueError(f"PLY payload length disagrees with {count} in {path}")
        return data
