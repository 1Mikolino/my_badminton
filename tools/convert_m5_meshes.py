"""Convert the seven vendor Collada meshes to MuJoCo MSH. No network at runtime."""
import argparse
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def convert(source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source / "LICENSE", dest / "LICENSE")
    shutil.copyfile(source / "mycobot_280_m5.urdf", dest / "mycobot_280_m5.urdf")
    for idx in range(1, 8):
        stem = f"joint{idx}"
        doc = ET.parse(source / f"{stem}.dae")
        # The ROS visual origins assume the raw vertex coordinates, even for Y_UP.
        xyz, _, uv = [np.fromstring(a.text, sep=" ", dtype="<f4")
                      for a in doc.findall(".//{*}float_array")]
        tri = doc.find(".//{*}triangles")
        assert [e.get("semantic") for e in tri.findall("{*}input")] == [
            "VERTEX", "NORMAL", "TEXCOORD"]
        indices = np.fromstring(tri.find("{*}p").text, sep=" ", dtype=int).reshape(-1, 3)
        # MSH has a single index for positions and UVs. Split seams only.
        vertices = np.column_stack((xyz.reshape(-1, 3)[indices[:, 0]],
                                    uv.reshape(-1, 2)[indices[:, 2]]))
        values, faces = np.unique(vertices, axis=0, return_inverse=True)
        with (dest / f"{stem}.msh").open("wb") as f:
            f.write(struct.pack("<4i", len(values), 0, len(values), len(indices) // 3))
            values[:, :3].tofile(f)
            values[:, 3:].tofile(f)
            faces.astype("<i4").tofile(f)
        shutil.copyfile(source / f"{stem}.png", dest / f"{stem}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="vendor model directory with repo LICENSE")
    convert(parser.parse_args().source, Path(__file__).resolve().parents[1] / "models/mycobot280")
