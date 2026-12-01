"""Build a deterministic optional archive of the five RoboTwin benchmark bodies."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tarfile
import tempfile
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

import yaml

BODIES = ("ARX-X5", "aloha-agilex", "franka-panda", "piper", "ur5-wsg")
NOTICE = """RoboTwin benchmark embodiment assets
The five robot descriptions, geometry and related files are copied from the
source checkout's assets/embodiments directory without changes. README.md
is its original dataset card. ROBOTWIN-LICENSE.txt is the original license
from the source RoboTwin checkout. Preserve upstream notices and individual
model terms when redistributing. This extraction does not relicense meshes.
cuRobo reads per-checkout generated paths: use the supplied *_tmp.yml files
to generate the matching runtime YAMLs in your destination RoboTwin.
"""


def read_config(path):
    return yaml.safe_load(path.read_bytes())


def bounded_file(path, root):
    if path.is_symlink():
        raise ValueError(f"unexpected symbolic link: {path}")
    p = path.resolve(strict=True)
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f"invalid asset path: {path}")
    return p


def uri_resource(parent, uri, body):
    value = urlsplit(uri.strip())
    if value.scheme == "data":
        return None
    if value.scheme or value.netloc or value.query or not value.path or Path(unquote(value.path)).is_absolute():
        raise ValueError(f"unsupported external asset reference: {uri}")
    return bounded_file(parent / unquote(value.path), body)


def model_files(body):
    config = bounded_file(body / "config.yml", body)
    args = read_config(config)
    urdf = bounded_file(body / args["urdf_path"], body)
    files = {config, urdf}
    if args.get("srdf_path"):
        files.add(bounded_file(body / args["srdf_path"], body))
    elif body.name == "ARX-X5":
        # Present in the source for mplib, even though the default uses cuRobo.
        files.add(bounded_file(body / "X5A_mplib.srdf", body))

    # ALOHA uses one template per arm. Other bodies share a single planner template.
    templates = ("curobo_left_tmp.yml", "curobo_right_tmp.yml") if body.name == "aloha-agilex" else ("curobo_tmp.yml",)
    for name in templates:
        template = bounded_file(body / name, body)
        files.add(template)
        kinematics = read_config(template)["robot_cfg"]["kinematics"]
        prefix = "${ASSETS_PATH}/assets/embodiments/" + body.name + "/"
        for field in ("urdf_path", "collision_spheres"):
            value = kinematics[field]
            if not isinstance(value, str) or not value.startswith(prefix):
                raise ValueError(f"unexpected {field} in {template}: {value}")
            files.add(bounded_file(body / value[len(prefix):], body))

    for u in list(files):
        if u.suffix.lower() != ".urdf":
            continue
        tree = ET.parse(u)
        for tag in ("mesh", "texture"):
            for node in tree.iter(tag):
                if "filename" in node.attrib:
                    asset = uri_resource(u.parent, node.attrib["filename"], body)
                    if asset is not None:
                        files.add(asset)

    for mesh in list(files):
        ext = mesh.suffix.lower()
        if ext == ".dae":
            tree = ET.parse(mesh)
            uris = [el.text for el in tree.findall(".//{*}library_images/{*}image/{*}init_from") if el.text]
        elif ext == ".glb":
            with mesh.open("rb") as h:
                magic, version, length, size, kind = struct.unpack("<4sIII4s", h.read(20))
                if magic != b"glTF" or version != 2 or kind != b"JSON" or length != mesh.stat().st_size:
                    raise ValueError(f"invalid binary glTF: {mesh}")
                gltf = json.loads(h.read(size))
            uris = [o["uri"] for group in ("images", "buffers") for o in gltf.get(group, []) if o.get("uri")]
        else:
            continue
        for uri in uris:
            asset = uri_resource(mesh.parent, uri, body)
            if asset is not None:
                files.add(asset)
    return files


def pack(root, destination):
    base = (root / "assets" / "embodiments").resolve(strict=True)
    files = {"README.md": bounded_file(base / "README.md", base),
             "ROBOTWIN-LICENSE.txt": bounded_file(root / "LICENSE", root),
             "NOTICE.txt": NOTICE.encode("utf-8")}
    for name in BODIES:
        directory = base / name
        if directory.is_symlink() or directory.resolve(strict=True).parent != base:
            raise ValueError(f"unexpected body directory: {directory}")
        for path in model_files(directory):
            files[path.relative_to(base).as_posix()] = path
    # Stable name order, timestamps, owner and permissions; no producer host paths.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".pack-embodiments-", delete=False) as handle:
        staged = Path(handle.name)
    try:
        hashes = []
        with staged.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0,
                                                    compresslevel=6) as gz, tarfile.open(fileobj=gz, mode="w|") as tar:
            def add(name, data):
                member = tarfile.TarInfo("embodiments/" + name)
                member.mode = 0o644
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))

            for name, value in sorted(files.items()):
                data = value if isinstance(value, bytes) else value.read_bytes()
                if data.startswith(b"version https://git-lfs.github.com/spec/"):
                    raise ValueError(f"asset is only an LFS pointer: {name}")
                add(name, data)
                hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            add("SHA256SUMS", "".join(hashes).encode("utf-8"))
        os.link(staged, destination)  # publish only a whole archive, never replace one
    finally:
        staged.unlink(missing_ok=True)
    return len(files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robotwin-root", required=True, type=Path, help="RoboTwin checkout with all five original assets")
    p.add_argument("--output", required=True, type=Path, help="new .tar.gz path, on a hardlink-capable filesystem")
    args = p.parse_args()
    count = pack(args.robotwin_root.expanduser().resolve(strict=True), args.output.expanduser().resolve())
    print(f"Archived {count} files plus SHA256SUMS: {args.output}")


if __name__ == "__main__":
    main()
