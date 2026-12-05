"""Discover inspection cases on disk.

A *case* is one CAD viewpoint: a CAD render, a stencil mask aligned to that
render, a JSON part map (stencil value -> part name) and one or more real
photos taken from (roughly) the same viewpoint.

The assignment data does not use the names given in the brief
(<>_Real.jpeg, <>_CAD.png, ...). It ships BG_* (real photos), FG_* (CAD render),
Mask_*.bmp and a JSON whose top-level key does not always match the mask file
name. Discovery is therefore content-based, not name-based.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Case:
    id: str
    root: str
    cad: str
    mask: str
    partmap: str
    reals: list[str] = field(default_factory=list)
    golden: str | None = None          # real photo of a known-good assembly (optional)

    def to_dict(self):
        d = asdict(self)
        d["real_names"] = [Path(r).name for r in self.reals]
        d["golden_name"] = Path(self.golden).name if self.golden else None
        return d


def _classify(path: Path) -> str:
    n = path.name.lower()
    if path.suffix.lower() == ".json":
        return "partmap"
    if "mask" in n or path.suffix.lower() == ".bmp":
        return "mask"
    if re.search(r"(^|[_\-])(fg|cad|render)([_\-.]|$)", n):
        return "cad"
    if re.search(r"(^|[_\-])(bg|real|photo|img)([_\-.]|$)", n) or n.endswith((".jpeg", ".jpg")):
        return "real"
    return "unknown"


def discover(data_root: str | os.PathLike) -> list[Case]:
    data_root = Path(data_root)
    cases: list[Case] = []
    for d in sorted({p.parent for p in data_root.rglob("*.json")}):
        files = [p for p in d.iterdir() if p.is_file()]
        kinds: dict[str, list[Path]] = {}
        for p in files:
            if p.suffix.lower() not in IMG_EXT | {".json"}:
                continue
            kinds.setdefault(_classify(p), []).append(p)
        if not kinds.get("partmap") or not kinds.get("mask") or not kinds.get("cad"):
            continue
        reals = sorted(kinds.get("real", []), key=lambda p: (len(p.name), p.name))
        if not reals:
            continue
        # The un-suffixed real photo (BG_00.png) is treated as the golden sample when
        # edited variants of it exist alongside (BG_00_TestImage*.png).
        golden = None
        base = reals[0]
        if len(reals) > 1 and all(r.stem.startswith(base.stem) for r in reals[1:]):
            golden = str(base)
        cid = d.relative_to(data_root).as_posix().replace("/", "__") or d.name
        cases.append(Case(
            id=cid, root=str(d), cad=str(kinds["cad"][0]), mask=str(kinds["mask"][0]),
            partmap=str(kinds["partmap"][0]), reals=[str(r) for r in reals], golden=golden,
        ))
    return cases


def load_partmap(path: str) -> list[dict]:
    """Return [{'name', 'stencil'}] regardless of the top-level key used."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    entries = []
    if isinstance(raw, dict):
        for v in raw.values():
            if isinstance(v, list):
                entries.extend(v)
    elif isinstance(raw, list):
        entries = raw
    out = []
    for e in entries:
        name = e.get("Name") or e.get("name")
        val = e.get("StencilValue", e.get("stencil", e.get("value")))
        if name is None or val is None:
            continue
        out.append({"name": str(name), "stencil": int(val)})
    return out


def read_rgb(path: str) -> np.ndarray:
    """Read an image as 3-channel BGR uint8 (alpha dropped)."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        im = im[:, :, :3]
    return np.ascontiguousarray(im)


def read_stencil(path: str) -> np.ndarray:
    """Stencil values live in one channel; pick the one that carries them."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        return im
    chans = [im[:, :, i] for i in range(min(3, im.shape[2]))]
    return max(chans, key=lambda c: int(np.count_nonzero(c)))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
