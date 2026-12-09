"""Save and load a simulation (X, parts, ground truth, config) as .npz (numpy) or .mat (MATLAB/Octave)."""
import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO

import numpy as np
from scipy.io import loadmat, savemat

from .config import Config, Gps, Jammer
from .provenance import stamp

FORMATS = ("npz", "mat")
ARRAYS = ("X", "S", "XJ", "XG", "XW")
INDEXING = "X[m*L + l, k] = S[m, k + L - 1 - l], 0-based; l = 0 newest tap (MATLAB: add 1 to every index)"


def _fmt(target: str | Path | BinaryIO, fmt: str | None) -> str:
    """File format from the explicit fmt or the file suffix."""
    fmt = fmt or (Path(target).suffix.lstrip(".").lower() if isinstance(target, (str, Path)) else None)
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}: use a .npz or .mat file, or pass fmt='npz' / 'mat'")
    return fmt


def _is_zip(source: str | Path | BinaryIO) -> bool:
    """True if source is a zip archive (what .npz is); file objects are rewound."""
    if isinstance(source, (str, Path)):
        return zipfile.is_zipfile(source)
    pos = source.tell()
    ok = zipfile.is_zipfile(source)
    source.seek(pos)
    return ok


def config_to_json(cfg: Config) -> str:
    """Config -> JSON string."""
    return json.dumps(asdict(cfg))


def config_from_json(text: str) -> Config:
    """JSON string -> Config."""
    d = json.loads(text)
    return Config(**{**d, "jammers": [Jammer(**j) for j in d["jammers"]], "gps": [Gps(**g) for g in d["gps"]]})


def save_sim(target: str | Path | BinaryIO, out: dict, fmt: str | None = None) -> None:
    """Write a simulate() output (or any dict with "X") to .npz or .mat with a provenance stamp; None is skipped."""
    fmt = _fmt(target, fmt)
    meta = out.get("meta") or {}
    data = {k: out[k] for k in ARRAYS if out.get(k) is not None}
    if "X" not in data:
        raise ValueError("nothing to save: out has no 'X'")
    if meta.get("U_true") is not None:
        data["U_true"] = meta["U_true"]
    if meta.get("code_delay"):
        data["code_delay_prn"] = np.array(list(meta["code_delay"]), dtype=np.int64)
        data["code_delay_samples"] = np.array(list(meta["code_delay"].values()), dtype=float)
    if meta.get("cfg") is not None:
        data["cfg_json"] = config_to_json(meta["cfg"])
    if meta.get("floor_db") is not None:
        data["floor_db"] = float(meta["floor_db"])
    data["provenance_json"] = json.dumps(stamp())
    data["indexing"] = INDEXING
    if fmt == "npz":
        np.savez(target, **{k: np.asarray(v) for k, v in data.items()})
    else:
        savemat(target, data, do_compression=False, oned_as="column")


def load_sim(source: str | Path | BinaryIO, fmt: str | None = None) -> dict:
    """Read a file written by save_sim (or any .npz/.mat with an "X") into the simulate() output layout."""
    fmt = _fmt(source, fmt)
    if fmt == "npz":
        if not _is_zip(source):
            raise ValueError("not a .npz archive (expected np.savez / save_sim output)")
        with np.load(source, allow_pickle=False) as f:
            raw = {k: f[k] for k in f.files}
    else:
        raw = {k: v for k, v in loadmat(source).items() if not k.startswith("__")}
    if "X" not in raw:
        raise ValueError(f"file has no variable 'X' (found: {sorted(raw)})")

    def text(k: str) -> str | None:
        return None if k not in raw else str(np.atleast_1d(raw[k]).ravel()[0])

    def arr(k: str) -> np.ndarray | None:
        return None if k not in raw else np.asarray(raw[k], dtype=np.complex128)

    U = arr("U_true")
    prn = np.atleast_1d(raw.get("code_delay_prn", np.array([], dtype=int))).ravel()
    delay = np.atleast_1d(raw.get("code_delay_samples", np.array([]))).ravel()
    cfg_json, prov = text("cfg_json"), text("provenance_json")
    meta = {"U_true": U, "r_true": None if U is None else U.shape[1],
            "code_delay": {int(p): float(d) for p, d in zip(prn, delay)},
            "cfg": None if cfg_json is None else config_from_json(cfg_json),
            "floor_db": float(np.ravel(raw["floor_db"])[0]) if "floor_db" in raw else None,
            "provenance": None if prov is None else json.loads(prov)}
    return {**{k: arr(k) for k in ARRAYS}, "meta": meta}
