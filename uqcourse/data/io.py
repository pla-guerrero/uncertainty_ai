"""Reading .tif frames, spectrometer spectra and the dataset manifest."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
import yaml

_STANDIN_DIR: Path | None = None


def using_standin() -> bool:
    """True when UQCOURSE_DATA is not set and the synthetic stand-in is in use."""
    return not os.environ.get("UQCOURSE_DATA")


def data_root() -> Path:
    """Folder holding `dataset.yaml`: $UQCOURSE_DATA, or a generated synthetic stand-in."""
    global _STANDIN_DIR
    env = os.environ.get("UQCOURSE_DATA")
    if env:
        root = Path(env).expanduser()
        if not (root / "dataset.yaml").exists():
            raise FileNotFoundError(
                f"UQCOURSE_DATA={root} has no dataset.yaml. See uqcourse/data/README.md.")
        return root
    if _STANDIN_DIR is None:
        from .standin import write_standin
        _STANDIN_DIR = Path(tempfile.mkdtemp(prefix="uqcourse_standin_"))
        write_standin(_STANDIN_DIR)
    return _STANDIN_DIR


def load_manifest(root: Path | None = None) -> dict:
    root = data_root() if root is None else Path(root)
    manifest = yaml.safe_load((root / "dataset.yaml").read_text())
    manifest["_root"] = str(root)
    return manifest


def read_tif(path: str | Path) -> tuple[np.ndarray, dict]:
    """Read one .tif. Returns (array as float64, metadata).

    Metadata holds the dtype, shape and whatever TIFF tags the file carries, so that exposure
    time or gain can be picked up if the camera wrote them. Multi-page files return all pages.
    """
    path = Path(path)
    with tifffile.TiffFile(path) as tif:
        arr = tif.asarray()
        page = tif.pages[0]
        tags = {}
        for tag in page.tags.values():
            value = tag.value
            if isinstance(value, (bytes, np.ndarray)) or (hasattr(value, "__len__") and len(str(value)) > 200):
                continue
            tags[tag.name] = value
        meta = dict(path=str(path), dtype=str(arr.dtype), shape=arr.shape,
                    bits_per_sample=tags.get("BitsPerSample"), tags=tags,
                    is_geotiff=bool(getattr(tif, "is_geotiff", False)))
    return arr.astype(np.float64), meta


def read_spectrum(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column text file: wavelength in nm, spectral radiance. Header lines are skipped."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace(";", ",").replace("\t", ",").split(",")
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            continue
    if not rows:
        raise ValueError(f"no numeric rows found in {path}")
    wl, rad = np.array(rows).T
    order = np.argsort(wl)
    return wl[order], rad[order]


def band_radiance(wl: np.ndarray, rad: np.ndarray, centre_nm: float, fwhm_nm: float) -> float:
    """Radiance seen by a Gaussian band: the response-weighted mean of the spectrum.

    A Gaussian is a placeholder for the real filter transmission. Replace it with the measured
    response once you have one; Week 1.7 shows how much the difference matters.
    """
    sigma = fwhm_nm / (2 * np.sqrt(2 * np.log(2)))
    w = np.exp(-0.5 * ((wl - centre_nm) / sigma) ** 2)
    if np.trapezoid(w, wl) <= 0:
        raise ValueError("spectrum does not cover the band")
    return float(np.trapezoid(w * rad, wl) / np.trapezoid(w, wl))


@dataclass
class CalibrationLevel:
    """One calibration point of one camera: frames of a target whose radiance a spectrometer measured."""

    camera: str
    level: str
    frames: np.ndarray              # (n_frames, ny, nx), raw DN
    dark: np.ndarray | None         # (n_dark, ny, nx) or None
    exposure_s: float | None
    radiance_ref: float             # band radiance from the spectrometer
    u_rel_radiance_ref: float       # relative standard uncertainty of that value (Type B)
    meta: dict = field(default_factory=dict)

    def roi_means(self, roi: tuple[slice, slice] | None = None) -> np.ndarray:
        """Mean DN of each frame inside a region of interest (default: central quarter)."""
        ny, nx = self.frames.shape[-2:]
        if roi is None:
            roi = (slice(ny // 4, 3 * ny // 4), slice(nx // 4, 3 * nx // 4))
        return self.frames[:, roi[0], roi[1]].mean(axis=(1, 2))

    def dark_level(self, roi: tuple[slice, slice] | None = None) -> float:
        if self.dark is None:
            return 0.0
        ny, nx = self.dark.shape[-2:]
        if roi is None:
            roi = (slice(ny // 4, 3 * ny // 4), slice(nx // 4, 3 * nx // 4))
        return float(self.dark[:, roi[0], roi[1]].mean())


def _stack(root: Path, pattern: str) -> tuple[np.ndarray, list[dict]]:
    paths = sorted(root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no files match {root / pattern}")
    arrays, metas = zip(*(read_tif(p) for p in paths))
    return np.stack(arrays), list(metas)


def load_calibration(manifest: dict | None = None) -> list[CalibrationLevel]:
    """Load every calibration level of every camera listed in the manifest."""
    manifest = load_manifest() if manifest is None else manifest
    root = Path(manifest["_root"])
    cameras = manifest["cameras"]
    out = []
    for entry in manifest.get("calibration", []):
        wl, rad = read_spectrum(root / entry["spectrometer"])
        for cam, pattern in entry["frames"].items():
            frames, metas = _stack(root, pattern)
            dark = None
            if entry.get("dark", {}).get(cam):
                dark, _ = _stack(root, entry["dark"][cam])
            band = cameras[cam]
            out.append(CalibrationLevel(
                camera=cam, level=str(entry["level"]), frames=frames, dark=dark,
                exposure_s=entry.get("exposure_s"),
                radiance_ref=band_radiance(wl, rad, band["band_centre_nm"], band["band_fwhm_nm"]),
                u_rel_radiance_ref=float(entry.get("u_rel_spectrometer", np.nan)),
                meta=metas[0]))
    return out


def load_flight_frames(flight: str | None = None, manifest: dict | None = None,
                       limit: int | None = None) -> dict[str, np.ndarray]:
    """Load the frames of one flight, per camera. Returns {camera: (n, ny, nx)}."""
    manifest = load_manifest() if manifest is None else manifest
    root = Path(manifest["_root"])
    flights = manifest.get("flights", [])
    entry = flights[0] if flight is None else next(f for f in flights if f["name"] == flight)
    out = {}
    for cam, pattern in entry["frames"].items():
        paths = sorted(root.glob(pattern))[:limit]
        out[cam] = np.stack([read_tif(p)[0] for p in paths])
    return out


def load_reference_frames(flight: str | None = None, manifest: dict | None = None) -> dict:
    """Frames of a non-fluorescent reference seen in flight, if the manifest lists one.

    Returns {} when there is none, else {"frames": {camera: (n, ny, nx)}, "roi": (slice, slice),
    "reflectance": float or None, "flight": name}. Without `flight`, the first flight that has a
    `reference` entry is used. `roi: [y0, y1, x0, x1]` in the manifest restricts the reference to
    part of the frame; without it the reference is taken to fill the field of view.
    """
    manifest = load_manifest() if manifest is None else manifest
    root = Path(manifest["_root"])
    flights = [f for f in manifest.get("flights", []) if f.get("reference")]
    if flight is not None:
        flights = [f for f in flights if f["name"] == flight]
    if not flights:
        return {}
    entry = flights[0]
    ref = entry["reference"]
    frames = {cam: _stack(root, pattern)[0] for cam, pattern in ref["frames"].items()}
    roi = ref.get("roi")
    roi = (slice(roi[0], roi[1]), slice(roi[2], roi[3])) if roi else (slice(None), slice(None))
    return dict(frames=frames, roi=roi, reflectance=ref.get("reflectance"), flight=entry["name"])


def load_reference_series(manifest: dict | None = None) -> list[dict]:
    """Repeated observations of a non-fluorescent reference, if the manifest lists them.

    Returns a list of {time_s, height_m, sza_deg (or None), frames: {camera: (n, ny, nx)}}, sorted by
    time. An empty list means the data set has none.
    """
    manifest = load_manifest() if manifest is None else manifest
    root = Path(manifest["_root"])
    out = []
    for entry in manifest.get("reference_series", []) or []:
        out.append(dict(time_s=float(entry.get("time_s", np.nan)), height_m=float(entry.get("height_m", np.nan)),
                        sza_deg=entry.get("sza_deg"),
                        frames={cam: _stack(root, pattern)[0] for cam, pattern in entry["frames"].items()}))
    return sorted(out, key=lambda e: e["time_s"])


def load_orthomosaic(flight: str | None = None, manifest: dict | None = None) -> dict[str, tuple[np.ndarray, dict]]:
    """Load the stitched orthomosaic of one flight, per camera, with its TIFF metadata."""
    manifest = load_manifest() if manifest is None else manifest
    root = Path(manifest["_root"])
    flights = manifest.get("flights", [])
    entry = flights[0] if flight is None else next(f for f in flights if f["name"] == flight)
    return {cam: read_tif(root / path) for cam, path in entry.get("orthomosaic", {}).items()}


def load_exposure_series(manifest: dict | None = None) -> list[dict]:
    """Load an exposure series of a steady target, if the manifest lists one.

    Returns a list of {camera, exposure_s, frames (n, ny, nx), dark (n, ny, nx) or None}, sorted
    by exposure. An empty list means the data set has no exposure series.
    """
    manifest = load_manifest() if manifest is None else manifest
    root = Path(manifest["_root"])
    out = []
    for entry in manifest.get("exposure_series", []) or []:
        for cam, pattern in entry["frames"].items():
            frames, _ = _stack(root, pattern)
            dark = None
            if entry.get("dark", {}).get(cam):
                dark, _ = _stack(root, entry["dark"][cam])
            out.append(dict(camera=cam, exposure_s=float(entry["exposure_s"]), frames=frames, dark=dark))
    return sorted(out, key=lambda d: (d["camera"], d["exposure_s"]))
