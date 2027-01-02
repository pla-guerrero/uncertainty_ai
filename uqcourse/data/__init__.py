"""Adapters for your own data: .tif frames from the stereo camera, spectrometer files, orthomosaics.

Nothing here is specific to one instrument. A small manifest, `dataset.yaml`, at the root of the
data folder says where the files are; see `uqcourse/data/README.md` for its format.

    export UQCOURSE_DATA=/path/to/your/data      # never inside the repository

If the variable is not set, a synthetic stand-in with the same layout is generated in a
temporary folder, so every notebook runs without private data.
"""
from .io import (CalibrationLevel, band_radiance, data_root, load_calibration, load_exposure_series, load_flight_frames,
                 load_manifest, load_orthomosaic, load_reference_frames, load_reference_series, read_spectrum, read_tif, using_standin)
from .standin import write_standin

__all__ = [
    "CalibrationLevel", "band_radiance", "data_root", "load_calibration", "load_exposure_series", "load_flight_frames",
    "load_manifest", "load_orthomosaic", "load_reference_frames", "load_reference_series", "read_spectrum", "read_tif", "using_standin",
    "write_standin",
]
