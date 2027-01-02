# Using your own data

The labs read your data through a small manifest, so nothing in the course depends on how your
folders are organised. Raw data never goes into the repository.

## 1. Point the course at your data

```bash
export UQCOURSE_DATA=/path/to/your/data
```

If the variable is not set, the labs generate a synthetic stand-in with the same layout and say
so in their first cell.

## 2. Write `dataset.yaml` at the root of that folder

```yaml
cameras:
  in:  {band_centre_nm: 760.7, band_fwhm_nm: 1.0}   # band inside the O2-A feature
  out: {band_centre_nm: 757.9, band_fwhm_nm: 1.0}   # continuum band

calibration:
  - level: session_a            # any label; one entry per target radiance or session
    spectrometer: cal/session_a/spectrum.csv   # wavelength [nm], spectral radiance
    u_rel_spectrometer: 0.02    # relative standard uncertainty of the spectrometer radiance
    exposure_s: 0.002           # optional
    frames:
      in:  "cal/session_a/cam_in/*.tif"
      out: "cal/session_a/cam_out/*.tif"
    dark:                       # optional
      in:  "cal/dark/cam_in/*.tif"
      out: "cal/dark/cam_out/*.tif"

flights:
  - name: 2026-07-14_barley
    frames:
      in:  "flights/2026-07-14/cam_in/*.tif"
      out: "flights/2026-07-14/cam_out/*.tif"
    exposure_s: 0.002           # optional
    irradiance:                 # optional: band irradiances during the flight, if measured
      E_in: 480.0
      E_out: 1200.0
    orthomosaic:                # optional, the stitched product
      in:  "flights/2026-07-14/ortho_in.tif"
      out: "flights/2026-07-14/ortho_out.tif"
    reference:                  # optional: frames of a non-fluorescent target seen in flight (Week 1.7)
      reflectance: 0.5          # optional
      roi: [100, 400, 200, 600] # optional [y0, y1, x0, x1]; omit if the reference fills the frame
      frames:
        in:  "flights/2026-07-14/reference/cam_in/*.tif"
        out: "flights/2026-07-14/reference/cam_out/*.tif"
```

Optionally, repeated observations of a reference panel (Week 1.8):

```yaml
reference_series:
  - time_s: 0                   # seconds since any fixed start
    height_m: 30                # height of the camera above the panel
    sza_deg: 33.0               # optional: solar zenith angle
    frames:
      in:  "panel/t000/cam_in/*.tif"     # crops containing only the panel
      out: "panel/t000/cam_out/*.tif"
```

The band centres and widths above are placeholders. Use your filters' values.

## 3. Check that it loads

```python
from uqcourse import data
for level in data.load_calibration():
    print(level.camera, level.level, level.frames.shape, level.radiance_ref, level.meta["dtype"])
```

`read_tif` also returns the TIFF tags of each file, so exposure time or gain can be read from
the file if your camera software wrote them there.

## What the adapter assumes, and what to tell it

| Assumption | If it does not hold |
|---|---|
| Frames are single-band `.tif` files of raw digital numbers | If a flat-field, vignetting or dark correction was already applied, say so in the manifest under `processing:`; the noise model of Week 1.5 needs raw numbers |
| The spectrometer file has two numeric columns, wavelength in nm and spectral radiance | Convert once, or extend `read_spectrum` |
| The filter response is Gaussian with the given centre and width | Replace `band_radiance` with the measured response when you have it |
| The spectrometer and the camera looked at the same target at the same time | Footprint and timing mismatch enter the budget as Type B terms in Week 1.6 |
