# Uncertainty datasheet

| Field | Content |
|---|---|
| Product | sun-induced fluorescence radiance at the O2-A band, mW m⁻² nm⁻¹ sr⁻¹, patches of 8 × 8 pixels |
| Data | GENERATED FRAMES, no instrument |
| Retrieval | FLD with a correction of the band depth: repair; trained on 12 days |
| Interval | 90 %, half-width √(q̂² u_vis² + 1.645² u_hid²), q̂ = 1.98 from 15 calibration days |
| What the level means | average over patches and days exchangeable with the calibration days, for the visible part; the hidden part rests on the effects table |
| Validation on injected panels | 15 test days: coverage 0.95 ± 0.06 (95 % interval over days), visible part only |
| Validation on vegetation | generated truth: coverage 0.92 ± 0.10; impossible on real flights without an independent measurement |
| Domain | sun zenith angle 21° to 46°, up to 3.0 min after the reference; outside: no value |
| Refused on the test days | 10 % by support, 10 % by the null test of the day, 8 % by the half-width limit 0.20 |
| Main driver, one patch | haze drift (43 % of the stated variance, u = 0.079) |
| Main driver, campaign mean | scale (82 %, u = 0.032); do not divide patch uncertainties by √n |
| Not tested | scale, session, path height, spectral slope of vegetation, registration of the two cameras, filter response |
| Do not use for | flights without a reference and panels; single patches marked as refused; differences between campaigns without a common calibration |
| Pre-registration | sha256 97dd7a6bc7edeb3e; deviations: none recorded |
