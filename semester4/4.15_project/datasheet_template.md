# Uncertainty datasheet — minimal template

One page that travels with the map. It answers four questions: what is the number, what does its interval mean, where does it hold, what was not tested. It stands alone in this project. The week *Decisions, communication, standards, regulation* treats datasheets, decision rules and the regulation behind them in general; if you have done it, extend this page and keep these fields.

| Field | Content | Comes from |
|---|---|---|
| Product | quantity, unit, patch size | M0 |
| Data | own flights or generated frames; dates, site, instrument (**you supply these**) | manifest |
| Retrieval | equation in words, what was learned, on how many days | M2, M4 |
| Interval | level, formula, factor, number of calibration units | M3 |
| What the level means | average over what; which part is covered by a theorem and which rests on a budget | M3 |
| Validation on injected panels | coverage ± interval, unit and number of units | M4 |
| Validation on vegetation | independent measurement, or "none" | M4 |
| Domain | range of conditions in which values are given; what happens outside | M5 |
| Refused on the test days | share by gate | M5 |
| Main driver, one patch | row, share, $u$ | M6 |
| Main driver, campaign mean | row, share, $u$; how uncertainties of means must be formed | M6 |
| Not tested | every effect that no label contains, and every effect you know to be missing | brief, section 6 |
| Do not use for | the misreadings you expect | you |
| Pre-registration | fingerprint; deviations | M3 |

Rules: no number without its unit of repetition; "none" is an allowed entry, an empty field is not; the page is generated from `results`, not typed.
