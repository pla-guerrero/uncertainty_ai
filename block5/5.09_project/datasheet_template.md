# Uncertainty datasheet — template for a map from a planned flight

One page that travels with the map. It answers: what is the product, what do its intervals mean, which flight made it, when would the other flight have been better, what was not tested.

| Field | Content | Comes from |
|---|---|---|
| Product | quantity, threshold, plot size, decision rule | M0 |
| Data | simulated fields or own flights; dates, site, instrument (**you supply these**) | M4 |
| Flight | planner or pattern, seconds, what the clock includes | M2, M7 |
| Interval per plot | level, formula, factor, number and origin of calibration fields | M5 |
| Interval of the area | level, how the plots were combined, widening, width | M5 |
| What the level means | average over what | brief, section 5B |
| Validation, model right | coverage ± interval, number of fields | M5 |
| Validation, model wrong | the lowest coverage found and the world in which it was found | M5 |
| Validation on real fields | number of fields and kind of ground truth, or "none" | trial |
| When the other flight is better | cases, with the size of the loss | M6 |
| Decision cost | value ± interval, the two costs, the primary difference | M4 |
| Assumed, not measured | every size that was typed in | M1 |
| Do not use for | the misreadings you expect | you |
| Pre-registration | fingerprint; deviations | M3 |

Rules: no coverage without the number of **fields**; "none" and "not examined" are allowed entries, an empty field is not; the page is generated from `results`, not typed.
