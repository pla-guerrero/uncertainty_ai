# Reference pre-registration — Project 4, on the stand-in

A worked example of form. **It proves nothing about foresight:** the author wrote the generator, knew its effects, and ran the notebook more than once while building the project. The choices were not changed after the first execution.

| | Field | Entry |
|---|---|---|
| 1 | Date, commit, who | 2 January 2027; course author; fingerprint in `preregistration.json` |
| 2 | Data seen so far | Training days of the generated campaign. Results of Project 3 on simulated campaigns with the same effect sizes |
| 3 | Question and population | Patches of new flying days of the same campaign: same calibration, sun angle 20° to 45°, at most 3 minutes after the reference |
| 4 | Unit | The day: its two flights share the haze. Nothing larger varies within the campaign, since the calibration is common to all days. 42 days, assigned at random: 15 test, 15 calibration, 12 training |
| 5 | Exclusions | None beyond the gates of field 10 |
| 6 | Retrievals | FLD; FLD with two fitted coefficients; FLD with a network for the depth. Weight decay 0.01, 0.1 or 1 by left-out training days |
| 7 | Effects table | Noise: from the calibration frames. Scale 2 %: certificate (of the stand-in). Session, height, absorption, haze, sun drift: assumed, sizes of Project 3 |
| 8 | Primary analysis | Interval score of the calibrated visible 90 % interval on injected panels, mean per day; three paired differences; two-sided $t$ test over days, Holm, 5 %; adoption rule of the brief, minimum coverage 0.85 |
| 9 | Expectation | Repair and network better than the FLD; repair slightly better than the network, as in Project 3, probably not resolved with 15 days. A difference below 0.03 would not matter in practice (judgement) |
| 10 | Gates | Training range of the sun angle ± 1°; alarm at a rank p-value of at most 0.10; half-width at most 0.20 (assumed requirement) |
| 11 | What would change my mind | FLD kept if the repair does not beat it or covers less than 0.85. Budget distrusted if the factor exceeds twice 1.645 |
| 12 | Reported whatever happens | The family, coverage of all three, refusals, the audit |

**Deviations:** none.
