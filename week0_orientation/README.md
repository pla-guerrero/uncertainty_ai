# Week 0 — Orientation and pilot

One week, about 8 hours. Nothing here is graded. The week has three jobs: get the tools running, see the whole case study end to end once before taking it apart, and measure where you start.

## What to do

| # | Task | File | Time |
|---|---|---|---|
| 1 | Install, run the unit tests | `make test` | 0.5 h |
| 2 | Run the end-to-end pipeline and answer its six questions in writing | `pipeline.ipynb` | 3 h |
| 3 | Point the course at your own data and check that it loads | [`uqcourse/data/README.md`](../uqcourse/data/README.md), last section of `pipeline.ipynb` | 1.5 h |
| 4 | Take the concept inventory, closed-book, with a confidence for every answer | [`inventory/uq_concepts.md`](../inventory/uq_concepts.md) | 1 h |
| 5 | Mark the inventory and compute your Brier score | [`inventory/answers.md`](../inventory/answers.md) | 0.5 h |
| 6 | Set up the card deck and the three log files | `make deck`, [`log/`](../log/) | 0.5 h |
| 7 | Read the syllabus sections 1–3 and the tutor prompts | [`SYLLABUS.md`](../SYLLABUS.md), [`tutor/PROMPTS.md`](../tutor/PROMPTS.md) | 1 h |

## Why a pipeline before any theory

The pipeline notebook uses the course library as a black box: simulate a scene, image it with two cameras, calibrate them against a spectrometer reading, retrieve fluorescence, attach an uncertainty, and check the uncertainty against the known truth. Every later week opens one of those boxes. Seeing the whole first gives each week a place to land.

The notebook asks six questions. Write your answers in `answers.md` in this folder before Week 1.1 and do not revise them. You will come back to them at the first gate.

## The pilot

Weeks 0, 1.1 and 1.2 are a pilot for the hour estimates. Log your actual hours in [`log/hours.csv`](../log/hours.csv) from today. After Week 1.2, compare them with the budgets in the week READMEs and rescale everything after it if needed.

## Your own data

When `UQCOURSE_DATA` is not set, the last section of the notebook runs on a synthetic stand-in and says so. Once you have written a `dataset.yaml` for your `.tif` frames and spectrometer files, the same cells run on your data. Note in `answers.md` anything the loader gets wrong or cannot find (bit depth, exposure time, dark frames): those are inputs for the own-data parts of Weeks 1.5 and 1.6.

## Done when

- [ ] `make test` passes
- [ ] `pipeline.ipynb` runs top to bottom
- [ ] six answers written in `answers.md` and committed
- [ ] inventory attempt and Brier score committed
- [ ] hours logged
