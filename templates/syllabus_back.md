## Own-data track

Every lab has a synthetic part with known truth. Weeks marked **+ own data** add a part on your data; the week-by-week entries say what it does.

**What the data is**

| Data | Form | Enters in |
|---|---|---|
| Frames from the stereo camera | single-band `.tif` files of digital numbers, one stream per band | noise model, calibration, retrieval, registration |
| Radiometric calibration | camera DN compared with a spectrometer measurement of the same target | Weeks 1.1, 1.3, 1.5, 1.6, 1.9, 1.10 and Project 1 |
| Orthomosaic | stitched from the flight frames | spatial statistics (2.2), validation (2.14), dense prediction and registration (3.9) |

**How it is read.** A manifest, `dataset.yaml`, at the root of your data folder lists the files; `uqcourse.data` reads the `.tif` frames with their TIFF tags, the spectrometer spectrum, and the orthomosaic. The format is described in [`uqcourse/data/README.md`](uqcourse/data/README.md). Raw data is never committed: it lives under the path in the `UQCOURSE_DATA` environment variable, and `data/` is git-ignored. Without that variable every notebook runs on a synthetic stand-in with the same layout.

**Cautions built into the labs** (from the remote-sensing review)

- **Calibration against a spectrometer is an errors-in-variables problem.** The spectrometer has its own radiance uncertainty, and that error is common to both cameras, so it is correlated between the two band coefficients. Week 1.1 shows why this correlation decides the size of the fluorescence uncertainty.
- **Band matching is a budget term.** The spectrometer spectrum has to be weighted with the filter response; a calibration under a smooth source spectrum fixes transmission amplitude, not the per-pixel band depth in sunlight.
- **Retrieve per frame before relying on the orthomosaic.** Stitching blends pixels seen at different view angles, and the filter wavelength shifts with angle.
- **A reference target is a reference, not truth.** It has its own uncertainty, and pixels on one panel are not independent samples.
- **Vegetation pixels have no labels.** Labelled tests come from injecting known synthetic fluorescence into real frames.

**Still needed from you, before the own-data parts of Part B are written**

1. Bit depth of the `.tif` files, and whether they are raw or already corrected (dark, flat-field, vignetting).
2. Where exposure time and gain are recorded (TIFF tags, a log file, fixed).
3. The calibration set-up: the target, whether there are repeated frames at several signal levels or exposures, whether dark frames exist, the spectrometer file format and its stated uncertainty.
4. Whether flights include a non-fluorescent reference target or an LED reference, and at how many levels.
5. The stitching software, and whether per-frame camera poses are exported.

## Solutions and verification

- **Every derivation and every problem has a worked solution**, in a separate `solutions/` folder per week, behind the solution lock.
- **Every lab has two notebooks**: `lab.ipynb` with the blanks to fill and `lab_solution.ipynb` fully worked. Both are generated from one master source so they cannot drift apart.
- **Numerical answers are checkable without opening the solution**: each lab has `pytest` checkpoints with tolerances derived in Week 1.2.
- **The solutions are themselves verified**: CI executes every solution notebook end to end; each derivation solution cites the textbook section it can be cross-checked against and has a numerical test.
- **Own-data parts** cannot have fixed numerical answers. Their solutions give the method, the code, and the sanity checks the result must pass.

## The shelf: core books

| Book | Used for |
|---|---|
| Murphy, *Probabilistic Machine Learning: An Introduction* and *Advanced Topics* (free, probml.github.io) | Main ML reference throughout |
| Krause & Hübotter, *Probabilistic Artificial Intelligence* (arXiv:2502.05244) | Second main text, with exercises and solutions; strong on sequential decisions |
| Bishop & Bishop, *Deep Learning: Foundations and Concepts* (2024; free to read at bishopbook.com) | Deep-learning background |
| MacKay, *Information Theory, Inference, and Learning Algorithms* (free) | Inference from first principles |
| Jaynes, *Probability Theory: The Logic of Science* | Foundations |
| Gelman et al., *Bayesian Data Analysis*, 3rd ed. (free) | Applied and hierarchical Bayes |
| Vershynin, *High-Dimensional Probability* (free) | Concentration inequalities |
| Rasmussen & Williams, *Gaussian Processes for Machine Learning* (free) | Gaussian processes |
| Wikle, Zammit-Mangion & Cressie, *Spatio-Temporal Statistics with R* (free online) | Spatial statistics |
| Smith, *Uncertainty Quantification* (SIAM, 2nd ed. 2024); Sullivan, *Introduction to Uncertainty Quantification* (Springer) | Classical UQ; the second for the measure-theoretic view |
| Rodgers, *Inverse Methods for Atmospheric Sounding* | Retrieval theory |
| Särkkä & Svensson, *Bayesian Filtering and Smoothing* (2nd ed. 2023, free) | Filtering |
| Angelopoulos, Barber & Bates, *Theoretical Foundations of Conformal Prediction* (arXiv:2411.11824) | Conformal theory |
| Molnar, *Interpretable Machine Learning* (free) | Explainability |
| Mucsányi et al., *Trustworthy Machine Learning* (arXiv:2310.08215) | OOD, explainability and uncertainty in one text |
| Camps-Valls, Tuia, Zhu & Reichstein (eds.), *Deep Learning for the Earth Sciences* | Domain context |
| JCGM 100 / 101 / 102 (GUM and supplements, free at bipm.org); EMVA Standard 1288 | Metrology and camera characterisation |
| Barfoot, *State Estimation for Robotics* (2nd ed. 2024, free); Kochenderfer, Wheeler & Wray, *Algorithms for Decision Making* (free); Carlone et al. (eds.), *SLAM Handbook* (free) | Robotics block |

## Courses, lecture series and tutorials

**Probability, Bayes, core UQ**
- Hennig, *Probabilistic Machine Learning* (Tübingen Machine Learning, YouTube): backbone for Semester 1.
- McElreath, *Statistical Rethinking* (github.com/rmcelreath/stat_rethinking_2025); Vehtari, *Bayesian Data Analysis* course (Aalto, with videos).
- Gal, *Uncertainty in Deep Learning* (Oxford): a comparable course; adds probability from rational betting and loss-calibrated inference.
- R. Tibshirani, *Advanced Topics in Statistical Learning* (Berkeley): notes on conformal prediction, calibration and scoring.
- Roth, *Uncertain: Modern Topics in Uncertainty Estimation* (UPenn): multicalibration.
- Ramdas, *Sequential Analysis*: e-values, confidence sequences.
- Hüllermeier, *Uncertainty in Machine Learning* tutorials; University of Jena, *Uncertainty in Deep Learning* course page; Valdenegro-Toro, ESSAI 2023 short course (videolectures.net).
- NeurIPS 2020 tutorial by Tran, Lakshminarayanan and Snoek (neurips.cc/virtual/2020/tutorial/16649); Wilson, ICML 2020 tutorial (icml.cc/virtual/2020/tutorial/5750); MIT 6.S191 lecture on evidential deep learning.
- Angelopoulos & Bates conformal prediction tutorial (youtu.be/nql000Lu_iE and youtube.com/watch?v=TRx4a2u-j7M).
- MIT course on flow matching and diffusion models, with notes and labs.
- Gaussian Process Summer School (gpss.cc) and Nordic Probabilistic AI School recordings.

**Explainability and foundation models**
- NeurIPS 2025 tutorial on explainable AI (Zhang, Lakkaraju, Adebayo); Cambridge L193 *Explainable AI* slides; CVPR 2026 tutorial on principled interpretability in vision.
- ARENA curriculum and Neel Nanda's walkthroughs; Bau, *Neural Mechanics* (Northeastern).
- ACL 2025 and NeurIPS 2026 tutorials on uncertainty quantification for LLMs.

**Remote sensing and metrology**
- NPL e-learning, *Uncertainty Analysis for Earth Observation* (free, about one day).
- Stachniss, *Photogrammetry I & II* (ipb.uni-bonn.de/photogrammetry-i-ii).

**Robotics**
- Stachniss, *Mobile Sensing and Robotics*; Stanford AA228 (aa228.stanford.edu); Levine, CS 185/285 (rail.eecs.berkeley.edu/deeprlcourse); Tedrake, *Underactuated Robotics*.

## Repositories and toolboxes

| Area | Repositories |
|---|---|
| Deep-learning UQ | `lightning-uq-box/lightning-uq-box`, `torch-uncertainty/torch-uncertainty`, `aleximmer/Laplace`, `google/uncertainty-baselines` |
| Conformal | `scikit-learn-contrib/MAPIE`, `ml-stat-Sustech/TorchCP`, `aangelopoulos/conformal-prediction`, `henrikbostrom/crepes` |
| Evaluation | `torchmetrics` calibration metrics; `uncertainty-toolbox/uncertainty-toolbox` (no release since 2023, reference only) |
| Probabilistic programming | `pyro-ppl/numpyro`, `pymc-devs/pymc`, `blackjax-devs/blackjax` |
| GPs and Bayesian optimisation | `cornellius-gp/gpytorch`, `meta-pytorch/botorch` |
| State-space models | `probml/dynamax` |
| Simulation-based inference | `sbi-dev/sbi` |
| Sensitivity analysis | `SALib/SALib` |
| Metrology for EO | `comet-toolkit/punpy`, `comet-toolkit/obsarray` |
| Explainability | `meta-pytorch/captum`, `shap/shap`, `interpretml/interpret`, `understandable-machine-intelligence-lab/Quantus`, `TRAIS-Lab/dattri` |
| Mechanistic interpretability | `TransformerLensOrg/TransformerLens`, `decoderesearch/SAELens`, `decoderesearch/circuit-tracer`, `adamkarvonen/SAEBench`, `ARENA-education/ARENA_materials` |
| LLM uncertainty | `IINemo/lm-polygraph` |
| EO data and models | `torchgeo/torchgeo` |
| Robotics | `borglab/gtsam`, MuJoCo and MuJoCo Playground, `nerfstudio-project/gsplat`, LeRobot |
| Reading lists | `ENSTA-U2IS-AI/awesome-uncertainty-deeplearning`, `valeman/awesome-conformal-prediction` |
| Worked code for the textbooks | `probml/pyprobml` (maintenance mode), `rlabbe/Kalman-and-Bayesian-Filters-in-Python` (last updated 2024) |

## Repository layout

```
uncertainty_ai/
├── README.md                  overview, how to start, generated progress tracker
├── SYLLABUS.md                this document (generated)
├── course.yaml                single source: every week, its derivation, lab, reading and hours
├── templates/                 front and back matter of the syllabus
├── NOTATION.md, ERRATA.md
├── requirements.txt, Makefile
├── uqcourse/                  shared package
│   ├── simulator.py           synthetic FLD case study with known truth
│   ├── propagate.py           law of propagation of uncertainty, Monte Carlo
│   ├── metrics.py             coverage, exact binomial intervals, scoring rules
│   └── data/                  adapters for .tif frames, spectrometer files, orthomosaics
├── tests/                     unit tests of the shared package
├── tools/                     build, lab generator, solution runner, solution lock, deck, review ladder
├── tutor/PROMPTS.md           grader, Socratic tutor and examiner prompts
├── inventory/                 concept inventory
├── log/                       hours, errors, progress
├── week0_orientation/
├── semester1/
│   └── 1.01_what_uncertainty_is/
│       ├── README.md          scope, objectives, time budget, path, minimum viable week (generated)
│       ├── problem_zero.md
│       ├── notes.md           self-contained: assumptions, results with justified steps, worked example
│       ├── problems.md        faded examples, then cumulative problems
│       ├── hints.md           three levels
│       ├── predictions.md
│       ├── lab_master.py      single source of the two notebooks
│       ├── lab.ipynb          synthetic part, then own-data part
│       ├── tests/             pytest checkpoints
│       ├── explain.md, attempt.md, cards.yaml
│       └── solutions/         problems_solutions.md, lab_solution.ipynb, rubric.md
├── semester2/ … semester4/, block5/, block6/
└── .github/workflows/         unit tests, solution notebooks, link check
```

## Staying current after the course

- **Venues.** UAI, AISTATS, NeurIPS, ICML, ICLR, TMLR, COPA (conformal); for EO: IEEE TGRS, Remote Sensing of Environment, ISPRS Journal, IGARSS, and the ML4Earth / AI4EO workshops; for robotics: RSS, CoRL, ICRA, IROS, L4DC, RA-L.
- **Habit.** One new paper per week written up as claim, assumptions and falsifier, filed under `references/`.
- **Open questions worth owning.** UQ under spatial and temporal dependence; combining metrological uncertainty with learned-model uncertainty in one budget; validation of uncertainty without ground truth; calibration of geospatial foundation models under geographic shift; sim-to-real discrepancy in simulation-trained retrievals; uncertainty that is calibrated enough to plan on.

## What the reviews changed

| Review | Main findings acted on |
|---|---|
| Core UQ curriculum | Added testing and e-values, concentration, hierarchical models and model comparison, spatial statistics, generalised Bayes and PAC-Bayes, calibration theory, errors-in-variables, function-space deep UQ, generative density models, martingale posteriors. Split five overloaded weeks. Fixed two prerequisite inversions (quantile regression now precedes conformal; calibration is defined before simulation-based calibration uses it). |
| Explainability and frontier | Added evaluation and manipulation of explanations, concept models, training-data attribution, causal explanation, evaluation uncertainty. Split mechanistic interpretability and LLM uncertainty into two weeks each, with the 2026 critiques of sparse autoencoders and of hallucination-detection benchmarks built in. Gave geospatial foundation models their own week. |
| Remote sensing and robotics | Added a four-week measurement part (camera, calibration chain, FLD error anatomy, atmosphere) and a validation week. Corrected physical mistakes in the own-data plan. Turned the robotics swaps into a separate eight-week block, so distributional regression and the standards week stay. |
| Teaching design | Found the previous weeks under-counted (some at 14–18 h for a nominal 10). Added week 0, diagnostics, problem zero, fading examples, cumulative problems, the solution lock, spaced retrieval, gates, consolidation weeks, the minimum viable week and the theory/practice taxonomy. |
| Reference check | All 95 arXiv identifiers of draft 2 resolve to the intended paper. Fixed two attributions, five renamed repository paths, and the edition of one textbook; flagged three repositories as stale. Identifiers added in draft 3 were not part of this check. |
