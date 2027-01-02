# Uncertainty Quantification in AI

A self-study graduate programme: from probability foundations to the state of the art in uncertainty quantification (UQ) and explainability for AI, with UAV remote sensing as the running application and two elective blocks: robotics, and PyTorch for uncertainty work.

> **Status: all entries are written** (four semesters, the robotics block and the PyTorch elective). Every lab runs on synthetic stand-in data; nothing has been run on real flights yet. The [README](README.md) lists the entries. References: the 95 arXiv identifiers and the repository paths of the second draft were checked and corrected; identifiers added later were opened by the reviewer who proposed them or are still unverified, and CI runs a link check.

---

## 1. Programme at a glance

The course grew from 30 to 83 weeks. It is now four semesters plus two elective blocks, each semester being 14 content weeks, one consolidation week and a two-week project.

| | Focus | Ends with |
|---|---|---|
| **Semester 1** | Probability, frequentist and Bayesian inference, the instrument and the retrieval, computation | Project 1: the instrument budget |
| **Semester 2** | Gaussian processes and spatial statistics, simulators and inverse problems, calibration and conformal prediction, validation | Project 2: the retrieval budget, three ways |
| **Semester 3** | Deep-learning UQ, generative models, scientific ML | Project 3: a learned retrieval under shift |
| **Semester 4** | Explainability, mechanistic interpretability, LLMs and foundation models, standards | Capstone |
| **Block 5 (elective)** | Robotics under uncertainty: estimate, map, plan, act | Robotics capstone |
| **Block 6 (elective)** | PyTorch and Lightning as tools (6.1–6.2, before Week 2.1), then the methods of Semesters 2–3 through the PyTorch libraries (6.3 after Week 3.6, 6.4 after Week 3.9) | A tested harness of your own |

**Three ways through it** (this repository follows the third)

| Path | What | Weeks |
|---|---|---|
| Fast path | Only the weeks marked ◆, plus consolidation and projects | 50 (38 content weeks) |
| Full programme | Semesters 1–4 | 68 (56 content weeks) |
| Full programme plus both electives | Semesters 1–4, Block 5 (robotics, 11 weeks) and Block 6 (PyTorch, 4 weeks) | 83 (68 content weeks) |

With a one- to two-week break between semesters, the full programme takes about a year and a half, and about two years with the robotics block. A diagnostic at the start of each part lets you run a week you already know in sprint mode (5 h), which shortens this.

**Load.** 10 h per week of course work. Reading and video are on top and are not counted. Each week's `notes.md` is self-contained, so problems and labs never depend on the outside reading.

**Running case study.** One problem is carried through the whole programme: retrieving sun-induced fluorescence by Fraunhofer line discrimination from a UAV narrow-band stereo camera. A synthetic generator with known truth ships with the repository; your own calibration and flight data enter through the own-data parts of the labs.

**Learning outcomes.** At the end you can:

1. Derive from first principles the main UQ frameworks (GUM, frequentist, Bayesian, Gaussian-process, conformal) and state precisely what each guarantees and assumes.
2. Characterise an instrument, build its uncertainty budget with correlation structure, and propagate it analytically, by Monte Carlo and through a learned model.
3. Validate an uncertainty statement against imperfect references and under spatial dependence and distribution shift.
4. Implement and critically evaluate the main deep-learning UQ methods, and say where current epistemic estimates are incomplete.
5. Apply and evaluate explanation methods, quantify the uncertainty of an explanation, and explain the sources of a model's uncertainty.
6. Read the current literature on UQ for foundation models and LLMs and identify open research questions for Earth observation and robotics.

---

## 2. What is theory and what is practice

### 2.1 Activity types

| Code | Activity | Counts as |
|---|---|---|
| R | Retrieval: flashcards, re-derivations that are due, cumulative problems | Theory |
| T1 | Working through the week's notes | Theory |
| T2 | Derivation or proof by hand | Theory |
| T3 | Problem set | Theory |
| C | Explaining: a 300-word explanation or a short talk | Theory |
| P1 | Implementation from scratch | Practice |
| P2 | Use of a library | Practice |
| P3 | Application to your own data | Practice |
| P4 | Reproduction of a published result | Practice |
| P5 | Project | Practice |

Reading a paper and writing notes on it is outside the 10 h, like all other reading.

### 2.2 A default week

| Block | Hours | What happens |
|---|---|---|
| R | 1.0 | About 10 minutes a day on the card deck, plus any re-derivation that is due |
| T1 | 1.5 | Notes, with the "why is this step legal?" prompts answered in writing |
| T2 + T3 | 1.5–2.5 | The week's derivation closed-book, then the problem set |
| C | 0.5 | `explain.md`: the week's idea for a first-year PhD student |
| P | 4.5–6.5 | Lab: predictions committed first, then from scratch, then library, then own data |

### 2.3 Hours by semester

| | Content weeks | Consolidation | Project weeks | Total weeks | Theory h | Practice h | Review h | Theory : practice |
|---|---|---|---|---|---|---|---|---|
| Semester 1 — Foundations and the measurement | 14 | 1 | 2 | 17 | 74 | 86 | 10 | 46 : 54 |
| Semester 2 — Models, simulators, guaranteed prediction | 14 | 1 | 2 | 17 | 66 | 94 | 10 | 41 : 59 |
| Semester 3 — Deep-learning UQ, generative and scientific ML | 14 | 1 | 2 | 17 | 53.5 | 106.5 | 10 | 33 : 67 |
| Semester 4 — Explainability and foundation models | 14 | 1 | 2 | 17 | 51.5 | 108.5 | 10 | 32 : 68 |
| Block 5 (elective) — Robotics under uncertainty | 8 | 1 | 2 | 11 | 34 | 66 | 10 | 34 : 66 |
| Block 6 (elective) — PyTorch for uncertainty work | 4 | 0 | 0 | 4 | 16 | 24 | 0 | 40 : 60 |
| **All** | **68** | **5** | **10** | **83** | **295** | **485** | **50** | **38 : 62** |

The split moves on purpose: derivation-heavy at the start (about 55 : 45 in the foundations), lab-heavy at the frontier (about 35 : 65), where reproducing and stress-testing published methods is the real skill. Every content week still keeps one derivation by hand. Project weeks are almost all practice; consolidation weeks are review and assessment and are counted separately.

In the semester tables, **T h** and **P h** are that week's theory and practice hours, **Practice types** uses the codes above, and **+ own data** marks a lab with a part on your own data.

---

## 3. How the course is taught

The first draft relied on good intentions: try closed-book, then read the solution. The teaching review found that this fails for a lone part-time learner in predictable ways, so the design now builds the following into the repository.

**Before the week**
- **Week 0.** Run the whole case-study pipeline end to end with libraries, take a 30-item concept inventory, and log your hours. Weeks 0–2 are a pilot: the hour estimates for every later week are rescaled from what these actually took.
- **Diagnostic per part.** Ten questions, 20 minutes. At 80% or more you take that part's known weeks in sprint mode: bare problems and the lab, no worked examples.

**During the week**
- **Problem zero.** Thirty minutes on the week's central problem before reading the notes. The point is to find out what you are missing, not to solve it.
- **Predict, then verify.** Numerical predictions are committed to `predictions.md` before the lab runs.
- **Fading worked examples.** The notes carry one full example; the first problem is a completion problem, the second gives goal and hint, the third is bare.
- **Cumulative problems.** About 40% of each problem set is unlabelled problems from earlier weeks, including "which interval, which guarantee?" questions, so choosing the method is practised and not only executing it.
- **Solution lock.** `make reveal WEEK=n` refuses to open the solutions until an attempt is committed. Rule of thumb: spend twice the suggested time before looking, then read only the missing step.
- **Graded before revealed.** An AI grader marks the committed attempt against a rubric before the solution is opened. A Socratic tutor prompt gives hints in three levels instead of answers.

**After the week**
- **Spaced retrieval.** Each week adds at most ten atomic cards and one integrative card to a single deck.
- **Re-derivation ladder.** Each key derivation comes back at one, four and twelve weeks, and at the gate. Each week's README lists what is due.
- **Error log.** Every miss is typed and turned into a card. Confidence per objective is logged and scored with the Brier score at each gate, so your own calibration is measured too.

**At the gates**
- **Consolidation week** in the middle of each semester: catch-up, drills drawn from the error log, a 60-minute written exam generated fresh from a specification, and a 20-minute oral with an AI examiner graded against a rubric. Below 80% means remediation before moving on.
- **One human review per semester.** A supervisor or colleague reads the project report. An AI grader can be lenient; this is the check on that.
- **Teach-back.** A 15-minute talk per part, and one talk per semester to a real audience.

**When life intervenes**
- **Minimum viable week.** Each README defines a 5 h version: the key derivation, the core of the lab, the cards.
- **Shift, never stack.** Miss one week and the consolidation week absorbs it. Miss more and the calendar moves. Weeks are never doubled up and gates are never skipped.
- **Breaks.** One to two weeks between semesters, and a longer pause during the flight-campaign season.

**Known limits.** The notes and solutions will be AI-written. They are guarded by numerical verification tests in CI, a textbook cross-reference for every derivation, and an `ERRATA.md`, but an expert human reading parts of them remains worth arranging.

---

## Semester 1 — Foundations and the measurement

| Wk | Topic | Theory: derive by hand | Practice: build in the lab | Practice types | T h | P h |
|---|---|---|---|---|---|---|
| | **Part A — Probability and frequentist inference** | | | | | |
| 1.1 ◆ | What uncertainty is | Law of propagation of uncertainty with correlated inputs; where the first-order term fails | GUM budget of the FLD measurement equation by hand, then Monte Carlo (JCGM 101), then `punpy` **+ own data** | P1 P2 P3 | 5.5 | 4.5 |
| 1.2 | Probability toolkit and concentration | Hoeffding's inequality by the Chernoff method | Coverage-test tolerances three ways (Clopper–Pearson, Hoeffding, DKW); these become the `pytest` tolerances of every later lab | P1 | 5.5 | 4.5 |
| 1.3 ◆ | Frequentist inference and resampling | Cramér–Rao bound; the delta method as GUM's propagation law in statistical language | Bootstrap, delta-method and Monte Carlo intervals for the retrieval; empirical coverage over 10,000 synthetic repetitions **+ own data** | P1 P3 | 5.5 | 4.5 |
| 1.4 ◆ | Testing, multiple testing, e-values | Ville's inequality from optional stopping | Benjamini–Hochberg over per-pixel anomaly tests; anytime-valid monitoring of interval coverage as data arrives | P1 | 5.5 | 4.5 |
| | **Part B — The measurement: instrument and retrieval** | | | | | |
| 1.5 ◆ | Camera model and noise | Photon-transfer relation σ² = K(μ − μ_dark) + σ_read² from Poisson statistics; why differencing a frame pair removes fixed pattern | Simulated sensor with known gain; recover gain and read noise from a photon-transfer curve **+ own data** | P1 P3 | 4.5 | 5.5 |
| 1.6 ◆ | Calibration chain, traceability, error correlation | Covariance of the two band coefficients when both cameras are calibrated against the same spectrometer, and how much of it cancels in the FLD ratio | Effects table encoded with `obsarray`; propagation with `punpy`, with and without error correlation **+ own data** | P2 P3 | 4.5 | 5.5 |
| 1.7 ◆ | Retrieval theory: anatomy of the FLD error | F = (L_in − d·L_out)/(1 − d) with d = E_in/E_out, and ∂F/∂d = (F − L_out)/(1 − d): a one-percent error in d is of the size of the signal | Sensitivity of F to band depth; simulate the angle-dependent filter shift on a high-resolution O2-A spectrum **+ own data** | P1 P3 | 4.5 | 5.5 |
| 1.8 | Atmosphere, illumination, geometry | Beer–Lambert correction of the band depth d(h) and its sensitivity to height and pressure | Simulate band depth against height and pressure; propagate a height error into F **+ own data** | P1 P3 | 4.5 | 5.5 |
| 1.C | *Consolidation and gate* | Catch-up, drills from the error log, 60-minute written gate and 20-minute oral on Parts A–B. | | R | 10 (review) | 0 |
| | **Part C — Bayesian inference and decisions** | | | | | |
| 1.9 ◆ | Bayesian inference | Posterior and predictive of Bayesian linear regression; evidence maximisation | Bayesian linear regression from scratch; credible versus confidence intervals as data grows and as the model is deliberately misspecified **+ own data** | P1 P3 | 5.5 | 4.5 |
| 1.10 ◆ | Hierarchical models, empirical Bayes, model comparison | James–Stein risk via Stein's lemma | Hierarchical model on a grouped toy problem; stack three retrieval forward models by leave-one-out **+ own data** | P1 P2 P3 | 5.5 | 4.5 |
| 1.11 ◆ | Information theory and proper scoring rules | The log score is the only local proper score; CRPS as an integral of Brier scores | Scoring-rule module (NLL, Brier, CRPS, interval score, PIT); show an improper score rewarding a dishonest forecaster | P1 | 5.5 | 4.5 |
| 1.12 | Decision theory and risk | Bayes estimators under quadratic, absolute and pinball loss; CVaR as the Rockafellar–Uryasev minimisation | Abstention rule and CVaR-optimal exposure setting under retrieval uncertainty | P1 | 5.5 | 4.5 |
| | **Part D — Computation** | | | | | |
| 1.13 ◆ | Monte Carlo, importance sampling, MCMC | Detailed balance of Metropolis–Hastings; volume preservation and reversibility of the leapfrog integrator | HMC from scratch on a banana-shaped posterior, then the retrieval posterior in NumPyro or BlackJAX **+ own data** | P1 P2 P3 | 5 | 5 |
| 1.14 ◆ | Variational inference and the Laplace approximation | The three forms of the ELBO; the Laplace evidence | Mean-field VI versus Laplace versus HMC on one posterior; measure the variance error **+ own data** | P1 P2 P3 | 5 | 5 |
| 1.P | *Project 1 (two weeks): the instrument budget* | | Effects table, GUM and Monte Carlo propagation, and Bayesian calibration for both cameras, with a 6-page report written as a thesis-methods section. | P5 | 2 | 18 |

### Week by week

#### Part A — Probability and frequentist inference

**1.1 — What uncertainty is** ([folder](semester1/1.01_what_uncertainty_is/))
- *Scope.* Kolmogorov axioms; Cox's theorem and de Finetti's exchangeability as two justifications of probability as a logic of uncertainty. Aleatoric versus epistemic, and why the split is model-relative. Error versus uncertainty; GUM Type A / Type B; standard and expanded uncertainty; independent, structured and common error correlation.
- *Own data.* First real budget. Repeated calibration frames give temporal noise only (Type A); the spectrometer's own radiance uncertainty, the matching of its spectrum to the filter band, and footprint or timing mismatch are Type B and common to both cameras, and are entered as such.
- *Read.* JCGM 100 (GUM) ch. 3–5 and JCGM 101; Hüllermeier & Waegeman, *Aleatoric and epistemic uncertainty in machine learning* (arXiv:1910.09457); Jaynes, *Probability Theory*, ch. 1–2; Povey & Grainger, *Known and unknown unknowns* (AMT 2015).
- *Watch.* 3Blue1Brown on Bayes' theorem; NPL e-learning *Uncertainty Analysis for Earth Observation*.

**1.2 — Probability toolkit and concentration** ([folder](semester1/1.02_probability_toolkit_and_concentration/))
- *Scope.* Sigma-algebras and conditional expectation at working level; martingales; Markov, Chebyshev, Hoeffding, Bernstein; the DKW inequality; exact binomial (Clopper–Pearson) intervals.
- *Read.* Vershynin, *High-Dimensional Probability*, ch. 2; Sullivan, *Introduction to Uncertainty Quantification*, ch. 2; Wasserman, *All of Statistics*, ch. 4.

**1.3 — Frequentist inference and resampling** ([folder](semester1/1.03_frequentist_inference_and_resampling/))
- *Scope.* Likelihood, Fisher information, Cramér–Rao, asymptotic normality of the MLE, the delta method; confidence versus credible versus prediction intervals; bias–variance; bootstrap and jackknife; sandwich covariance under misspecification.
- *Own data.* Bootstrap intervals for the radiometric coefficients of each camera.
- *Read.* Wasserman, *All of Statistics*, ch. 6–9; Efron & Hastie, *Computer Age Statistical Inference*, ch. 10–11.

**1.4 — Testing, multiple testing, e-values** ([folder](semester1/1.04_testing_multiple_testing_e_values/))
- *Scope.* Neyman–Pearson; validity of p-values; family-wise error and false discovery rate; e-values and Ville's inequality; confidence sequences and anytime-valid inference. Every coverage check, calibration test and out-of-distribution detector later in the course is a test.
- *Read.* Ramdas & Wang, *Hypothesis testing with e-values* (arXiv:2410.23614); Benjamini & Hochberg (JRSS-B 1995); Bates et al., *Testing for outliers with conformal p-values* (arXiv:2104.08279); Wasserman ch. 10.
- *Watch.* Ramdas, *Sequential Analysis* course notes.

#### Part B — The measurement: instrument and retrieval

**1.5 — Camera model and noise** ([folder](semester1/1.05_camera_model_and_noise/))
- *Scope.* Photon-to-digital-number chain; shot, read, dark and quantisation noise; pixel response and dark-signal non-uniformity; non-linearity.
- *Own data.* Photon-transfer curve from pairs of raw `.tif` calibration frames across signal levels or exposure times; dark level; linearity residuals; Allan deviation of a frame series to separate noise from drift of the source.
- *Read.* EMVA Standard 1288 (Release 4.0); Janesick, *Photon Transfer* (SPIE 2007).

**1.6 — Calibration chain, traceability, error correlation** ([folder](semester1/1.06_calibration_chain_traceability_error_correlation/))
- *Scope.* Spectrometer → camera transfer: the spectrometer's own traceability, convolution of its spectrum with the filter response, footprint and timing mismatch; independent, structured and common effects; effects tables; fiducial reference measurement principles.
- *Own data.* The effects table for the DN-against-spectrometer calibration of both cameras, fitted as an errors-in-variables problem because both sides carry uncertainty.
- *Read.* Mittaz, Merchant & Woolliams, *Applying principles of metrology to historical Earth observations from satellites* (Metrologia 2019); Merchant et al., *Uncertainty information in climate data records from Earth observation* (ESSD 2017); Goryl et al., *Fiducial reference measurements (FRMs): what are they?* (Remote Sensing 2023).
- *Watch.* NPL e-learning *Uncertainty Analysis for Earth Observation*.

**1.7 — Retrieval theory: anatomy of the FLD error** ([folder](semester1/1.07_retrieval_theory_anatomy_of_the_fld/))
- *Scope.* Assumptions of standard, three-band and improved FLD; spectral fitting and singular-vector methods; interference-filter wavelength shift with angle of incidence; out-of-band leakage.
- *Own data.* Per-pixel band-depth map from an in-flight non-fluorescent reference. A calibration under a smooth source spectrum fixes transmission amplitude, not the per-pixel band depth in sunlight.
- *Read.* Cendrero-Mateo et al., *Sun-induced chlorophyll fluorescence III: benchmarking retrieval methods* (Remote Sensing 2019); Damm et al. (RSE 2011); Alonso et al. (IEEE GRSL 2008); Mohammed et al., *Remote sensing of solar-induced chlorophyll fluorescence in vegetation: 50 years of progress* (RSE 2019).

**1.8 — Atmosphere, illumination, geometry** ([folder](semester1/1.08_atmosphere_illumination_geometry/))
- *Scope.* Oxygen absorption on the target–sensor path as a function of flight height; direct and diffuse irradiance; irradiance change between reference and target; BRDF and shadow fraction.
- *Own data.* Band depth against height across flights; reference-panel time series for irradiance drift.
- *Read.* Sabater et al., *Compensation of oxygen transmittance effects for proximal sensing retrieval of canopy-leaving SIF* (Remote Sensing 2018); Aasen et al., *Quantitative remote sensing at ultra-high resolution with UAV spectroscopy* (Remote Sensing 2018); Bendig et al. (IEEE TGRS 2020).

#### Part C — Bayesian inference and decisions

**1.9 — Bayesian inference** ([folder](semester1/1.09_bayesian_inference/))
- *Scope.* Priors, conjugacy and exponential families, Bayesian linear regression in closed form, posterior predictive, marginal likelihood and Occam's razor, Bernstein–von Mises, Bayes under misspecification.
- *Own data.* Bayesian calibration regression: posterior of gain and offset and their correlation.
- *Read.* Murphy, *Probabilistic Machine Learning: An Introduction*, ch. 4 and 11; Gelman et al., *Bayesian Data Analysis* (3rd ed.), ch. 1–3; MacKay, *Information Theory, Inference, and Learning Algorithms*, ch. 28.
- *Watch.* Hennig, *Probabilistic Machine Learning* (Tübingen), lectures 1–6; McElreath, *Statistical Rethinking*.

**1.10 — Hierarchical models, empirical Bayes, model comparison** ([folder](semester1/1.10_hierarchical_models_empirical_bayes_model_comparison/))
- *Scope.* Partial pooling and shrinkage; James–Stein; empirical Bayes; evidence versus leave-one-out; Bayesian model averaging and stacking.
- *Own data.* Per-pixel gain and offset pooled across pixels and across the two cameras.
- *Read.* *Bayesian Data Analysis*, ch. 5 and 7; Yao et al., *Using stacking to average Bayesian predictive distributions* (arXiv:1704.02030); Efron, *Large-Scale Inference*, ch. 1.
- *Watch.* Vehtari, *Bayesian Data Analysis* course (Aalto).

**1.11 — Information theory and proper scoring rules** ([folder](semester1/1.11_information_theory_and_proper_scoring_rules/))
- *Scope.* Entropy, KL divergence, mutual information; strictly proper scoring rules (log, Brier, CRPS, energy, interval score) and their entropy/divergence form; probability integral transform and the definition of calibration; the total = aleatoric + epistemic entropy decomposition and its limits.
- *Read.* Gneiting & Raftery, *Strictly proper scoring rules, prediction, and estimation* (JASA 2007); Gneiting, Balabdaoui & Raftery, *Probabilistic forecasts, calibration and sharpness* (JRSS-B 2007); Wimmer et al. (arXiv:2209.03302).

**1.12 — Decision theory and risk** ([folder](semester1/1.12_decision_theory_and_risk/))
- *Scope.* Loss functions and Bayes risk; Bayes versus minimax; value of information; coherent risk measures and CVaR; the Markov-decision-process framing of sequential choices.
- *Read.* Berger, *Statistical Decision Theory and Bayesian Analysis*, ch. 1–2 and 4; Kochenderfer, Wheeler & Wray, *Algorithms for Decision Making*, ch. 6–7; Rockafellar & Uryasev, *Optimization of conditional value-at-risk* (J. Risk 2000).

#### Part D — Computation

**1.13 — Monte Carlo, importance sampling, MCMC** ([folder](semester1/1.13_monte_carlo_importance_sampling_mcmc/))
- *Scope.* Monte Carlo error; importance sampling and effective sample size; detailed balance, Metropolis–Hastings, Gibbs; Hamiltonian Monte Carlo and NUTS; diagnostics (R-hat, effective sample size, divergences).
- *Own data.* The Week 1.10 hierarchical calibration model sampled with NUTS.
- *Read.* Betancourt, *A conceptual introduction to Hamiltonian Monte Carlo* (arXiv:1701.02434); Murphy, *PML: Advanced Topics*, ch. 11–12.

**1.14 — Variational inference and the Laplace approximation** ([folder](semester1/1.14_variational_inference_and_the_laplace_approximation/))
- *Scope.* ELBO, mean-field, reparameterisation gradients, why variational inference underestimates variance, flexible families, the Laplace approximation and its link to the Fisher and Gauss–Newton matrices.
- *Own data.* The same hierarchical model by variational inference; compare its variances with NUTS.
- *Read.* Blei, Kucukelbir & McAuliffe, *Variational inference: a review for statisticians* (arXiv:1601.00670); Krause & Hübotter, *Probabilistic Artificial Intelligence* (arXiv:2502.05244), ch. 5.


---

## Semester 2 — Models, simulators, guaranteed prediction

| Wk | Topic | Theory: derive by hand | Practice: build in the lab | Practice types | T h | P h |
|---|---|---|---|---|---|---|
| | **Part E — Gaussian processes and spatial statistics** | | | | | |
| 2.1 ◆ | Gaussian processes I | GP posterior from the joint Gaussian; the link between GP regression, kriging and Kalman smoothing | GP from scratch, then GPyTorch; GP emulator of a toy radiative-transfer function with validated predictive intervals **+ own data** | P1 P2 P3 | 5 | 5 |
| 2.2 ◆ | Gaussian processes II and spatial statistics | Variance of a plot mean under correlated errors, Var = n⁻² Σ Σ C_ij, and the floor set by a common error | Aggregate per-pixel uncertainty to plot level, naive versus correct **+ own data** | P1 P2 P3 | 5 | 5 |
| | **Part F — Models and simulators** | | | | | |
| 2.3 | Forward UQ and global sensitivity analysis (sprint) | ANOVA (Hoeffding–Sobol) decomposition and the first-order and total indices | Sobol analysis of the retrieval with SALib, directly and through the GP emulator; rank the budget terms **+ own data** | P2 P3 | 4.5 | 5.5 |
| 2.4 ◆ | Bayesian inverse problems and optimal estimation | Rodgers' retrieval error decomposition into smoothing, measurement and model-parameter error | Optimal-estimation retrieval with full posterior covariance; compare with HMC on the non-linear version **+ own data** | P1 P3 | 4.5 | 5.5 |
| 2.5 | Filtering, smoothing, sequential Monte Carlo (sprint on Kalman) | The Kalman filter as recursive Bayesian linear regression | Kalman and particle filter from scratch, then `dynamax` **+ own data** | P1 P2 P3 | 4.5 | 5.5 |
| 2.6 ◆ | Model discrepancy and simulation-based inference | Uniformity of rank statistics under a correct posterior (the basis of simulation-based calibration) | Neural posterior estimation with `sbi`; run simulation-based calibration; perturb the simulator to show misspecification silently breaking the posterior **+ own data** | P2 P3 | 4.5 | 5.5 |
| 2.7 | Generalised Bayes, misspecification, PAC-Bayes | The Gibbs posterior as the minimiser of a variational problem (Donsker–Varadhan) | Tempered posterior on a deliberately wrong atmosphere model; coverage as a function of temperature | P1 | 4.5 | 5.5 |
| 2.C | *Consolidation and gate* | Catch-up, drills, written gate and oral on Parts C–F. | | R | 10 (review) | 0 |
| | **Part G — Predictive UQ with guarantees** | | | | | |
| 2.8 ◆ | Calibration I | Bias of the binned ECE estimator; temperature scaling as a one-parameter maximum-likelihood problem | Calibrate a classifier and a regressor; show ECE moving with the binning; build the evaluation module reused for the rest of the course | P1 P2 | 4.5 | 5.5 |
| 2.9 | Calibration II: tests, multicalibration, decision calibration | Convergence of the boosting-style multicalibration algorithm by a potential argument | Multicalibrate a retrieval across crop, illumination and view-angle groups | P1 | 4.5 | 5.5 |
| 2.10 ◆ | Distributional regression | The minimiser of the pinball loss is the conditional quantile | Five predictive-interval methods on one tabular EO regression with a spatially blocked split | P1 P2 | 4.5 | 5.5 |
| 2.11 ◆ | Conformal prediction I | Split-conformal marginal coverage, including the upper bound | Split conformal and CQR from scratch, then MAPIE or TorchCP; coverage over repeated calibration draws is a Beta distribution, not a point | P1 P2 | 4.5 | 5.5 |
| 2.12 ◆ | Conformal prediction II: conditional coverage, shift, online | Coverage under weighted exchangeability | Calibrate on one flight, test on another; repair with weighting; adaptive conformal on a time series **+ own data** | P1 P3 | 4.5 | 5.5 |
| 2.13 | Conformal prediction III: dependence, risk control, predictive distributions | The conformal risk-control guarantee for a monotone loss | Break exchangeability with spatially autocorrelated data and repair it by blocking; conformal predictive CDF scored by CRPS; prediction-powered estimate of a field mean | P1 P2 | 4.5 | 5.5 |
| 2.14 ◆ | Validation with imperfect references | Triple-collocation error variances from the three covariances; attenuation bias of ordinary least squares | Synthetic three-system collocation; recover each system's error variance **+ own data** | P1 P3 | 4.5 | 5.5 |
| 2.P | *Project 2 (two weeks): the retrieval budget, three ways* | | GUM/Monte Carlo, Bayesian and conformal intervals for the retrieval, each with a statement of what it guarantees, validated against the references. | P5 | 2 | 18 |

### Week by week

#### Part E — Gaussian processes and spatial statistics

**2.1 — Gaussian processes I** ([folder](semester2/2.01_gaussian_processes_i/))
- *Scope.* Weight-space and function-space views; kernels and reproducing-kernel Hilbert spaces; exact GP regression; marginal-likelihood learning of hyperparameters.
- *Own data.* Parametric vignetting model plus a GP on the smooth residual. Pixel-level non-uniformity is white and is left per pixel.
- *Read.* Rasmussen & Williams, *Gaussian Processes for Machine Learning*, ch. 2, 4, 5; Camps-Valls et al., *A survey on Gaussian processes for Earth-observation data analysis* (IEEE GRSM 2016).
- *Watch.* Hennig PML lectures on GPs; Gaussian Process Summer School; Distill, *A visual exploration of Gaussian processes*.

**2.2 — Gaussian processes II and spatial statistics** ([folder](semester2/2.02_gaussian_processes_ii_and_spatial_statistics/))
- *Scope.* Sparse and inducing-point GPs; heteroscedastic and multi-output GPs; variograms and kriging; block support and change of support; the Matérn–SPDE link; effective sample size under correlation.
- *Own data.* Plot-level uncertainty on the orthomosaic from the residual variogram plus the common calibration term.
- *Read.* Wikle, Zammit-Mangion & Cressie, *Spatio-Temporal Statistics with R*; Lindgren, Rue & Lindström (JRSS-B 2011); Wadoux & Heuvelink, *Uncertainty of spatial averages and totals of natural resource maps* (MEE 2023); Hensman, Fusi & Lawrence, *Gaussian processes for big data* (arXiv:1309.6835).

#### Part F — Models and simulators

**2.3 — Forward UQ and global sensitivity analysis (sprint)** ([folder](semester2/2.03_forward_uq_and_global_sensitivity_analysis/))
- *Scope.* Monte Carlo and quasi-Monte Carlo convergence; polynomial chaos; surrogate-based propagation; Sobol indices and total effects; Shapley effects for dependent inputs.
- *Own data.* Sobol analysis with input distributions estimated from the calibration data instead of assumed.
- *Read.* Smith, *Uncertainty Quantification: Theory, Implementation, and Applications* (2nd ed., SIAM 2024), chapters on global sensitivity analysis, uncertainty propagation and spectral surrogates; Saltelli et al., *Global Sensitivity Analysis: The Primer*; Owen, *Sobol' indices and Shapley value* (SIAM/ASA JUQ 2014); Verrelst et al. (Remote Sensing 2016).

**2.4 — Bayesian inverse problems and optimal estimation** ([folder](semester2/2.04_bayesian_inverse_problems_and_optimal_estimation/))
- *Scope.* Ill-posedness; regularisation as a prior; MAP versus posterior; linear-Gaussian optimal estimation (gain, averaging kernel, degrees of freedom for signal); the function-space view.
- *Own data.* Two bands and two unknowns are exactly determined, so the informative terms are the model-parameter error (band depth, spectral shift, path transmittance) and a spatial prior across pixels.
- *Read.* Rodgers, *Inverse Methods for Atmospheric Sounding*, ch. 2–5; Stuart, *Inverse problems: a Bayesian perspective* (Acta Numerica 2010).

**2.5 — Filtering, smoothing, sequential Monte Carlo (sprint on Kalman)** ([folder](semester2/2.05_filtering_smoothing_sequential_monte_carlo/))
- *Scope.* Kalman filter and RTS smoother; extended and unscented filters; ensemble Kalman filter; particle filters and weight degeneracy.
- *Own data.* Track drifting illumination and dark level through a flight.
- *Read.* Särkkä & Svensson, *Bayesian Filtering and Smoothing* (2nd ed.); Chopin & Papaspiliopoulos, *An Introduction to Sequential Monte Carlo*; Evensen, Vossepoel & van Leeuwen, *Data Assimilation Fundamentals*.

**2.6 — Model discrepancy and simulation-based inference** ([folder](semester2/2.06_model_discrepancy_and_simulation_based_inference/))
- *Scope.* Kennedy–O'Hagan calibration and the identifiability of discrepancy; ABC; neural posterior, likelihood and ratio estimation; amortisation; simulation-based calibration and coverage tests; the sim-to-real gap as a UQ problem.
- *Own data.* Discrepancy between simulator and flight, anchored on the reference targets.
- *Read.* Kennedy & O'Hagan (JRSS-B 2001); Cranmer, Brehmer & Louppe (arXiv:1911.01429); Talts et al. (arXiv:1804.06788).

**2.7 — Generalised Bayes, misspecification, PAC-Bayes** ([folder](semester2/2.07_generalised_bayes_misspecification_pac_bayes/))
- *Scope.* Gibbs posteriors and power likelihoods; choosing the learning rate; robustness to a wrong model; PAC-Bayes bounds as a frequentist guarantee for a posterior.
- *Read.* Knoblauch, Jewson & Damoulas, *An optimization-centric view on Bayes' rule* (arXiv:1904.02063); Alquier, *User-friendly introduction to PAC-Bayes bounds* (arXiv:2110.11216); Bissiri, Holmes & Walker (arXiv:1306.6430).

#### Part G — Predictive UQ with guarantees

**2.8 — Calibration I** ([folder](semester2/2.08_calibration_i/))
- *Scope.* Calibration for classification and regression; reliability diagrams; ECE and the bias of its estimator; sharpness; temperature scaling and isotonic recalibration; spread–skill and rank histograms.
- *Read.* Guo et al. (arXiv:1706.04599); Kuleshov, Fenner & Ermon (arXiv:1807.00263); Nixon et al. (arXiv:1904.01685).

**2.9 — Calibration II: tests, multicalibration, decision calibration** ([folder](semester2/2.09_calibration_ii_tests_multicalibration_decision_calibration/))
- *Scope.* Statistical tests of calibration; stable reliability diagrams; calibration across overlapping groups; calibration that is sufficient for a class of decisions.
- *Read.* Hébert-Johnson et al., *Calibration for the (computationally-identifiable) masses* (arXiv:1711.08513); Roth, *Uncertain: Modern Topics in Uncertainty Estimation* (lecture notes); Zhao et al., *Calibrating predictions to decisions* (arXiv:2107.05719); Dimitriadis, Gneiting & Jordan (PNAS 2021).

**2.10 — Distributional regression** ([folder](semester2/2.10_distributional_regression/))
- *Scope.* Quantile regression and the pinball loss; heteroscedastic Gaussian likelihoods; mixture density networks; quantile forests and NGBoost; spatial cross-validation and the area of applicability.
- *Read.* Koenker, *Quantile Regression*, ch. 1–2; Roberts et al. (Ecography 2017); Meyer & Pebesma (MEE 2021).

**2.11 — Conformal prediction I** ([folder](semester2/2.11_conformal_prediction_i/))
- *Scope.* Exchangeability; full and split conformal; the quantile lemma; conformalised quantile regression; adaptive prediction sets.
- *Read.* Angelopoulos & Bates (arXiv:2107.07511); Angelopoulos, Barber & Bates, *Theoretical Foundations of Conformal Prediction* (arXiv:2411.11824), ch. 1–3; Romano, Patterson & Candès (arXiv:1905.03222).
- *Watch.* Angelopoulos & Bates video tutorial; R. Tibshirani, *Advanced Topics in Statistical Learning* notes.

**2.12 — Conformal prediction II: conditional coverage, shift, online** ([folder](semester2/2.12_conformal_prediction_ii_conditional_coverage_shift/))
- *Scope.* Impossibility of distribution-free conditional coverage; Mondrian and group-conditional coverage; weighted conformal under covariate shift; adaptive conformal inference for streams.
- *Own data.* Shift between flights and crops, using injected synthetic fluorescence as labelled test data.
- *Read.* *Theoretical Foundations of Conformal Prediction*, ch. 4 onward; Tibshirani et al. (arXiv:1904.06019); Barber et al. (arXiv:2202.13415); Gibbs & Candès (arXiv:2106.00170).

**2.13 — Conformal prediction III: dependence, risk control, predictive distributions** ([folder](semester2/2.13_conformal_prediction_iii_dependence_risk_control/))
- *Scope.* Spatial and temporal dependence and blocking; conformal risk control and learn-then-test; conformal predictive distributions; prediction-powered inference for means and areas.
- *Read.* Angelopoulos et al., *Conformal risk control* (arXiv:2208.02814); Vovk et al., *Nonparametric predictive distributions based on conformal prediction* (PMLR 60, 2017); Mao, Martin & Reich (arXiv:2006.15640); Angelopoulos et al., *Prediction-powered inference* (arXiv:2301.09633); Olofsson et al. (RSE 2014); Singh et al. (Sci. Rep. 2024).

**2.14 — Validation with imperfect references** ([folder](semester2/2.14_validation_with_imperfect_references/))
- *Scope.* Compatibility scores (ζ, E_n); errors-in-variables regression (Deming, York); triple collocation and its assumptions; representativeness and footprint mismatch; honest effective sample size.
- *Own data.* LED dose–response by York regression including the LED radiance uncertainty; ζ histogram on LED and zero-fluorescence targets. The LED is a reference with its own uncertainty, and the effective sample size is panels × levels × overpasses, not pixels.
- *Read.* Loew et al., *Validation practices for satellite-based Earth observation data across communities* (Rev. Geophys. 2017); Stoffelen (JGR 1998); Gruber et al. (JAG 2016); York et al. (Am. J. Phys. 2004).


---

## Semester 3 — Deep-learning UQ, generative and scientific ML

| Wk | Topic | Theory: derive by hand | Practice: build in the lab | Practice types | T h | P h |
|---|---|---|---|---|---|---|
| | **Part H — Uncertainty in deep learning** | | | | | |
| 3.1 ◆ | Overconfidence and aleatoric modelling | Gradient of the Gaussian NLL and of β-NLL, showing why high-variance points are under-trained | Mean–variance network on the case study; reproduce the NLL failure and fix it **+ own data** | P1 P2 P3 | 3.5 | 6.5 |
| 3.2 ◆ | Errors-in-variables and data-centric uncertainty | Attenuation in linear regression; first-order propagation of input covariance through a network Jacobian | Feed the Semester 1 budget into a network by Jacobian propagation and by sampling; detect planted label noise **+ own data** | P1 P3 | 3.5 | 6.5 |
| 3.3 ◆ | Bayesian neural networks | Reparameterised ELBO gradient of Bayes by Backprop | Bayes by Backprop, MC dropout and SGLD on 1-D regression against an HMC reference posterior | P1 P4 | 3.5 | 6.5 |
| 3.4 | Function-space view: NNGP, NTK, linearised Laplace | GLM predictive distribution from the Gauss–Newton matrix | Linearised versus sampled Laplace on 1-D regression; NTK-GP against a deep ensemble | P1 P2 | 3.5 | 6.5 |
| 3.5 ◆ | Ensembles, SWAG and Laplace in practice | Ambiguity (variance) decomposition of ensemble error | Ensemble versus SWAG versus last-layer Laplace on an EO task in TorchGeo, scored with the evaluation module | P2 P4 | 3.5 | 6.5 |
| 3.6 ◆ | Single-pass methods | Student-t predictive of the normal-inverse-gamma evidential model and its variance terms | Evidential regression versus SNGP versus a small ensemble: cost, calibration, out-of-distribution behaviour | P2 P4 | 3.5 | 6.5 |
| 3.7 ◆ | Distribution shift, OOD detection, selective prediction | Chow's rule: the optimal reject option under a cost of abstaining | Train on one region or season, test on another; compare how each method degrades; risk–coverage curves **+ own data** | P2 P3 | 3.5 | 6.5 |
| 3.8 | The critique: disentanglement, credal sets, imprecise probability | Model bias inflates the estimated aleatoric term and deflates the epistemic one | Credal-set width against ensemble disagreement under shift | P1 P4 | 3.5 | 6.5 |
| 3.9 ◆ | Dense prediction, geometric vision, co-registration | Misregistration error δF ≈ ∇L_in · δx / (1 − d); covariance of a triangulated point from disparity noise | Pixel-wise UQ with Lightning-UQ-Box on an EO regression task **+ own data** | P2 P3 | 3.5 | 6.5 |
| 3.C | *Consolidation and gate* | Catch-up, drills, written gate and oral on Parts G–H. | | R | 10 (review) | 0 |
| | **Part I — Generative and scientific ML** | | | | | |
| 3.10 | Generative density models | Denoising score matching equals score matching up to a constant | 2-D flow-matching model trained from scratch; checked by simulation-based calibration | P1 | 4 | 6 |
| 3.11 ◆ | Generative models as posterior samplers | Tweedie's formula and the likelihood-guidance approximation in diffusion posterior sampling | Conditional diffusion model as a posterior sampler for the retrieval, checked against the HMC posterior | P2 P4 | 4 | 6 |
| 3.12 ◆ | Scientific ML, emulators, hybrid inversion | Optimal estimation with the emulator covariance added to the measurement covariance | Hybrid inversion through an emulator with its uncertainty propagated into the retrieval | P2 | 4 | 6 |
| 3.13 ◆ | Active learning, Bayesian optimisation, experimental design | BALD as a mutual information, in both of its forms | Active learning of the radiative-transfer emulator: random versus BALD versus variance-based acquisition | P1 P2 | 4 | 6 |
| 3.14 | Martingale posteriors and prior-fitted networks | Predictive resampling with the empirical predictive recovers the Bayesian bootstrap | TabPFN intervals against a GP and conformal on a small tabular EO regression | P2 | 4 | 6 |
| 3.P | *Project 3 (two weeks): a learned retrieval under shift* | | A learned retrieval with the measurement budget propagated in, calibrated uncertainty, and an evaluation under flight-to-flight shift using injected signal. | P5 | 2 | 18 |

### Week by week

#### Part H — Uncertainty in deep learning

**3.1 — Overconfidence and aleatoric modelling** ([folder](semester3/3.01_overconfidence_and_aleatoric_modelling/))
- *Scope.* Softmax is not a probability of correctness; miscalibration of modern networks; heteroscedastic heads; pathologies of Gaussian NLL training; the predictive decomposition of Kendall & Gal.
- *Own data.* Crops carry no per-pixel truth, so labelled tests come from injecting known synthetic fluorescence into real frames.
- *Read.* Kendall & Gal (arXiv:1703.04977); Seitzer et al. (arXiv:2203.09168); Minderer et al. (arXiv:2106.07998); Gawlikowski et al. (arXiv:2107.03342).

**3.2 — Errors-in-variables and data-centric uncertainty** ([folder](semester3/3.02_errors_in_variables_and_data_centric/))
- *Scope.* Input noise in learned models and attenuation; propagating a measurement budget into a network; label noise; annotator disagreement; missing data.
- *Own data.* The real instrument budget as the input covariance.
- *Read.* McHutchon & Rasmussen, *Gaussian process training with input noise* (NeurIPS 2011); Northcutt, Jiang & Chuang, *Confident learning* (arXiv:1911.00068); Kondylatos et al. (arXiv:2504.03478).

**3.3 — Bayesian neural networks** ([folder](semester3/3.03_bayesian_neural_networks/))
- *Scope.* Priors in weight space; Bayes by Backprop; MC dropout as approximate inference and the objections to it; stochastic-gradient MCMC; the cold-posterior effect.
- *Read.* Blundell et al. (arXiv:1505.05424); Gal & Ghahramani (arXiv:1506.02142); Gal, *Uncertainty in Deep Learning* (thesis 2016); Izmailov et al. (arXiv:2104.14421); Wenzel et al. (arXiv:2002.02405).
- *Watch.* Gal, *Uncertainty in Deep Learning* (Oxford) course page; Wilson, ICML 2020 tutorial.

**3.4 — Function-space view: NNGP, NTK, linearised Laplace** ([folder](semester3/3.04_function_space_view_nngp_ntk_linearised/))
- *Scope.* Infinite-width limits; the neural tangent kernel; the linearised (GLM) predictive; ensembles as approximate samples from a GP posterior.
- *Read.* Immer, Korzepa & Bauer, *Improving predictions of Bayesian neural nets via local linearization* (arXiv:2008.08400); Jacot, Gabriel & Hongler (arXiv:1806.07572); Lee et al. (arXiv:1711.00165); He, Lakshminarayanan & Teh (arXiv:2007.05864).

**3.5 — Ensembles, SWAG and Laplace in practice** ([folder](semester3/3.05_ensembles_swag_and_laplace_in_practice/))
- *Scope.* Deep ensembles as multi-modal model averaging; loss-landscape geometry; SWA-Gaussian; last-layer and Kronecker-factored Laplace; efficient ensembles.
- *Read.* Lakshminarayanan, Pritzel & Blundell (arXiv:1612.01474); Wilson & Izmailov (arXiv:2002.08791); Fort, Hu & Lakshminarayanan (arXiv:1912.02757); Maddox et al. (arXiv:1902.02476); Daxberger et al. (arXiv:2106.14806).

**3.6 — Single-pass methods** ([folder](semester3/3.06_single_pass_methods/))
- *Scope.* Evidential deep learning and prior networks, and why their epistemic estimates are contested; distance-aware models (DUQ, SNGP, DUE); direct epistemic prediction; epistemic neural networks.
- *Read.* Sensoy, Kaplan & Kandemir (arXiv:1806.01768); Amini et al. (arXiv:1910.02600); Liu et al. (arXiv:2006.10108); van Amersfoort et al. (arXiv:2003.02037); Lahlou et al. (arXiv:2102.08501); Osband et al. (arXiv:2107.08924).
- *Watch.* Amini, MIT 6.S191 lecture on evidential deep learning.

**3.7 — Distribution shift, OOD detection, selective prediction** ([folder](semester3/3.07_distribution_shift_ood_detection_selective_prediction/))
- *Scope.* Covariate, label and concept shift; out-of-distribution scores; selective prediction and risk–coverage curves; runtime monitoring.
- *Own data.* Train on one flight or crop and test on another.
- *Read.* Ovadia et al. (arXiv:1906.02530); Hendrycks & Gimpel (arXiv:1610.02136); Koh et al. (arXiv:2012.07421); Geifman & El-Yaniv (arXiv:1705.08500).
- *Watch.* NeurIPS 2020 tutorial (Tran, Lakshminarayanan, Snoek).

**3.8 — The critique: disentanglement, credal sets, imprecise probability** ([folder](semester3/3.08_the_critique_disentanglement_credal_sets_imprecise/))
- *Scope.* What second-order distributions can and cannot represent; whether aleatoric and epistemic can be separated; credal sets, Dempster–Shafer and possibility theory as alternatives.
- *Read.* Jiménez, Jürgens & Waegeman (ICML 2026, arXiv:2505.23506); Mucsányi, Kirchhof & Oh (arXiv:2402.19460); Sale, Caprio & Hüllermeier (arXiv:2306.09586); Caprio et al., *Credal Bayesian deep learning* (arXiv:2302.09656).
- *Watch.* Hüllermeier, *Uncertainty in Machine Learning* tutorials.

**3.9 — Dense prediction, geometric vision, co-registration** ([folder](semester3/3.09_dense_prediction_geometric_vision_co_registration/))
- *Scope.* Pixel-wise regression and segmentation uncertainty; spatially correlated errors; probabilistic U-Net; covariance propagation in stereo and bundle adjustment; inter-band misregistration.
- *Own data.* Inter-band registration covariance from feature matches; retrieval per frame against retrieval on the stitched orthomosaic, since blending mixes view angles and therefore filter wavelengths.
- *Read.* Lehmann et al., *Lightning UQ Box: uncertainty quantification for neural networks* (JMLR 2025, arXiv:2410.03390); Kohl et al. (arXiv:1806.05034); Gou et al. (arXiv:2412.17506); Landgraf, Hinz & Ulrich (ISPRS Annals 2026); Förstner & Wrobel, *Photogrammetric Computer Vision*, ch. 2–4; James, Robson & Smith (ESPL 2017).
- *Watch.* Stachniss, *Photogrammetry I & II* lectures.

#### Part I — Generative and scientific ML

**3.10 — Generative density models** ([folder](semester3/3.10_generative_density_models/))
- *Scope.* Change of variables and normalising flows; score matching; forward and reverse SDEs; the probability-flow ODE; flow matching.
- *Read.* Song et al., *Score-based generative modeling through SDEs* (arXiv:2011.13456); Lipman et al., *Flow matching for generative modeling* (arXiv:2210.02747); Holderrieth & Erives, *Introduction to flow matching and diffusion models* (arXiv:2506.02070); Papamakarios et al. (arXiv:1912.02762).
- *Watch.* MIT course on flow matching and diffusion models.

**3.11 — Generative models as posterior samplers** ([folder](semester3/3.11_generative_models_as_posterior_samplers/))
- *Scope.* Conditional diffusion and flow models for inverse problems; likelihood guidance; sample-based ensembles; evaluating sample-based forecasts.
- *Read.* Chung et al. (arXiv:2209.14687); Daras et al., *A survey on diffusion models for inverse problems* (arXiv:2410.00083); Price et al., GenCast (Nature 2024, arXiv:2312.15796).

**3.12 — Scientific ML, emulators, hybrid inversion** ([folder](semester3/3.12_scientific_ml_emulators_hybrid_inversion/))
- *Scope.* UQ for physics-informed networks and neural operators; emulator error as a budget term; retrievals trained on simulations and the sim-to-real gap.
- *Read.* Psaros et al. (arXiv:2201.07766); Yang, Meng & Karniadakis (arXiv:2003.06097); Verrelst et al. (Remote Sensing 2016).

**3.13 — Active learning, Bayesian optimisation, experimental design** ([folder](semester3/3.13_active_learning_bayesian_optimisation_experimental_design/))
- *Scope.* Acquisition functions; BALD; Bayesian optimisation; expected information gain and Bayesian experimental design.
- *Read.* Gal, Islam & Ghahramani (arXiv:1703.02910); Houlsby et al. (arXiv:1112.5745); Rainforth et al. (arXiv:2302.14545); Garnett, *Bayesian Optimization*; Krause & Hübotter (arXiv:2502.05244), Part II.

**3.14 — Martingale posteriors and prior-fitted networks** ([folder](semester3/3.14_martingale_posteriors_and_prior_fitted_networks/))
- *Scope.* Bayesian inference from predictive distributions alone; in-context learning as approximate Bayesian prediction; tabular foundation models.
- *Read.* Fong, Holmes & Walker, *Martingale posterior distributions* (arXiv:2103.15671); Müller et al. (arXiv:2112.10510); Hollmann et al. (Nature 2025).


---

## Semester 4 — Explainability and foundation models

| Wk | Topic | Theory: derive by hand | Practice: build in the lab | Practice types | T h | P h |
|---|---|---|---|---|---|---|
| | **Part J — Explainability** | | | | | |
| 4.1 ◆ | Interpretability foundations and Shapley values | Uniqueness of the Shapley value; the relation between the total Sobol index and the Shapley effect | Explainable boosting machine versus gradient boosting plus SHAP on the Semester 2 regression, compared with its Sobol indices | P1 P2 | 3.5 | 6.5 |
| 4.2 ◆ | Attribution for deep networks | Completeness of integrated gradients | Captum attributions on the Semester 3 EO model **+ own data** | P2 P3 | 3.5 | 6.5 |
| 4.3 ◆ | Evaluating and breaking explanations | Baseline dependence of integrated gradients; sketch of the impossibility theorem for complete and linear attributions | Quantus with three baselines on a ResNet and a ViT; bootstrap the stability of the method ranking; build a model that fools SHAP | P2 P4 | 3.5 | 6.5 |
| 4.4 | Concept-based and interpretable-by-design models | The TCAV directional derivative and its significance test | Concept bottleneck with spectral indices and land-cover concepts; intervention curve and a leakage test | P1 P2 | 3.5 | 6.5 |
| 4.5 | Training-data attribution | Influence function of an M-estimator by the implicit-function theorem, and its identity with the infinitesimal jackknife; exact leave-one-out for ridge regression | TRAK with `dattri` on an EO classifier, scored against retrained subsets; find planted label noise | P2 P4 | 3.5 | 6.5 |
| 4.6 ◆ | Mechanistic interpretability I: interventions | Interference term in the toy model of superposition | ARENA sections on probing and patching with TransformerLens | P2 P4 | 3.5 | 6.5 |
| 4.7 | Mechanistic interpretability II: dictionaries under test | The L1 sparse autoencoder as MAP estimation under a Laplace prior, and the shrinkage bias that follows | Sparse autoencoder on a small model or on EO embeddings, always with a frozen-random-decoder control | P2 P4 | 3.5 | 6.5 |
| 4.8 | Causal and counterfactual explanation | Non-identifiability of non-linear ICA (the Darmois construction) | Counterfactuals on the Semester 2 regression, with and without a causal graph | P1 P2 | 3.5 | 6.5 |
| 4.9 ◆ | Uncertainty × explainability | Variance of the KernelSHAP estimator; uncertainty attribution as a covariance of first-order attributions | Uncertainty attribution on the case study: which inputs drive the predicted variance, checked against the Sobol analysis **+ own data** | P1 P3 | 3.5 | 6.5 |
| 4.C | *Consolidation and gate* | Catch-up, drills, written gate and oral on Parts I–J. | | R | 10 (review) | 0 |
| | **Part K — Foundation models, evaluation, standards** | | | | | |
| 4.10 ◆ | LLM uncertainty I: confidence estimation and its evaluation | Semantic entropy as the entropy of a pushforward, hence bounded by predictive entropy; bias of its Monte Carlo estimator | LM-Polygraph on a small open model; re-score under two correctness metrics and a length baseline, with bootstrap intervals | P2 P4 | 3.5 | 6.5 |
| 4.11 | LLM uncertainty II: guarantees, abstention, agents | The conformal-factuality guarantee from the nested-set argument of Week 2.13 | Claim-level conformal filter with a small entailment verifier; show the coverage loss under a shifted calibration set | P1 P2 | 3.5 | 6.5 |
| 4.12 ◆ | Reliable geospatial and vision foundation models | Last-layer Laplace on frozen embeddings as Bayesian linear regression | Frozen geospatial-foundation-model embeddings with last-layer Laplace and conformal; reliability diagrams by region | P2 P4 | 3.5 | 6.5 |
| 4.13 | Evaluation uncertainty | Variance of a paired difference under clustering | Put error bars on every comparison table produced in Semesters 3 and 4 | P1 | 3.5 | 6.5 |
| 4.14 ◆ | Decisions, communication, standards, regulation | Optimal abstention threshold under an explicit cost model | Uncertainty datasheet for the capstone product, encoded with `obsarray` and mapped to the AI Act articles on transparency and accuracy **+ own data** | P3 | 4 | 6 |
| 4.P | *Capstone (two weeks)* | | End-to-end UQ of a learned EO pipeline on your own flights: measurement uncertainty in, model uncertainty added, validated intervals out, an explanation of what drives the uncertainty, and the datasheet. Scoped as a paper or thesis chapter. | P5 | 2 | 18 |

### Week by week

#### Part J — Explainability

**4.1 — Interpretability foundations and Shapley values** ([folder](semester4/4.01_interpretability_foundations_and_shapley_values/))
- *Scope.* What an explanation is and for whom; interpretable-by-design models versus post-hoc explanation; partial dependence and ALE; permutation importance; Shapley values from the axioms; SHAP estimators and the off-manifold problem.
- *Read.* Molnar, *Interpretable Machine Learning*; Lundberg & Lee (arXiv:1705.07874); Ribeiro, Singh & Guestrin (arXiv:1602.04938); Rudin (arXiv:1811.10154); Doshi-Velez & Kim (arXiv:1702.08608); Lipton (arXiv:1606.03490).
- *Watch.* NeurIPS 2025 tutorial on explainable AI (Zhang, Lakkaraju, Adebayo); Lakkaraju's Harvard course slides (2023, no videos).

**4.2 — Attribution for deep networks** ([folder](semester4/4.02_attribution_for_deep_networks/))
- *Scope.* Gradients, integrated gradients and their axioms, LRP, Grad-CAM; attribution for regression and dense outputs; vision transformers.
- *Own data.* Attribution on real frames.
- *Read.* Sundararajan, Taly & Yan (arXiv:1703.01365); Samek et al. (arXiv:2003.07631); Selvaraju et al. (arXiv:1610.02391); Höhl et al., *Opening the black box: a systematic review on explainable AI in remote sensing* (IEEE GRSM, arXiv:2402.13791).

**4.3 — Evaluating and breaking explanations** ([folder](semester4/4.03_evaluating_and_breaking_explanations/))
- *Scope.* Removal-based unification of attribution methods; baseline and off-manifold effects; impossibility results; adversarial manipulation; disagreement between evaluation metrics.
- *Read.* Adebayo et al. (arXiv:1810.03292); Covert, Lundberg & Lee, *Explaining by removing* (arXiv:2011.14878); Bilodeau et al., *Impossibility theorems for feature attribution* (arXiv:2212.11870); Slack et al., *Fooling LIME and SHAP* (arXiv:1911.02508); Klotz, Burgert & Demir (arXiv:2507.05916); Hedström et al., *Quantus* (arXiv:2202.06861).
- *Watch.* CVPR 2026 tutorial on principled interpretability in vision.

**4.4 — Concept-based and interpretable-by-design models** ([folder](semester4/4.04_concept_based_and_interpretable_by_design/))
- *Scope.* Concept activation vectors; concept bottleneck models, interventions and leakage; prototype networks.
- *Read.* Kim et al. (arXiv:1711.11279); Koh et al., *Concept bottleneck models* (arXiv:2007.04612); Rudin (arXiv:1811.10154).

**4.5 — Training-data attribution** ([folder](semester4/4.05_training_data_attribution/))
- *Scope.* Influence functions; TracIn; datamodels and TRAK; the linear datamodelling score; metagradient methods.
- *Read.* Koh & Liang (arXiv:1703.04730); Park et al., *TRAK* (arXiv:2303.14186); Ilyas et al., *MAGIC* (arXiv:2504.16430).
- *Watch.* Cambridge L193 *Explainable AI* slides.

**4.6 — Mechanistic interpretability I: interventions** ([folder](semester4/4.06_mechanistic_interpretability_i_interventions/))
- *Scope.* Features and superposition; activation patching and causal interventions; probing and linear representations; steering; causal abstraction as the formal frame.
- *Read.* Elhage et al. (arXiv:2209.10652); Geiger et al., *Causal abstraction* (JMLR 2025, arXiv:2301.04709); Sharkey et al. (arXiv:2501.16496).
- *Watch.* ARENA curriculum; Bau, *Neural Mechanics* (Northeastern).

**4.7 — Mechanistic interpretability II: dictionaries under test** ([folder](semester4/4.07_mechanistic_interpretability_ii_dictionaries_under_test/))
- *Scope.* Sparse autoencoders as sparse coding; transcoders; attribution graphs; benchmarks; the 2026 evidence that random and simple baselines often match trained dictionaries.
- *Read.* Bricken et al., *Towards monosemanticity* (2023); Ameisen et al., *Circuit tracing* (2025); Mueller et al., *MIB* (arXiv:2504.13151); Karvonen et al., *SAEBench* (arXiv:2503.09532); Korznikov et al. (arXiv:2602.14111); Wu et al., *AxBench* (arXiv:2501.17148); Benson, Yang & Reichstein (arXiv:2611.11398).

**4.8 — Causal and counterfactual explanation** ([folder](semester4/4.08_causal_and_counterfactual_explanation/))
- *Scope.* Structural causal models; counterfactual explanation and recourse; identifiability in causal representation learning; why attribution is not causation.
- *Read.* Wachter, Mittelstadt & Russell (arXiv:1711.00399); Karimi, Schölkopf & Valera (arXiv:2002.06278); Schölkopf et al., *Toward causal representation learning* (arXiv:2102.11107); Pearl, Glymour & Jewell, *Causal Inference in Statistics: A Primer*.

**4.9 — Uncertainty × explainability** ([folder](semester4/4.09_uncertainty_explainability/))
- *Scope.* Uncertainty of explanations (sampling variance, Bayesian and conformal treatments) and explanations of uncertainty (which inputs drive predictive variance); disagreement between uncertainty-attribution metrics.
- *Own data.* Uncertainty attribution on real frames.
- *Read.* Slack et al. (arXiv:2008.05030); Antorán et al. (arXiv:2006.06848); Watson et al. (arXiv:2306.05724); Bley et al. (arXiv:2401.17441); Löfström et al. (arXiv:2603.26838); Schiller et al. (arXiv:2603.24524); Iversen et al. (arXiv:2312.07252).

#### Part K — Foundation models, evaluation, standards

**4.10 — LLM uncertainty I: confidence estimation and its evaluation** ([folder](semester4/4.10_llm_uncertainty_i_confidence_estimation_and/))
- *Scope.* Token-level, sampling-based, verbalised and probe-based confidence; semantic entropy; sensitivity of results to the correctness metric; overconfidence of reasoning models.
- *Read.* Kuhn, Gal & Farquhar (arXiv:2302.09664); Farquhar et al. (Nature 2024); Shorinwa et al. (ACM CSUR 2025, arXiv:2412.05563); Janiak et al. (arXiv:2508.08285); Mei et al. (arXiv:2506.18183).
- *Watch.* ACL 2025 tutorial on uncertainty quantification for LLMs.

**4.11 — LLM uncertainty II: guarantees, abstention, agents** ([folder](semester4/4.11_llm_uncertainty_ii_guarantees_abstention_agents/))
- *Scope.* Conformal factuality; risk control for generation; selective generation; uncertainty over multi-step agent trajectories; faithfulness of stated reasoning.
- *Read.* Mohri & Hashimoto, *Language models with conformal factuality guarantees* (arXiv:2402.10978); Quach et al. (arXiv:2306.10193); Kirchhof et al. (arXiv:2505.22655); Oh et al. (arXiv:2602.05073); Zhang et al. (arXiv:2601.15690).

**4.12 — Reliable geospatial and vision foundation models** ([folder](semester4/4.12_reliable_geospatial_and_vision_foundation_models/))
- *Scope.* Calibration of pretrained encoders under geographic shift; out-of-distribution detection in embedding space; representation uncertainty; abstention.
- *Read.* Lehmann et al. (arXiv:2608.16614); Kondylatos et al. (arXiv:2503.07082); Gonzalez-Calabuig et al., *SHRUG-FM* (arXiv:2511.10370); Papamarkou et al. (arXiv:2402.00809).

**4.13 — Evaluation uncertainty** ([folder](semester4/4.13_evaluation_uncertainty/))
- *Scope.* Clustered standard errors; paired comparisons; power; multiple comparisons across benchmarks; variance from seeds and data splits.
- *Read.* Miller, *Adding error bars to evals* (arXiv:2411.00640); Bouthillier et al., *Accounting for variance in machine learning benchmarks* (arXiv:2103.03098).

**4.14 — Decisions, communication, standards, regulation** ([folder](semester4/4.14_decisions_communication_standards_regulation/))
- *Scope.* From uncertainty to decisions and abstention; human-centred evaluation; uncertainty reporting for EO products; the EU AI Act's transparency and accuracy obligations and their current timeline; ISO/IEC technical specifications on explainability and uncertainty. Read the legal and standards texts first-hand: dates moved in 2026.
- *Own data.* Datasheet for a real product.
- *Read.* Mittaz, Merchant & Woolliams (Metrologia 2019); EU AI Act, Art. 13 and 15 (EUR-Lex); ISO/IEC TS 6254:2025; He et al. (ACM CSUR, arXiv:2302.13425); Tuia et al. (arXiv:2305.08413).


---

## Block 5 (elective) — Robotics under uncertainty

| Wk | Topic | Theory: derive by hand | Practice: build in the lab | Practice types | T h | P h |
|---|---|---|---|---|---|---|
| | **Part L — Estimate, map, plan, act** | | | | | |
| 5.1 | Estimation on manifolds | First-order covariance of two compounded SE(3) poses through the adjoint | Error-state EKF for simulated IMU and GNSS on a UAV with a NEES check; particle filter on a bimodal case | P1 | 4 | 6 |
| 5.2 | Factor graphs, SLAM, bundle-adjustment covariance | Marginal covariance by the Schur complement | GTSAM block adjustment of a simulated flight; marginals against Monte Carlo **+ own data** | P2 P3 | 4 | 6 |
| 5.3 | Uncertainty-aware perception and mapping | The log-odds occupancy update and the independence assumption behind it | Gaussian-splatting scene with ensemble or Fisher-information uncertainty; sparsification curves on held-out views | P2 P4 | 4 | 6 |
| 5.4 | Active perception and informative path planning | GP posterior variance does not depend on the observed values; the (1 − 1/e) bound for greedy submodular maximisation | UAV planner with altitude-dependent noise and a level-set (stress-area) objective, against a lawnmower pattern at equal flight time | P1 | 4 | 6 |
| 5.5 | POMDPs and belief-space planning | The Bayesian belief update; piecewise-linear convexity of the finite-horizon value function | A light–dark navigation problem and a descend-to-sense-better problem, QMDP against online tree search | P1 P2 | 4 | 6 |
| 5.6 | Stochastic MPC and safety | MPPI weights from the free-energy / KL duality; Gaussian and Cantelli constraint tightening | MPPI quadrotor in MuJoCo with a barrier-function filter; empirical against nominal violation rate | P1 P2 | 4 | 6 |
| 5.7 | Reinforcement learning under uncertainty | The distributional Bellman operator is a contraction in Wasserstein distance | PETS on a small MuJoCo task with a calibration check of the dynamics ensemble; conservative versus model-based offline RL | P2 P4 | 4 | 6 |
| 5.8 | Imitation, generalist policies, sim-to-real | Quadratic-in-horizon compounding error of behaviour cloning, and how DAgger removes it | Pretrained diffusion policy on a pushing task with a conformal failure detector under perturbation; simulator-parameter posterior with `sbi` | P2 P4 | 4 | 6 |
| 5.C | *Consolidation and gate* | Catch-up, drills, written gate and oral on Parts K–L. | | R | 10 (review) | 0 |
| 5.P | *Robotics capstone (two weeks): uncertainty-aware adaptive mapping* | | A simulated UAV plans its flight to delimit a stressed area under a flight-time budget, with altitude-dependent measurement noise, and delivers the map with validated intervals. | P5 | 2 | 18 |

### Week by week

#### Part L — Estimate, map, plan, act

**5.1 — Estimation on manifolds** ([folder](block5/5.01_estimation_on_manifolds/))
- *Scope.* Extended, unscented and particle filters; rotations and poses as Lie groups; error-state filters; consistency tests (NEES, NIS).
- *Read.* Barfoot, *State Estimation for Robotics* (2nd ed.); Solà, Deray & Atchuthan (arXiv:1812.01537); Thrun, Burgard & Fox, *Probabilistic Robotics*.
- *Watch.* Stachniss, *Mobile Sensing and Robotics* lectures.

**5.2 — Factor graphs, SLAM, bundle-adjustment covariance** ([folder](block5/5.02_factor_graphs_slam_bundle_adjustment_covariance/))
- *Scope.* Sparse non-linear least squares; incremental smoothing; gauge freedom; ground control versus direct georeferencing.
- *Own data.* Bundle-adjustment marginals for a real image block.
- *Read.* Dellaert & Kaess, *Factor Graphs for Robot Perception*; Triggs et al., *Bundle adjustment — a modern synthesis*; Carlone et al. (eds.), *SLAM Handbook*.

**5.3 — Uncertainty-aware perception and mapping** ([folder](block5/5.03_uncertainty_aware_perception_and_mapping/))
- *Scope.* Learned depth uncertainty; probabilistic object detection; occupancy and semantic maps; uncertainty in neural scene representations.
- *Read.* Feng et al. (arXiv:2011.10671); Goli et al., *Bayes' Rays* (arXiv:2309.03185); Jiang, Lei & Daniilidis, *FisherRF* (arXiv:2311.17874); Sinha et al. (arXiv:2212.14020).

**5.4 — Active perception and informative path planning** ([folder](block5/5.04_active_perception_and_informative_path_planning/))
- *Scope.* Information-gathering objectives; submodularity; adaptive versus offline design. With a stationary GP and a variance objective, adapting gains nothing, even with a known altitude-dependent noise: it needs noise that depends on the value, hyperparameter learning or a value-dependent objective.
- *Read.* Popović et al. (arXiv:1809.03870); Krause, Singh & Guestrin (JMLR 2008); a recent survey of informative path planning (arXiv:2404.06940).

**5.5 — POMDPs and belief-space planning** ([folder](block5/5.05_pomdps_and_belief_space_planning/))
- *Scope.* Belief as state; value functions over beliefs; online tree search; when sensing is worth its cost.
- *Read.* Kochenderfer, Wheeler & Wray, *Algorithms for Decision Making*, ch. 19–22; Kaelbling, Littman & Cassandra (Artificial Intelligence 1998); Sunberg & Kochenderfer (arXiv:1709.06196).
- *Watch.* Stanford AA228.

**5.6 — Stochastic MPC and safety** ([folder](block5/5.06_stochastic_mpc_and_safety/))
- *Scope.* Sampling-based MPC (MPPI); chance constraints; control barrier functions; learned residual dynamics with uncertainty; conformal safety margins, where the exchangeable unit is the whole trajectory.
- *Read.* Williams et al., *Information theoretic MPC* (arXiv:1707.02342); Ames et al. (arXiv:1903.11199); Brunke et al. (arXiv:2108.06266); Lindemann et al. (arXiv:2210.10254, arXiv:2409.00536).
- *Watch.* Tedrake, *Underactuated Robotics*.

**5.7 — Reinforcement learning under uncertainty** ([folder](block5/5.07_reinforcement_learning_under_uncertainty/))
- *Scope.* Ensemble dynamics models; distributional RL; optimism for exploration and pessimism for offline data.
- *Read.* Chua et al. (arXiv:1805.12114); Janner et al. (arXiv:1906.08253); Kumar et al. (arXiv:2006.04779); Yu et al. (arXiv:2005.13239); Bellemare, Dabney & Munos (arXiv:1707.06887); Levine et al. (arXiv:2005.01643).
- *Watch.* Levine, CS 185/285 (Berkeley deep RL).

**5.8 — Imitation, generalist policies, sim-to-real** ([folder](block5/5.08_imitation_generalist_policies_sim_to_real/))
- *Scope.* Compounding error in imitation; diffusion and flow policies as multimodal action distributions; calibration and failure detection for vision-language-action models; sim-to-real as inference over simulator parameters.
- *Read.* Chi et al. (arXiv:2303.04137); Ren et al. (arXiv:2307.01928); Zollo & Zemel (arXiv:2507.17383); Römer et al., *Uncertainty quantification for flow-based generalist robot policies* (arXiv:2606.18043); Ramos, Possas & Fox (arXiv:1906.01728); Senanayake (arXiv:2405.03164).


---

## Block 6 (elective) — PyTorch for uncertainty work

| Wk | Topic | Theory: derive by hand | Practice: build in the lab | Practice types | T h | P h |
|---|---|---|---|---|---|---|
| | **Part M — PyTorch and Lightning** | | | | | |
| 6.1 | PyTorch from the tensor up | Reverse-mode differentiation as a sequence of vector–Jacobian products; its cost against the forward pass, and when forward mode wins | A small reverse-mode engine from scratch, checked against `torch.autograd`; the GUM budget of the FLD retrieval by `torch.func`; a hand-written training loop for a mean–variance network with checkpointing, exact resumption and a determinism test **+ own data** | P1 P2 P3 | 4 | 6 |
| 6.2 | Lightning and experiment engineering | The mean of per-batch values is not the metric: the bias for unequal batches and for metrics that are not means of per-sample terms, and the states a streaming metric must accumulate for RMSE, interval coverage and ECE | Port a hand-written loop to Lightning and show weight-for-weight equality; a custom TorchMetrics metric for interval coverage and CRPS that is invariant to batching; a calibration-monitor callback; a multi-seed launcher with configuration files; checkpoint and resume; a SLURM job-array template | P1 P2 | 4 | 6 |
| | **Part N — Uncertainty quantification with PyTorch** | | | | | |
| 6.3 | Probabilistic modelling in PyTorch | Score-function against pathwise gradients of an expectation: both unbiased, and their variances compared for a Gaussian | One regression task, eight predictive distributions: each method in plain PyTorch, then with `torch.distributions`, `torch.func`, `swa_utils`, `laplace-torch` and GPyTorch, scored with the evaluation module; the two gradient estimators measured | P1 P2 | 4 | 6 |
| 6.4 | UQ libraries and your own harness | BatchEnsemble as one vectorised forward pass with rank-one members, its parameter count, and a packed ensemble as independent narrower networks written with grouped layers | A learned retrieval under shift through TorchUncertainty routines (distribution head, deep ensemble, MC dropout, BatchEnsemble, packed ensemble), with post-hoc calibration and conformal intervals, checked against from-scratch values; then the same as your own Lightning harness with tests **+ own data** | P2 P3 | 4 | 6 |

### Week by week

#### Part M — PyTorch and Lightning

**6.1 — PyTorch from the tensor up** ([folder](block6/6.01_pytorch_from_the_tensor_up/))
- *Scope.* Tensors, dtypes, broadcasting, views and in-place operations; automatic differentiation on a dynamic graph, in reverse and in forward mode; `nn.Module`, parameters, buffers and state dicts; optimisers, schedulers and decoupled weight decay; `Dataset` and `DataLoader`; the training loop written by hand, with checkpoints and exact resumption; `torch.func` (`grad`, `jacrev`, `jvp`, `vmap`, `functional_call`); reproducibility and what floating point does to it; devices, mixed precision, profiling and `torch.compile`. Take it before Week 2.1, where the course first uses PyTorch; with training experience, start from the diagnostic and run the week in sprint mode.
- *Own data.* A `Dataset` and `DataLoader` over your calibration and flight frames, with patch sampling that keeps flights apart in the split.
- *Read.* Paszke et al., *PyTorch: an imperative style, high-performance deep learning library* (arXiv:1912.01703); Baydin, Pearlmutter, Radul & Siskind, *Automatic differentiation in machine learning: a survey* (arXiv:1502.05767); Griewank & Walther, *Evaluating Derivatives* (2nd ed.), the chapters on forward and reverse mode; Loshchilov & Hutter, *Decoupled weight decay regularization* (arXiv:1711.05101); PyTorch documentation, the notes *Autograd mechanics*, *Broadcasting semantics* and *Reproducibility*.
- *Watch.* Karpathy, *The spelled-out intro to neural networks and backpropagation: building micrograd*.

**6.2 — Lightning and experiment engineering** ([folder](block6/6.02_lightning_and_experiment_engineering/))
- *Scope.* `LightningModule`, `LightningDataModule` and `Trainer`: what the trainer does for you and what it hides; logging with TorchMetrics, and why a metric accumulates states instead of averaging batches; callbacks, checkpoints, early stopping; configuration files and `LightningCLI`; seeds, several runs and ensembles as first-class experiments; gradient accumulation and clipping, precision; several GPUs and SLURM clusters; Fabric as the thin alternative; tests for research code.
- *Read.* Lightning documentation: *LightningModule*, *Trainer*, *LightningCLI* and *Fabric*; TorchMetrics documentation, *Implementing a metric*; Detlefsen et al., *TorchMetrics — measuring reproducibility in PyTorch* (JOSS 2022); Karpathy, *A recipe for training neural networks* (2019); Bouthillier et al., *Accounting for variance in machine learning benchmarks* (arXiv:2103.03098).

#### Part N — Uncertainty quantification with PyTorch

**6.3 — Probabilistic modelling in PyTorch** ([folder](block6/6.03_probabilistic_modelling_in_pytorch/))
- *Scope.* The methods of Semesters 2 and 3 as working PyTorch code, each first in a few lines and then through its library. `torch.distributions`: `log_prob`, `rsample`, constraints, transforms and KL divergences; likelihood heads (Gaussian, Student-t, mixture, quantile) and their numerical traps; MC dropout; deep ensembles trained in one pass with `torch.func.stack_module_state` and `vmap`; stochastic weight averaging and SWAG with `torch.optim.swa_utils`; mean-field variational layers; Laplace approximations with `laplace-torch`; Gaussian processes and deep kernels with GPyTorch. Take it after Week 3.6.
- *Read.* Mohamed, Rosca, Figurnov & Mnih, *Monte Carlo gradient estimation in machine learning* (arXiv:1906.10652); Daxberger et al., *Laplace redux — effortless Bayesian deep learning* (arXiv:2106.14806); Gardner et al., *GPyTorch* (arXiv:1809.11165); Maddox et al., *A simple baseline for Bayesian uncertainty in deep learning* (arXiv:1902.02476); Lakshminarayanan, Pritzel & Blundell, *Simple and scalable predictive uncertainty estimation using deep ensembles* (arXiv:1612.01474); PyTorch documentation, `torch.distributions` and `torch.func`.

**6.4 — UQ libraries and your own harness** ([folder](block6/6.04_uq_libraries_and_your_own_harness/))
- *Scope.* TorchUncertainty end to end: routines, ensemble layers (BatchEnsemble, packed ensembles, MIMO), post-processing (temperature scaling, conformal), metrics. Lightning-UQ-Box and TorchCP by pointer. How to read a library before trusting it: defaults, binning, what is reported as epistemic, what is averaged over what. Your own method as a `LightningModule`, a metric and a callback, so that it is tested once and reused; a benchmark with the right unit of replication; the model card that goes with it. Take it after Week 3.9.
- *Own data.* Patch-level retrieval from your flight frames through the harness, with coverage and interval score by flight.
- *Read.* Lafage, Laurent, Gabetni & Franchi, *Torch-Uncertainty: a deep learning framework for uncertainty quantification* (arXiv:2511.10282); Lehmann et al., *Lightning UQ Box* (arXiv:2410.03390); Huang et al., *TorchCP: a Python library for conformal prediction* (arXiv:2402.12683); Wen, Tran & Ba, *BatchEnsemble* (arXiv:2002.06715); Laurent et al., *Packed-Ensembles for efficient uncertainty estimation* (arXiv:2210.09184); Nado et al., *Uncertainty Baselines* (arXiv:2106.04015).


---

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
