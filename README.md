# uncertainty_ai

A self-study graduate programme on uncertainty quantification and explainability in AI: four semesters plus two elective blocks (robotics; PyTorch and Lightning for uncertainty work), with UAV remote sensing of sun-induced fluorescence as the running case study.

- **[SYLLABUS.md](SYLLABUS.md)** — the full plan: every week's derivation, lab, reading, and theory/practice hours.
- **[week0_orientation/](week0_orientation/)** — start here.
- **[NOTATION.md](NOTATION.md)** — symbols used throughout.

## Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt           # enough up to Week 1.12
pip install -e .                          # makes the shared package `uqcourse` importable from every notebook
pip install -r requirements-semester1.txt # from Week 1.13 (numpyro, arviz)
pip install -r requirements-semester2.txt # from Semester 2 (scikit-learn, torch, gpytorch, SALib, mapie, sbi)
pip install -r requirements-semester4.txt # from Semester 4 (shap, interpret-core, captum, quantus, statsmodels)
pip install -r requirements-block6.txt    # Block 6 (lightning, torchmetrics, laplace-torch, torch-uncertainty)
pip install -r requirements-block5.txt    # from Week 5.2 (gtsam, mujoco; optional, the lab says what is skipped without it)
make test                      # unit tests of the shared package
export UQCOURSE_DATA=/path/to/your/data    # optional; see uqcourse/data/README.md
jupyter lab week0_orientation/pipeline.ipynb
```

## How a week works

Ten hours of course work; reading and video are on top. Each week folder's README gives the exact time budget.

| Step | Command or file |
|---|---|
| See which re-derivations are due | `make due` |
| Attempt the central problem before reading | `problem_zero.md` |
| Work through the notes | `notes.md` |
| Problems, closed-book, written into `attempt.md` and committed | `problems.md` |
| Open the solutions (refuses without a committed attempt) | `make reveal WEEK=1.1` |
| Commit numerical predictions, then do the lab | `predictions.md`, `lab.ipynb` |
| Have your lab results marked | `make check WEEK=1.1` |
| Explain, add cards, log errors and hours | `explain.md`, `cards.yaml`, `log/` |

The tutor prompts in [tutor/PROMPTS.md](tutor/PROMPTS.md) turn an AI assistant into a grader, a Socratic tutor that gives hints instead of answers, and an oral examiner.

## Commands

| Command | What it does |
|---|---|
| `make build` | regenerate `SYLLABUS.md`, the week READMEs and the tracker below from `course.yaml` |
| `make labs` | regenerate every `lab.ipynb` and solution notebook from its `lab_master.py` |
| `make test` | unit tests of `uqcourse` |
| `make check WEEK=1.1` | run that week's checkpoints against your `results.json` |
| `make solutions` | execute every solution notebook and run its checkpoints (what CI does) |
| `make reveal WEEK=1.1` | solution lock |
| `make deck` | build one Anki-importable deck from all `cards.yaml` files |
| `make due` | list the re-derivations due today |

## Your own data

Labs marked *+ own data* read your `.tif` frames, spectrometer spectra and orthomosaics through a manifest. Nothing private goes into the repository. See [uqcourse/data/README.md](uqcourse/data/README.md).

## A caution about these materials

The notes, problems and solutions are written by an AI assistant. They are guarded in three ways: every solution notebook is executed in CI and must pass the same checkpoints as your lab; numbers quoted in the notes are computed by tests; and each derivation cites a textbook section to cross-check against. That is not the same as review by an expert. Record anything wrong in [ERRATA.md](ERRATA.md).

## Progress

<!-- progress:start -->
75 of 79 entries have full materials; the rest are outlines.

| Week | Topic | Materials |
|---|---|---|
| 0 | [Orientation and pilot](week0_orientation/) | ready |
| | **Semester 1 — Foundations and the measurement** | |
| 1.1 ◆ | [What uncertainty is](semester1/1.01_what_uncertainty_is/) | ready |
| 1.2 | [Probability toolkit and concentration](semester1/1.02_probability_toolkit_and_concentration/) | ready |
| 1.3 ◆ | [Frequentist inference and resampling](semester1/1.03_frequentist_inference_and_resampling/) | ready |
| 1.4 ◆ | [Testing, multiple testing, e-values](semester1/1.04_testing_multiple_testing_e_values/) | ready |
| 1.5 ◆ | [Camera model and noise](semester1/1.05_camera_model_and_noise/) | ready |
| 1.6 ◆ | [Calibration chain, traceability, error correlation](semester1/1.06_calibration_chain_traceability_error_correlation/) | ready |
| 1.7 ◆ | [Retrieval theory: anatomy of the FLD error](semester1/1.07_retrieval_theory_anatomy_of_the_fld/) | ready |
| 1.8 | [Atmosphere, illumination, geometry](semester1/1.08_atmosphere_illumination_geometry/) | ready |
| 1.C | [Consolidation and gate](semester1/1.08c_consolidation_gate/) | ready |
| 1.9 ◆ | [Bayesian inference](semester1/1.09_bayesian_inference/) | ready |
| 1.10 ◆ | [Hierarchical models, empirical Bayes, model comparison](semester1/1.10_hierarchical_models_empirical_bayes_model_comparison/) | ready |
| 1.11 ◆ | [Information theory and proper scoring rules](semester1/1.11_information_theory_and_proper_scoring_rules/) | ready |
| 1.12 | [Decision theory and risk](semester1/1.12_decision_theory_and_risk/) | ready |
| 1.13 ◆ | [Monte Carlo, importance sampling, MCMC](semester1/1.13_monte_carlo_importance_sampling_mcmc/) | ready |
| 1.14 ◆ | [Variational inference and the Laplace approximation](semester1/1.14_variational_inference_and_the_laplace_approximation/) | ready |
| 1.P | [Project 1 (two weeks): the instrument budget](semester1/1.15_project/) | ready |
| | **Semester 2 — Models, simulators, guaranteed prediction** | |
| 2.1 ◆ | [Gaussian processes I](semester2/2.01_gaussian_processes_i/) | ready |
| 2.2 ◆ | [Gaussian processes II and spatial statistics](semester2/2.02_gaussian_processes_ii_and_spatial_statistics/) | ready |
| 2.3 | [Forward UQ and global sensitivity analysis (sprint)](semester2/2.03_forward_uq_and_global_sensitivity_analysis/) | ready |
| 2.4 ◆ | [Bayesian inverse problems and optimal estimation](semester2/2.04_bayesian_inverse_problems_and_optimal_estimation/) | ready |
| 2.5 | [Filtering, smoothing, sequential Monte Carlo (sprint on Kalman)](semester2/2.05_filtering_smoothing_sequential_monte_carlo/) | ready |
| 2.6 ◆ | [Model discrepancy and simulation-based inference](semester2/2.06_model_discrepancy_and_simulation_based_inference/) | ready |
| 2.7 | [Generalised Bayes, misspecification, PAC-Bayes](semester2/2.07_generalised_bayes_misspecification_pac_bayes/) | ready |
| 2.C | [Consolidation and gate](semester2/2.07c_consolidation_gate/) | ready |
| 2.8 ◆ | [Calibration I](semester2/2.08_calibration_i/) | ready |
| 2.9 | [Calibration II: tests, multicalibration, decision calibration](semester2/2.09_calibration_ii_tests_multicalibration_decision_calibration/) | ready |
| 2.10 ◆ | [Distributional regression](semester2/2.10_distributional_regression/) | ready |
| 2.11 ◆ | [Conformal prediction I](semester2/2.11_conformal_prediction_i/) | ready |
| 2.12 ◆ | [Conformal prediction II: conditional coverage, shift, online](semester2/2.12_conformal_prediction_ii_conditional_coverage_shift/) | ready |
| 2.13 | [Conformal prediction III: dependence, risk control, predictive distributions](semester2/2.13_conformal_prediction_iii_dependence_risk_control/) | ready |
| 2.14 ◆ | [Validation with imperfect references](semester2/2.14_validation_with_imperfect_references/) | ready |
| 2.P | [Project 2 (two weeks): the retrieval budget, three ways](semester2/2.15_project/) | ready |
| | **Semester 3 — Deep-learning UQ, generative and scientific ML** | |
| 3.1 ◆ | [Overconfidence and aleatoric modelling](semester3/3.01_overconfidence_and_aleatoric_modelling/) | ready |
| 3.2 ◆ | [Errors-in-variables and data-centric uncertainty](semester3/3.02_errors_in_variables_and_data_centric/) | ready |
| 3.3 ◆ | [Bayesian neural networks](semester3/3.03_bayesian_neural_networks/) | ready |
| 3.4 | [Function-space view: NNGP, NTK, linearised Laplace](semester3/3.04_function_space_view_nngp_ntk_linearised/) | ready |
| 3.5 ◆ | [Ensembles, SWAG and Laplace in practice](semester3/3.05_ensembles_swag_and_laplace_in_practice/) | ready |
| 3.6 ◆ | [Single-pass methods](semester3/3.06_single_pass_methods/) | ready |
| 3.7 ◆ | [Distribution shift, OOD detection, selective prediction](semester3/3.07_distribution_shift_ood_detection_selective_prediction/) | ready |
| 3.8 | [The critique: disentanglement, credal sets, imprecise probability](semester3/3.08_the_critique_disentanglement_credal_sets_imprecise/) | ready |
| 3.9 ◆ | [Dense prediction, geometric vision, co-registration](semester3/3.09_dense_prediction_geometric_vision_co_registration/) | ready |
| 3.C | [Consolidation and gate](semester3/3.09c_consolidation_gate/) | ready |
| 3.10 | [Generative density models](semester3/3.10_generative_density_models/) | ready |
| 3.11 ◆ | [Generative models as posterior samplers](semester3/3.11_generative_models_as_posterior_samplers/) | ready |
| 3.12 ◆ | [Scientific ML, emulators, hybrid inversion](semester3/3.12_scientific_ml_emulators_hybrid_inversion/) | ready |
| 3.13 ◆ | [Active learning, Bayesian optimisation, experimental design](semester3/3.13_active_learning_bayesian_optimisation_experimental_design/) | ready |
| 3.14 | [Martingale posteriors and prior-fitted networks](semester3/3.14_martingale_posteriors_and_prior_fitted_networks/) | ready |
| 3.P | [Project 3 (two weeks): a learned retrieval under shift](semester3/3.15_project/) | ready |
| | **Semester 4 — Explainability and foundation models** | |
| 4.1 ◆ | [Interpretability foundations and Shapley values](semester4/4.01_interpretability_foundations_and_shapley_values/) | ready |
| 4.2 ◆ | [Attribution for deep networks](semester4/4.02_attribution_for_deep_networks/) | ready |
| 4.3 ◆ | [Evaluating and breaking explanations](semester4/4.03_evaluating_and_breaking_explanations/) | ready |
| 4.4 | [Concept-based and interpretable-by-design models](semester4/4.04_concept_based_and_interpretable_by_design/) | ready |
| 4.5 | [Training-data attribution](semester4/4.05_training_data_attribution/) | ready |
| 4.6 ◆ | [Mechanistic interpretability I: interventions](semester4/4.06_mechanistic_interpretability_i_interventions/) | ready |
| 4.7 | [Mechanistic interpretability II: dictionaries under test](semester4/4.07_mechanistic_interpretability_ii_dictionaries_under_test/) | ready |
| 4.8 | [Causal and counterfactual explanation](semester4/4.08_causal_and_counterfactual_explanation/) | ready |
| 4.9 ◆ | [Uncertainty × explainability](semester4/4.09_uncertainty_explainability/) | ready |
| 4.C | [Consolidation and gate](semester4/4.09c_consolidation_gate/) | ready |
| 4.10 ◆ | [LLM uncertainty I: confidence estimation and its evaluation](semester4/4.10_llm_uncertainty_i_confidence_estimation_and/) | ready |
| 4.11 | [LLM uncertainty II: guarantees, abstention, agents](semester4/4.11_llm_uncertainty_ii_guarantees_abstention_agents/) | ready |
| 4.12 ◆ | [Reliable geospatial and vision foundation models](semester4/4.12_reliable_geospatial_and_vision_foundation_models/) | ready |
| 4.13 | [Evaluation uncertainty](semester4/4.13_evaluation_uncertainty/) | ready |
| 4.14 ◆ | [Decisions, communication, standards, regulation](semester4/4.14_decisions_communication_standards_regulation/) | ready |
| 4.P | [Capstone (two weeks)](semester4/4.15_project/) | ready |
| | **Block 5 (elective) — Robotics under uncertainty** | |
| 5.1 | [Estimation on manifolds](block5/5.01_estimation_on_manifolds/) | ready |
| 5.2 | [Factor graphs, SLAM, bundle-adjustment covariance](block5/5.02_factor_graphs_slam_bundle_adjustment_covariance/) | ready |
| 5.3 | [Uncertainty-aware perception and mapping](block5/5.03_uncertainty_aware_perception_and_mapping/) | ready |
| 5.4 | [Active perception and informative path planning](block5/5.04_active_perception_and_informative_path_planning/) | ready |
| 5.5 | [POMDPs and belief-space planning](block5/5.05_pomdps_and_belief_space_planning/) | ready |
| 5.6 | [Stochastic MPC and safety](block5/5.06_stochastic_mpc_and_safety/) | ready |
| 5.7 | [Reinforcement learning under uncertainty](block5/5.07_reinforcement_learning_under_uncertainty/) | ready |
| 5.8 | [Imitation, generalist policies, sim-to-real](block5/5.08_imitation_generalist_policies_sim_to_real/) | ready |
| 5.C | [Consolidation and gate](block5/5.08c_consolidation_gate/) | ready |
| 5.P | [Robotics capstone (two weeks): uncertainty-aware adaptive mapping](block5/5.09_project/) | ready |
| | **Block 6 (elective) — PyTorch for uncertainty work** | |
| 6.1 | [PyTorch from the tensor up](block6/6.01_pytorch_from_the_tensor_up/) | outline |
| 6.2 | [Lightning and experiment engineering](block6/6.02_lightning_and_experiment_engineering/) | outline |
| 6.3 | [Probabilistic modelling in PyTorch](block6/6.03_probabilistic_modelling_in_pytorch/) | outline |
| 6.4 | [UQ libraries and your own harness](block6/6.04_uq_libraries_and_your_own_harness/) | outline |
<!-- progress:end -->
