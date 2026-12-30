# Changelog

## [1.0.5](https://github.com/UKGovernmentBEIS/hibayes/compare/v1.0.4...v1.0.5) (2026-12-30)


### ⚠ BREAKING CHANGES

* **load:** For partly scored logs, set `drop_rows_with_missing_features: {feature_names: [model, task, score]}` before `extract_observed_feature` on `score`. Include any other required features in that list. Groups without scored attempts are now omitted.

### Features

* **process:** combine several Scout results per sample in merge_scout_results ([#139](https://github.com/UKGovernmentBEIS/hibayes/issues/139)) ([6c61ac6](https://github.com/UKGovernmentBEIS/hibayes/commit/6c61ac62262bc679086279c45cd073579d983148))


### Bug Fixes

* **communicate:** exclude group_beta_binomial concentration from inverse-link transform ([#142](https://github.com/UKGovernmentBEIS/hibayes/issues/142)) ([dcff926](https://github.com/UKGovernmentBEIS/hibayes/commit/dcff9262f1ce4b062c93e33225890fe7808b9595))
* **load:** keep sample metadata when Inspect scores are missing ([#138](https://github.com/UKGovernmentBEIS/hibayes/issues/138)) ([dc92dd0](https://github.com/UKGovernmentBEIS/hibayes/commit/dc92dd0098e4d6890b29355753035e246887ad80))
* **model:** fix crash and wrong effect labels in three-level binomial models ([#133](https://github.com/UKGovernmentBEIS/hibayes/issues/133)) ([26b09d8](https://github.com/UKGovernmentBEIS/hibayes/commit/26b09d82b8d92333f3003019faf8f93e0f0cd064))
* **process:** reject Scout results that would repeat samples in merge_scout_results ([#137](https://github.com/UKGovernmentBEIS/hibayes/issues/137)) ([cda1b69](https://github.com/UKGovernmentBEIS/hibayes/commit/cda1b69b38dd0f27f3506ea0985a0ee04f09be74))

## [1.0.4](https://github.com/UKGovernmentBEIS/hibayes/compare/v1.0.3...v1.0.4) (2026-12-13)


### Features

* **communicate:** add plot styling options to the built-in plot communicators ([#127](https://github.com/UKGovernmentBEIS/hibayes/issues/127)) ([8a69239](https://github.com/UKGovernmentBEIS/hibayes/commit/8a6923918b148d3b1de638a08cd54af53d8c1988))
* **model:** model stories, wider default group prior and symmetric effect coding ([#129](https://github.com/UKGovernmentBEIS/hibayes/issues/129)) ([59a07ed](https://github.com/UKGovernmentBEIS/hibayes/commit/59a07ed6cf7a1d6addf107c20f7d8f117d3c758b))


### Bug Fixes

* correct silent failures found in a package review ([#126](https://github.com/UKGovernmentBEIS/hibayes/issues/126)) ([bdbe541](https://github.com/UKGovernmentBEIS/hibayes/commit/bdbe541ac1a3c21eb6fe152a048fe4f005659983))

## [1.0.3](https://github.com/UKGovernmentBEIS/hibayes/compare/v1.0.2...v1.0.3) (2026-12-10)


### Bug Fixes

* **state:** release open file handles before replacing saved netCDF files ([#124](https://github.com/UKGovernmentBEIS/hibayes/issues/124)) ([acf3bda](https://github.com/UKGovernmentBEIS/hibayes/commit/acf3bdafd6f8325b4873330c76ee75b879ab5a12))

## [1.0.2](https://github.com/UKGovernmentBEIS/hibayes/compare/v1.0.1...v1.0.2) (2026-12-10)


### Bug Fixes

* **config:** reject unknown and mistyped config keys ([#117](https://github.com/UKGovernmentBEIS/hibayes/issues/117)) ([553790b](https://github.com/UKGovernmentBEIS/hibayes/commit/553790b9e189779d68a3c943ba59a407f13ee58c))
* **diagnostics:** cache the model summary at full precision ([5ba1c38](https://github.com/UKGovernmentBEIS/hibayes/commit/5ba1c389fd9f27255ed59d5bc8a2b2813f779de0))
* **process:** preserve float dtype when standardising integer features ([#119](https://github.com/UKGovernmentBEIS/hibayes/issues/119)) ([3bb6b7d](https://github.com/UKGovernmentBEIS/hibayes/commit/3bb6b7dbf538b5584136e367642f21831ebb2d51))
* **process:** reject ambiguous composite item ids ([#122](https://github.com/UKGovernmentBEIS/hibayes/issues/122)) ([d1a5f79](https://github.com/UKGovernmentBEIS/hibayes/commit/d1a5f79cdc4a815c1175e71689f983d50c5df850))
* **state:** detect inference data changes by content in incremental saves ([#109](https://github.com/UKGovernmentBEIS/hibayes/issues/109)) ([#115](https://github.com/UKGovernmentBEIS/hibayes/issues/115)) ([87cc231](https://github.com/UKGovernmentBEIS/hibayes/commit/87cc231e4d3247d8c656eacecc0ed2f8198be819))
* **state:** keep lazy inference data intact across saves and skip unchanged outputs ([#110](https://github.com/UKGovernmentBEIS/hibayes/issues/110), [#112](https://github.com/UKGovernmentBEIS/hibayes/issues/112)) ([#116](https://github.com/UKGovernmentBEIS/hibayes/issues/116)) ([e41e0a2](https://github.com/UKGovernmentBEIS/hibayes/commit/e41e0a29590f0b64677ad418cd4d7824f61eaf7c))

## [1.0.1](https://github.com/UKGovernmentBEIS/hibayes/compare/v1.0.0...v1.0.1) (2026-12-01)


### ⚠ BREAKING CHANGES

* **logging:** `AnalysisState.save()` no longer writes `logs/logs_<stage>.txt`; each run writes one `.log` file instead. Set `HIBAYES_LOG_FORMAT=txt` to keep the per-stage files. In scripts and notebooks, call `logging.basicConfig()` before the first HiBayES call, because the log file handler is added to the root logger.

### Features

* **logging:** write a persistent log file for every run ([#104](https://github.com/UKGovernmentBEIS/hibayes/issues/104)) ([f0c6362](https://github.com/UKGovernmentBEIS/hibayes/commit/f0c6362cdb5b96124e2d36ffd5d1f98531208283))

## 1.0.0 (2026-12-01)

Changes made before releases were automated.

- (2026-11-29) Model: Added an advisory memory preflight before every fit. It estimates the additional host RAM (and, on GPU, VRAM) the fit and its conversion to `InferenceData` will need from array shapes plus XLA's `memory_analysis()` of the model's gradient (one compilation of about a second; nothing is sampled), shows it next to the machine's current memory in the logs and pinned at the top of the statistics panel, and logs a warning if it exceeds what is available. Two figures are reported: a minimum estimate (the fit's own arrays) and a likely estimate, which adds a compile allowance measured on runs of the built-in models (about 0.5 GiB of host RAM; CPU fits only, GPU fits show the minimum with a note that peak RAM might be 2-3x higher). Custom models are estimated as well as built-in ones. The preflight is advisory only and will never stop a run. `psutil` is now a direct dependency. See `docs/platform.qmd`.
- (2026-11-29) Bugfix: `binomial_estimands_table` crashed with `TypeError: _df_to_rich_table() takes 1 positional argument but 2 were given` whenever a live display was attached, i.e. every `hibayes-full` run that used it (including `examples/hibayes-usecases/usecase1`), because it passed `round_to` positionally to a keyword-only parameter. Added a regression test with a live display.
- (2026-11-29) Bugfix: Re-running into an existing `--out` kept the previous run's `features.pkl`, `model.pkl`, `data.parquet` and related files next to the new `inference_data.nc`, so a loaded state paired one run's posterior with another run's features (#94). Incremental saves now only skip files that the same state object already wrote to that directory, or was loaded from; anything else is overwritten on the first save. Repeated frequent saves and `hibayes-comm --analysis-state X --out X` keep the speedup.
- (2026-11-29) Bugfix: `summary_table` wrote the first model's default variable list back into a shared closure variable, so every later model's table was filtered by the first model's names and came out partial or empty (#90). The default is now resolved per model, as in the plot communicators.
- (2026-11-29) Bugfix: The `r_hat` checker failed converged models containing a parameter that is constant in every draw (e.g. a dummy-coded reference level), because ArviZ reports its R-hat as NaN (#91). Parameters whose unrounded draws have zero range are now skipped and logged; a NaN R-hat on a varying parameter still fails.
- (2026-11-29) Bugfix: `check_mixed_types` raised `'<' not supported between instances of 'type' and 'type'` while building its own error message, hiding which column had mixed types (#92). The message now lists each column with its type names.
- (2026-11-29) Bugfix: A model `tag` containing a path separator (e.g. `../../sibling`) made `AnalysisState.save` write that model's files outside the output directory (#96). `ModelConfig` now rejects tags containing `/` or `\`, and `AnalysisState.save` refuses any model directory that would land outside `models/`. **Behaviour change:** configs with such tags now error when the config is built.
- (2026-11-29) Bugfix: `posterior_predictive_plot(kind="hist")` raised `UnboundLocalError` on a state that already had a `posterior_predictive` group (a reloaded state, or the checker run twice). It now reads the stored predictions (#93, #98).
- (2026-11-29) Bugfix: `posterior_predictive_plot` ignored `num_samples`, because NumPyro's `Predictive` predicts once per posterior draw it is given; with 4 chains x 2,000 draws it generated and stored 8,000 predictive draws instead of the default 500 (#95, thank you Kevin Wei!). It now predicts from a random subset of `num_samples` draws across all chains, seeded from the fit seed. `None`, or a value at least the number of draws, uses every draw; values below 1 raise a `ValueError`. **Behaviour change:** default runs store 500 posterior predictive draws rather than every draw; set `num_samples: null` for the old behaviour.
- (2026-11-29) Dev tools: The `pytest` pre-commit hook ran `pytest` from PATH, so committing failed with "Executable `pytest` not found" unless a venv was activated. It now runs `uv run --extra dev pytest` (#100). pytest's `pythonpath` is now `src/`, so tests import the checkout they run in; previously a git worktree or second clone sharing a venv with an editable install silently tested the other checkout's code. Also renamed the deprecated `commit` hook stage to `pre-commit`.
- (2026-11-13) Model: Added `accuracy_comparison`, for "is model B better than model A on the same items, and by how much?". Fits a reference-model baseline, a log-odds difference per other model and, by default, a difficulty offset per item shared by all models (a paired comparison; `item_column: null` gives the unpaired one). Optional `group_column` gives separate estimates per benchmark. Reports `accuracy`, `accuracy_difference` and `mean_accuracy_difference` on the probability scale. Bernoulli per answer, or Binomial when `n_total` is present.
- (2026-11-13) Communicator: Added `comparison_summary`, a results table for `accuracy_comparison` fits: accuracies, the difference with a credible interval, P(compared model better) and P(practically equivalent).
- (2026-11-13) Checker: Added `agreement_check`, a posterior predictive check for paired `accuracy_comparison` fits on how often each compared model and the reference agree, using simulated new items.
- (2026-11-13) Processors: Added `combine_columns` (join columns into one id, e.g. an item id unique across benchmarks) and `set_dims` (name the dims of variables such as a custom model's deterministic sites).
- (2026-11-13) Models: Model builders can attach `coords_and_dims` to the model they return to name the dims of their own variables; added `format_probability` to `hibayes.communicate.utils`.
- (2026-11-13) Example: Added `examples/comparing-two-models/`, a three-step introduction to the most common question, "is model A better than model B on this benchmark?", using the bundled gpt-4o and Claude 3.5 Sonnet logs. It goes from two accuracies, to a paired comparison with a shared difficulty offset per item (about 22% narrower interval on DS-1000), to per-benchmark differences across four benchmarks, all with `accuracy_comparison`. Includes example `prior_plot`, `agreement_plot` and `item_difficulty_plot` communicators. Documented in `docs/examples/comparing-two-models.qmd`.
- (2026-11-13) Bugfix: `extract_features` silently encoded missing (`None`/NaN) categorical values as an existing category, the reference level under dummy coding, shifting the baseline and the other categories' effects (#87). `get_category_order` now raises a `ValueError` naming the column and pointing to `drop_rows_with_missing_features`, consistently across the default, `reference_categories` and `category_order` paths. **Behaviour change:** pipelines that previously ran with missing categoricals now error; add `drop_rows_with_missing_features` before `extract_features`, or fill missing values with an explicit category.
- (2026-11-13) Bugfix: `ordered_logistic_model(prior_preset="boundary")` raised `NameError: name 'exp' is not defined` unless `prior_first_cutpoint_loc` was passed, because a merge dropped the `from math import exp` import (#86). Restored the import and added a regression test.
- (2026-09-09) Added `binomial_estimands_table` and per-draw `group_binomial_estimands` for the two grouped binomial models (#81). Explicitly distinguishes median-group, equal-group, trial-weighted, and integrated population probabilities, including for saved fits. Documented pooling assumptions and prior sensitivity with few groups, and added these summaries to usecase1. Model priors and the package default are unchanged.
- (2026-09-09) Added an opt-in `boundary` prior preset to `ordered_logistic_model` for evaluations where scores may concentrate at either end of the rubric (#82). Existing default priors and explicit overrides retain their behavior. The equivalent ordered-logistic likelihood is now evaluated in log space to avoid float32 CDF cancellation and divergent gradients near rubric ends. Added prior-predictive, boundary, and numerical-stability regression checks.
- (2026-07-27) Claude Code skills: Added two agent skills under `.claude/skills/` — `running-hibayes` (installation, the five-stage pipeline, config surface, CLI, component registries, watching the TUI, custom components, `AnalysisState` layout) and `hibayes-statistical-workflow` (estimand, likelihood and pooling choice, priors and predictive checks, MCMC diagnostics, LOO/WAIC comparison, reporting, plus a plain-language concepts reference). They load automatically for agents working in a checkout; `.claude-plugin/marketplace.json` allows installing them into other projects.
- (2026-07-27) Bugfix: The `bfmi` checker guarded on `potential_energy` in `sample_stats`, which `az.from_numpyro` renames to `lp`, so the checker returned NA for every model — it now guards on `energy`. Also fixed two latent crashes behind that guard, and `ordered_residuals_plot` reading `obs` from the `posterior` group instead of `posterior_predictive` (the plot always warned and skipped).
- (2026-07-27) Bugfix: `prior_predictive_plot` and `posterior_predictive_plot` default to `interactive: true` and blocked (or errored) when no interactive session was available, e.g. piped stdin or CI. Displays now expose `can_prompt()` — the Rich display checks for a TTY, the Textual display checks its app is running — and the checkers log a warning, skip the prompt and return `NA` when interactivity is requested but unavailable.
- (2026-07-27) Bugfix: `forest_plot`, `trace_plot`, `pair_plot` and `summary_table` default to `best_model: true`, which raised a `ValueError` when no model carried the `elpd_waic` diagnostic (e.g. the `waic` checker was disabled). They now share `resolve_models_to_run`: a single fitted model is used directly, and otherwise a missing diagnostic logs a warning and falls back to all models.
- (2026-07-27) Bugfix: `ModelAnalysisState.model_name` now joins the model function name and the config tag with an underscore, instead of concatenating them into names like `ordered_logistic_modelwith_interaction`. Existing saves still load, since loading is keyed off on-disk metadata. Also corrected the `get_best_model` docstring (the default returns the **maximum** diagnostic value) and replaced the placeholder `pyproject` description.
- (2026-07-27) Feature: `extract_features`'s `interactions` parameter accepts either `true` (all pairwise, as before) or a list of 2-element categorical pairs, matching the shape model configs already used. Pairs naming features absent from `categorical_features`, or malformed entries, raise a clear `ValueError`.
- (2026-07-27) Docs: Fixed drift against the source across the docs site — `hibayes-comm` (not `hibayes-communicate`), `base_extractor` (not `base`), `data_process:` (not `process:`), `feature_names` (not `features`), interaction parameters named `{effect1}_{effect2}_effects` — plus invalid example syntax and typos. Renamed the skewed-score example to `llm-as-a-judge` to follow the paper's title and the already-renamed examples tree, fixing broken paths and pointing the citation at the current OpenReview record.
- (2026-05-10) Bugfix: `loo` and `waic` checkers now also save the per-observation arrays (`loo_i`, `pareto_k`, `waic_i`) as separate CSVs alongside the ELPDData summary, so the full pointwise values can be recovered after a HiBayes run instead of being stringified into the summary CSV (#77).
- (2026-03-19) Textual TUI: Added interactive terminal UI with per-model dashboard, keyboard navigation, and display protocol abstraction (`--no-tui` falls back to Rich). Also fixed GPU/CPU platform initialisation and cleaned up progress bar handling.
- (2026-03-18) Bugfix: Fixed `ModelAnalysisState.load()` not restoring DataFrame/Dataset diagnostics (e.g. summary) from saved CSV/NC files, causing `get_summary()` to return a string after reload.
- (2026-03-18) Refactor: Replaced custom `LogProcessor` loading pipeline with `samples_df()` and bulk log reads. This removes `LogProcessor` class and `patch_inspect_loader.py`.
- (2026-01-09) Frequent save: Added `frequent_save` parameter to `model()` and `communicate()` functions to save analysis state after each model fit or communicator run, preventing loss of work if processing crashes. The `out` parameter is now optional (only required when `frequent_save=True`). CLI commands (`hibayes-model`, `hibayes-full`) enable frequent saves by default; use `--no-frequent-save` to disable.
- (2025-12-02) Major update: Added configurable init strategy, train/test splitting, and dummy coding improvements (thank you Mitch Fruin!). Also added config key validation, moved CSV/parquet loading to the loader stage, per-stage logging, better error messages, and updated docs.
