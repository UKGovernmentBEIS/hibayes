# Contributing to HiBayES

## Pull request titles and release notes

Title your pull request `type(scope): description`. The scope is optional and refers to the area you changed, such as `model` or `checkers`. Release Please reads the squash commit that lands on `main`, so merge with **Squash and merge** and keep the PR title and description that GitHub fills in. Commits merged any other way are only picked up if each one follows this format.

| Example PR title | Changelog section |
| --- | --- |
| `fix(model): respect the configured seed` | Bug Fixes |
| `feat(checkers): add a diagnostic plot` | Features |
| `perf(model): reduce memory use during fitting` | Performance Improvements |
| `revert: restore the previous plot labels` | Reverts |

Routine `docs:`, `test:`, `refactor:`, `build:`, `ci:`, `chore:`, and `style:` changes do not trigger a release on their own.

For a breaking change, put `!` immediately before the colon in the title. End the PR description with a `BREAKING CHANGE:` paragraph that tells users how to update their code or configuration. For example, the final squash commit could read

```text
fix(model)!: reject path separators in model tags

BREAKING CHANGE: Replace slashes in model tags with underscores before running a fit.
```

## Release versions

Every automatic release advances the patch number once. Starting from `1.0.0`, a release containing fixes, features, or breaking changes becomes `1.0.1`. Check the **Breaking Changes** section for migration instructions when upgrading. Release notes are collected in [CHANGELOG.md](CHANGELOG.md). Release Please writes that file from the PR titles, so do not edit it by hand; put the detail users need in the PR description.

Release Please opens or updates a release PR as changes land on `main`. A maintainer reviews the proposed version and notes, then merges that PR when ready to create the version tag and GitHub release. The same workflow then builds the package and publishes it to [PyPI](https://pypi.org/project/hibayes/).

Maintainers can choose a minor or major version explicitly. To do so, put `Release-As: 1.1.0` or `Release-As: 2.0.0` on its own line after a blank line in the body of a commit that lands on `main`. Check that the release PR proposes the requested version. After `2.0.0`, the next automatic release is `2.0.1`.

## Tests

`pytest` runs the fast suite, which is what every push and pull request runs.

Two groups of statistical tests are skipped by default because they fit models:

| Marker | Run with | What it covers | Scheduled |
|---|---|---|---|
| `slow` | `pytest -m slow --runslow` | Parameter recovery for every built-in model and through the pipeline (`tests/test_parameter_recovery.py`); checks reach the right verdict and model comparison picks the right model (`tests/test_check_correctness.py`) | nightly |
| `calibration` | `pytest -m calibration --runcalibration` | Simulation-based calibration (`tests/test_calibration.py`): 200 simulate-and-refit rounds per model, testing that the truth's rank in the posterior is uniform | weekly |

Both scheduled workflows run only if `src`, `tests`, `pyproject.toml` or `uv.lock` changed since they last passed, and can be started by hand for any branch.

The recovery tests simulate data at known parameter values, fit, and check the posterior finds those values:

- model cases pass a built-in model its feature arrays directly, testing the model code and the fit;
- pipeline cases start from a raw table (one from Inspect eval logs written to disk) and run the processors and model named in a config, then look the truths up by label in the posterior and in the reported tables. They test counting, category order, reference categories, standardising, posterior labels and the communicators' tables as well.

The calibration tests ask a different question: when a model's own assumptions hold exactly, are its posteriors honest? Each round draws every parameter from the model's priors, simulates an outcome from them, fits, and records where the true value falls among the posterior draws (its rank). Over 200 rounds a correct posterior gives ranks spread evenly between 0 and 1, and 90% intervals that hold the truth 90% of the time. The tests fail on intervals that miss too often, estimates that run high or low, or ranks that are not evenly spread.

The two are complementary. Recovery uses a simulator written independently from the model's story, so it catches model code that disagrees with its story and mistakes anywhere in the pipeline, but with two fits per case it cannot see a small bias. Calibration uses the model as its own simulator, so it catches subtle bias and wrong interval widths, but not a model that is wrong in the same way on both sides. Calibration covers `two_level_group_binomial`, `linear_group_binomial` and `accuracy_comparison`.

The remaining statistical tests are fast and run on every push: `tests/test_load_correctness.py` writes Inspect logs to disk and checks the loaded table answer by answer, and `tests/test_split_correctness.py` traces every value after a train/test split back to its row.

Run the slow tests when you change a model, a processor, a checker, a table communicator or the fitting code:

```bash
pytest -m slow --runslow
pytest tests/test_parameter_recovery.py --runslow -k two_level
pytest tests/test_parameter_recovery.py --runslow -k pipeline
```

A new built-in model should come with a recovery case, a new processor that changes what the model sees with a pipeline case, and a new checker with a test that it fails when it should.
