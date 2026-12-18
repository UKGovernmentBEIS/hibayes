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

Tests marked `slow` are skipped by default. They are the parameter recovery
tests in `tests/test_parameter_recovery.py`. Each simulates data at known
parameter values, fits a model, and checks the posterior finds those values:

- model cases pass a built-in model its feature arrays directly, testing the
  model code and the fit;
- pipeline cases start from a raw table and run the processors and model named
  in a config, then look the truths up by label, testing counting, category
  order, reference categories, standardising and posterior labels as well.

Run them when you change a model, a processor or the fitting code:

```bash
pytest -m slow --runslow                                   # all of them
pytest tests/test_parameter_recovery.py --runslow -k two_level
pytest tests/test_parameter_recovery.py --runslow -k pipeline
```

The "Slow tests" workflow runs them nightly if `src`, `tests`, `pyproject.toml`
or `uv.lock` changed since they last passed, and can be started by hand for any
branch. A new built-in model should come with a recovery case, and a new
processor that changes what the model sees with a pipeline case.
