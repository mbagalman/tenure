# Contributing to Tenure

Thank you for your interest in contributing to Tenure.

## Scope

Tenure focuses on **audit-first survival analysis for contractual subscription churn**.
Before proposing a new feature, please check [docsite/scope.md](docsite/scope.md) and the
[API stability policy](docsite/stability.md) to make sure it fits the library's design
principles:

- Wrap mature estimators (`lifelines`) rather than reimplementing survival math from scratch.
- Make statistically sound study design the default and biased designs hard to produce by accident.
- Keep public return types backend-neutral (tidy column-keyed DataFrames and report dataclasses).
- Never print from library internals; communicate via return values, warnings, and exceptions.

## Development setup

Requires Python 3.10+.

```bash
git clone https://github.com/mbagalman/tenure.git
cd tenure
python -m venv .venv
# Activate your virtualenv, then:
pip install -e ".[dev,docs]"
```

## Documentation

Write user guides and release notes in `docsite/`. MkDocs also publishes Python docstrings
in the API reference. Keep public check IDs such as `TNR001` and `VAL001`, and leave internal
task IDs, requirements, and planning notes in the ignored `docs/` directory. Keep development
instructions here. The README is also the package description on PyPI.

Run `mkdocs serve` to preview the site at http://127.0.0.1:8000. Run
`pytest tests/test_documentation.py tests/test_gallery.py` to check the examples and
rendered documentation. Each tutorial and the README must run from top to bottom in a
fresh namespace. Use synthetic data for runnable examples.

## Running checks locally

Run the full check suite before opening a pull request:

```bash
ruff check .
ruff format --check .
pytest
mkdocs build --strict
```

Optional large-scale performance benchmarks are gated behind an environment variable:

```bash
TENURE_PERF=1 pytest tests/test_perf.py
```

If you edit an example gallery page under `docsite/gallery/`, regenerate its figures with:

```bash
python scripts/build_gallery_images.py
```

## Conventions

- **ASCII-only prose and comments:** Keep committed code comments, docstrings, and markdown
  documentation in plain ASCII (for example `--` instead of em-dashes and `->` instead of
  Unicode arrows) for cross-platform tooling compatibility.
- **Test statistical semantics, not just execution:** New estimator, metric, or audit changes
  should include hand-computed micro-cases or reference-match tests, plus both trigger and
  clean-cohort tests for any audit rule.
- **Keep API changes additive within a major version:** Follow [docsite/stability.md](docsite/stability.md).

## Pull requests

1. Open an issue first for substantial features or design changes so we can align on scope.
2. Keep pull requests focused and include tests for every behavioral change.
3. Update `docsite/changelog.md` under `[Unreleased]` for user-visible changes.
