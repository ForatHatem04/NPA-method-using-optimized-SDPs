# Contributing to BatchNPA

Thank you for contributing! BatchNPA is a research library for certified quantum bounds on Bell inequalities via batched semidefinite programming (NPA hierarchy). This guide covers setup, testing, benchmarking, and the pull request process.

## Getting started

### Prerequisites

* Python 3.10 or newer
* `pip` and a virtual environment tool (`venv`, `conda`, or `mise`)

### Install in editable mode

```bash
git clone https://github.com/ForatHatem04/NPA-method-using-optimized-SDPs.git
cd NPA-method-using-optimized-SDPs

python -m venv .venv
source .venv/bin/activate

pip install -e ".[jax,dev,test]"
```

Optional extras:
* `.[gpu]` — CUDA 12 JAX build + NVML for GPU energy measurement
* `.[reference]` — CVXPY + SCS + MOSEK reference solvers
* `.[mpi]` — MPI process pool for reference solvers
* `.[bench]` — h5py, pyyaml, nvidia-ml-py for benchmark logging

### Verify the install

```bash
python -m pytest -q
```

You should see all tests pass (one skip is expected: it requires MOSEK).

## Running the test suite

```bash
# full suite
python -m pytest -q

# with coverage report
python -m pytest --cov=batchnpa --cov-report=term

# a single test file
python -m pytest tests/test_solvers.py -q
```

Coverage target: keep `batchnpa` overall coverage above 80%. New modules should be covered at or above the project average.

## Benchmarking

### Local CPU benchmark

```bash
python -m batchnpa.bench.run --family chsh --level 1 --batch 256 --seed 42 --repeats 5
```

### Reference comparison (SCS / MOSEK)

```bash
python -m batchnpa.bench.compare --batch 50 --solver SCS --ref-threads 1
```

SCS is the default; MOSEK requires a license file at `MOSEKLM_LICENSE_FILE`.

### CHSH pilot with exact certificates

```bash
pip install -e '.[test]'
python -m pytest -q tests/test_pilot_chsh.py
python -m batchnpa.pilot.bench --batch-size 64 --seed 42 --repeats 5 --records pilot.jsonl
python -m batchnpa.pilot.check_reference pilot.jsonl   # SCS (or --solver MOSEK)
```

## Submitting a pull request

1. **Create a feature branch** from the target base branch (usually `main` or a research branch):

   ```bash
   git checkout -b feature/<your-topic>
   ```

2. **Make your changes**. Keep commits focused: one logical change per commit.

3. **Run the full test suite** and confirm no regressions:

   ```bash
   python -m pytest -q
   ```

4. **Run formatting/lint checks** if available:

   ```bash
   python -m ruff check batchnpa tests   # if ruff is installed
   python -m ruff format --check batchnpa tests
   ```

5. **Commit** with a clear message. Use the repo owner's email if GitHub email privacy is enabled:

   ```bash
   git config user.email "forathatem2004@gmail.com"
   git config user.name "Forat Hatem"
   git add <your files>
   git commit -m "Descriptive commit message"
   ```

6. **Push** and open a PR:

   ```bash
   git push origin feature/<your-topic>
   gh pr create --title "..." --body "..."
   ```

### PR checklist

* [ ] Tests pass on the full suite
* [ ] New code has unit tests covering the changed behavior
* [ ] Coverage does not drop below the project average
* [ ] README / docs updated if behavior or CLI changes
* [ ] Commit authored with the repo owner's email (for attribution)
* [ ] No secrets, license keys, or personal paths committed

## Coding conventions

* Prefer small, focused modules over large files.
* Use type hints on public functions.
* Keep public API surface minimal: export only what users need from `batchnpa/__init__.py`.
* Determinism: random instance `i` always uses seed `seed_base + i`, so a batch is identical however it is split across ranks or threads.
* Non-destructive verification: benchmarks and comparisons never modify stored data; they append new records to `docs/runs/runs.jsonl`.

## Reporting issues

Open a GitHub issue with:
* The version/commit you are running
* Your OS and hardware (CPU/GPU)
* The exact command and error output
* A minimal reproducible example if possible

## License

GPL-3.0-or-later. By contributing you agree to license your contributions under the same terms.
