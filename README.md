# BatchNPA

BatchNPA computes upper bounds on the quantum value of Bell inequalities. The first implementation solves CHSH and arbitrary real two-setting, two-outcome full-correlation objectives at level one of the NPA hierarchy. One JAX operation processes a batch of independent objectives on the selected device. A CPU verifier returns a rigorous interval for each optimum.

[Open the GPU pilot in Colab](https://colab.research.google.com/github/ForatHatem04/NPA-method-using-optimized-SDPs/blob/main/notebooks/chsh_gpu.ipynb) · [Research proposal and compute credits](docs/research-credits.md) · [Project roadmap](https://github.com/ForatHatem04/NPA-method-using-optimized-SDPs/issues/1)

## Pilot result

An Apple M4 CPU run solved CHSH and 63 seeded random objectives. All 64 certified intervals were narrower than the absolute target of 0.0001. The widest interval was 0.00004272, rounded up. The CHSH interval contained the known value of 2√2. Each record includes the coefficients and witnesses needed to replay both sides of its certificate. [Five CPU repeats](benchmarks/cpu-pilot.json) · [Exact certificates](benchmarks/cpu-pilot-certificates.jsonl) · [Independent SCS comparison](benchmarks/cpu-pilot-scs.json)

## Reproduce the CPU run

Use Python 3.11 or newer in a virtual environment.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m batchnpa.bench --batch-size 64 --seed 42 --repeats 5 --records pilot.jsonl
python -m batchnpa.check_reference pilot.jsonl
```

The first instance is CHSH, with coefficient rows (1, 1) and (1, −1). Instance i > 0 draws coefficients with seed 42 + i in this example. The benchmark measures device transfers, solve time, CPU certification and the accuracy check. Compilation and a warm-up run precede the timed repeats. The throughput numerator counts only intervals meeting the absolute gap target. The SCS comparison verifies the saved exact witnesses and solves a separate five-by-five projector formulation for each objective. With CVXPY, MOSEK and a suitable license installed, the same comparison accepts `--solver MOSEK`.

## Run on a free GPU

In Colab, select **Runtime → Change runtime type → GPU** and run the linked notebook. In Kaggle, import the notebook, enable Internet access for the install cell and choose a GPU in the notebook settings. The notebook uses the runtime's JAX installation, records its device and requires a GPU for the benchmark. On your own NVIDIA Linux environment, install the CUDA-enabled JAX build compatible with the driver and run the same command with `--require-gpu`. [JAX GPU installation](https://docs.jax.dev/en/latest/installation.html)

## What the certificate proves

For coefficient matrix W, the objective is the unnormalized sum of Wᵢⱼ times ⟨AᵢBⱼ⟩. The four observables have unit norm. Their real Gram matrix X is positive semidefinite with unit diagonal, and its cross-party block gives the correlators. For this family the identity word can be added as an orthogonal unit vector with zero marginals. The vector representation of binary full correlations makes the optimum attainable. [Cleve et al.](https://arxiv.org/abs/quant-ph/0404076)

The symmetric objective C has W/2 in its upper right block. Any vector y with diag(y) − C positive semidefinite gives the upper bound ∑yᵢ by weak duality. The verifier takes a diagonal suggested by ADMM, repairs it if needed, and checks its two-by-two Schur complement using rational arithmetic. The row sums of |C| also supply a feasible diagonal. For the lower bound it fixes Alice's vector overlap t ∈ [−1, 1] and aligns each Bob vector with its weighted Alice sum. Each resulting norm is rounded down using an integer square root. Bounds refer to the exact binary coefficients stored in the record.

The present verifier uses the special four-observable block structure. The next milestone is a general projector-word builder for CGLMP₃ and I3322 at levels 1, 1+AB and 2, followed by certification for those larger matrices. GPU measurements, MOSEK validation and multi-node scaling are open milestones. [Build order and acceptance criteria](https://github.com/ForatHatem04/NPA-method-using-optimized-SDPs/issues/1)
