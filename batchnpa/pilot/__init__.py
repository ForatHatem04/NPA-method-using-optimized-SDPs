"""CHSH / two-setting full-correlation pilot at NPA level 1 with exact (rational)
certificates: lower and upper bounds that bracket each optimum.

Self-contained (own solver, certificate and reference check); the general
batched solver is batchnpa.solvers / batchnpa.certify.

    python -m batchnpa.pilot.bench --batch-size 64 --seed 42 --repeats 5 --records pilot.jsonl
    python -m batchnpa.pilot.check_reference pilot.jsonl
"""
