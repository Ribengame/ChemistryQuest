# ChemistryQuest Superconductor Engine

Physics-only high-throughput screen for crystalline superconducting candidates.

## What it does

- generates large batches of hypothetical crystal compositions
- estimates lattice stability and electronic / phononic descriptors
- computes `Tc` with the McMillan / Allen-Dynes form
- saves candidates above the configured threshold to `candidate_superconductors.csv`
- shows realtime scan progress in the terminal

## Requirements

- Python 3.10+
- `numpy`
- `numba`
- NVIDIA GPU + CUDA for acceleration in `gpu_compute.py`

If CUDA is not available, the project runs on CPU automatically.

## Install

```bash
python -m pip install -r requirements.txt
```

## Run

Quick CPU test:

```bash
python -m superconductor_engine.main --materials 50000 --batch-size 10000 --force-cpu
```

Default large scan:

```bash
python -m superconductor_engine.main --materials 1000000 --batch-size 16384
```

With CPU pre-generation workers:

```bash
python -m superconductor_engine.main --materials 1000000 --batch-size 16384 --workers 4
```

## Notes

- The engine is a screening model, not a full DFT / Eliashberg workflow.
- The physics is explicitly non-AI and uses analytical descriptors only.
- Results should be treated as candidates for deeper ab initio validation.

