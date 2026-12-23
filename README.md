<div align="center">

# Divergence Estimator

**Joint-distribution validation**

[![Paper](https://img.shields.io/badge/Paper-2024-24476e)](https://doi.org/10.1109/ACCESS.2024.3434582) [![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="docs/overview.svg" alt="Divergence Estimator: conceptual workflow of the published method" width="100%">

[Paper](https://doi.org/10.1109/ACCESS.2024.3434582) - [Getting started](#getting-started) - [Data and reproducibility](#data-and-reproducibility) - [Citation](#citation)

</div>

## Overview

Estimate KL and Jensen–Shannon divergences between real and synthetic tabular datasets using probabilistic classification and density-ratio estimation. The experiments compare estimates with analytical or Monte Carlo references when available, and examine the effects of distribution complexity and sample size.

### What's included

- Script-based experiments and model evaluation.
- Synthetic distributions and real-data comparison (Adult).
- Saved results, tables and plots for comparison with the paper.

## Getting started

The original/current documented Python environment is **3.9**. The original documentation targets Ubuntu/Linux.

```bash
git clone https://github.com/Patricia-A-Apellaniz/divergence_estimator.git
cd divergence_estimator
python -m venv .venv
source .venv/bin/activate  # Linux/macOS; on Windows use .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

Direct runtime dependencies are declared in `requirements.txt`; the audit constraints capture package versions observed in a compatible CPU environment.

## Running the experiments

Configure the experiment, sample sizes and seeds in [`main.py`](main.py), then run:

```bash
python main.py
```

Data loading and preprocessing are handled by `data.py` and `data_utils.py`. The estimator implementation is in `estimator/`. Previously generated results are under `results/`.

## Data and reproducibility

The study uses simulated distributions and the [Adult dataset (UCI)](https://archive.ics.uci.edu/dataset/2/adult). The real-data protocol and the sampled subset are described in Section IV of the article. The experimental distributions can be generated using the repository code; consult the paper for the original sources and preprocessing.

- Cite the original data providers as well as the publication. Public availability is not a blanket right to redistribute data or pretrained artifacts.
- Dataset-specific licenses, consent conditions and access restrictions remain applicable. The repository software license does not override them.
- Keep experiment configurations, random seeds, package versions and the Git commit used for a run (e.g. `git rev-parse HEAD`). Save the installed environment with `python -m pip freeze` after confirming the scripts work.
- No paper-specific Git tag or archival software DOI has been established by this documentation update; cite the publication DOI and record the precise Git commit used. Existing saved models and results are provided where available. Treat regeneration and comparison against the published results as separate verification steps.

Related generator: [VAE-BGM](https://github.com/Patricia-A-Apellaniz/vae-bgm_data_generator).

## Citation

Patricia A. Apellániz, Ana Jiménez, Borja Arroyo Galende, Juan Parras, Santiago Zazo (2024). *Synthetic Tabular Data Validation: A Divergence-Based Approach.* IEEE Access, 12, 103895-103907. [DOI: 10.1109/ACCESS.2024.3434582](https://doi.org/10.1109/ACCESS.2024.3434582).

```bibtex
@article{apellaniz2024divergenceestimator,
  title = {Synthetic Tabular Data Validation: A Divergence-Based Approach},
  author = {Apellániz, Patricia A. and Jiménez, Ana and Arroyo Galende, Borja and Parras, Juan and Zazo, Santiago},
  journal = {IEEE Access},
  year = {2024},
  volume = {12},
  pages = {103895--103907},
  doi = {10.1109/ACCESS.2024.3434582}
}
```

Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

## License

The original software is distributed under the [MIT License](LICENSE). Third-party code, datasets and model artifacts remain subject to their own terms; see the data and reproducibility section.

## Contact

Patricia A. Apellániz - [Research website](https://patricia-a-apellaniz.github.io/) - [patricia.alonsod@upm.es](mailto:patricia.alonsod@upm.es)


## Technical checks

A CPU smoke test passed during the 23 December 2026 audit in a shared Python 3.9 environment (classifier validation on generated distributions). It uses generated fixtures, not the paper's datasets, and does not reproduce the published tables or verify the complete experiment protocol. The constraints file records observed package versions, not the original experimental environment or a complete dependency lock. To attempt the same check in a clean environment (Linux, with [uv](https://docs.astral.sh/uv/)):

```bash
uv venv --python 3.9 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt -c constraints-audit.txt
.venv/bin/python scripts/smoke_test.py
```

The standalone clean-environment installation has not yet been verified for this repository. Historical configurations, data and results remain unchanged.
