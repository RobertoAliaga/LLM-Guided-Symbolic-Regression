# DASyR-LLM: Domain-Aware Symbolic Regression for Kinetic Model Discovery

### LLM-Guided Symbolic Regression for Efficient and Interpretable Kinetic Model Discovery

Kinetic model discovery is a key challenge in chemical engineering, where accurate rate expressions are essential for understanding and controlling chemical and biological processes. This repository contains an LLM-guided symbolic regression (SR) framework for automated kinetic model discovery. It combines SR-generated candidates with LLM-based physicochemical critique and candidate generation to guide the search toward plausible, interpretable kinetic expressions.

Across four in silico case studies, the approach reduced the iterations required to identify the ground-truth model by 41.8–71.8% compared with a state-of-the-art SR framework, while maintaining equivalent predictive performance (R² > 0.96).

## Repository layout

The case-study pipelines are in [`LLM-guided-SR/`](LLM-guided-SR/):

- [Modular_Bioprocess](LLM-guided-SR/Modular_Bioprocess/README_MODULAR.md)
- [Modular_DecompNO](LLM-guided-SR/Modular_DecompNO/README_MODULAR.md)
- [Modular_Hydrodealkylation](LLM-guided-SR/Modular_Hydrodealkylation/README_MODULAR.md)
- [Modular_Hydrodealkylation_anon](LLM-guided-SR/Modular_Hydrodealkylation_anon/README_MODULAR.md)
- [Modular_Isomerisation](LLM-guided-SR/Modular_Isomerisation/README_MODULAR.md)
- [Modular_Surf](LLM-guided-SR/Modular_Surf/README_MODULAR.md)

Each folder contains a modular Python pipeline, with `config.py` for experiment settings and `main.py` as the entry point. The Bioprocess pipeline has additional case-specific documentation in [`LLM-guided-SR/Modular_Bioprocess/README.md`](LLM-guided-SR/Modular_Bioprocess/README.md).

Other project materials:

- [`LLM Prompts/`](LLM%20Prompts/) contains prompt/model scripts grouped by case study and ablation.
- [`PBS Files/`](PBS%20Files/) contains the corresponding HPC job scripts.
- [`Metrics_and_Times/`](Metrics_and_Times/) contains per-case metric and runtime tables.
- [`Statistical_tests/`](Statistical_tests/) contains statistical test scripts and results.
- [`Figures/`](Figures/) contains plotting scripts and the collected project figures.
- [`Non-Oracle/`](Non-Oracle/) contains non-oracle evaluation scripts, criteria, and results.

## Setup and run

The repository provides a Conda environment using Python 3.11:

```bash
conda env create -f environment.yml
conda activate ADoK
```

Alternatively, install the pinned Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

To run a case study, review its `config.py`, then run `main.py` from that case-study directory. For example:

```bash
cd LLM-guided-SR/Modular_Bioprocess
python main.py
```

Check `config.py` before running to set the experiments, initial conditions, and output directories. Results are written to the configured paths (such as `BASE_DIR` and `SHARED_DATA_DIR`).

The case-study `main.py` files run the SR workflow. The scripts in `LLM Prompts/` are separate LLM workflows and are not launched by those entry points; review each script and its model-access configuration before running it. The matching HPC job files are in `PBS Files/`.

## Reference

This repository uses the ADoK-S framework of Carvalho Servia, M., Sandoval, I., Hellgardt, K., Hii, K., Zhang, D., and del Rio Chanona, A. (2023) as the backbone for its symbolic-regression component, and implements a modular workflow for LLM-guided kinetic model discovery.

## License

This project is licensed under the Apache License 2.0. It includes modified components from the ADoK framework by Carvalho Servia et al. (2023), also licensed under the Apache License 2.0.
