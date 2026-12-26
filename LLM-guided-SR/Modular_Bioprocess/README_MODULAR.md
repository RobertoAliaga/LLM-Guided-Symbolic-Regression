# Modular_Bioprocess

This folder contains the modular symbolic-regression pipeline for the Bioprocess case study. Its `main.py` entry point generates or loads synthetic concentration data, discovers concentration models, estimates derivatives, discovers and fits a global rate model, ranks candidates, and saves results and plots.

## Run

From the repository root, create the documented Python 3.11 environment:

```bash
conda env create -f environment.yml
conda activate ADoK
```

Then configure and run the case:

```bash
cd LLM-guided-SR/Modular_Bioprocess
python main.py
```

Alternatively, install the pinned packages from the repository root with `python -m pip install -r requirements.txt`.

## Configuration and outputs

Review `config.py` before running. It defines the species, ground-truth rate equation, experiments, initial conditions, output paths, and options such as concentration-parameter optimization and hold-out AIC evaluation. Results are saved under the configured `BASE_DIR` and `SHARED_DATA_DIR`; exact files depend on the enabled options.

The AIC hold-out option is for model selection and is distinct from downstream MAE, MSE, and R² validation metrics. `MBDoE.py` is a supporting experiment-design utility, not the pipeline entry point.

LLM prompt scripts are available separately under [`LLM Prompts/`](../../LLM%20Prompts/4_Bio/); they are not launched by `main.py`. Review the scripts and their model-access configuration before running them. See [`README.md`](README.md) for the case-specific workflow and output details.
