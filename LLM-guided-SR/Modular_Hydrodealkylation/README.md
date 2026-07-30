# Modular_Hydrodealkylation

This folder contains a modular workflow for the Hydrodealkylation of Toluene case study. It supports:

- Pure SR: run the symbolic-regression pipeline only.
- SR + LLM: run the SR pipeline first, then use the LLM prompt script to analyze and propose new kinetic models.

## 1. Prerequisites

- Python 3.9+ (Python 3.10 or 3.11 is recommended)
- Install the required packages from the repository root:

```bash
python -m pip install -r ../../requirements.txt
```

## 2. Quick start: pure SR

1. Open the folder:

```bash
cd "LLM-guided-SR/Modular_Hydrodealkylation"
```

2. Review and adjust the settings in `config.py` if needed, especially:
   - `EXPERIMENTS_TO_RUN`
   - `BASE_DIR`
   - `SHARED_DATA_DIR`
   - `ALL_INITIAL_CONDITIONS`

3. Run the pipeline:

```bash
python main.py
```

4. The workflow will produce the best-model rankings and the corresponding plots in the output directory configured in `config.py`.

## 3. Quick start: SR + LLM

1. Run the pure SR workflow first as described above.
2. Make sure the file `best_rate_models_all_experiments.json` has been generated.
3. From the repository root, run the LLM prompt script for this case:

```bash
python "LLM Prompts/LLM_call_HoT.py"
```

4. If the script cannot find the JSON file, edit the hard-coded path in `LLM Prompts/LLM_call_HoT.py` and point it to your generated JSON file.
5. The LLM script will analyze the top SR models and produce a new kinetic-model proposal.

## 4. Main files

- `config.py` – experiment setup, paths, and model options
- `main.py` – full workflow entry point
- `concentration_models.py` – concentration-model SR and fitting
- `rate_models.py` – rate-model SR and fitting
- `evaluation.py` – model comparison and ranking
- `plotting.py` – output visualization

## 5. Notes

- The SR-only mode does not require any LLM call.
- The SR + LLM mode is useful when you want the LLM to interpret the SR equations and suggest chemically plausible alternatives.
