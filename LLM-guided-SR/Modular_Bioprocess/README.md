# Modular_Bioprocess

This folder contains the modular workflow for the Bioprocess case study. The current implementation is a full symbolic-regression pipeline with an optional LLM-guided analysis step after the initial SR search.

It can be run in two ways:

- Pure SR: run the symbolic-regression pipeline only.
- SR + LLM: run the SR pipeline first, then use the LLM prompt script to analyze the best-rate models and propose new kinetic forms.

## 1. Prerequisites

- Python 3.9+ (Python 3.10 or 3.11 is recommended)
- Install the required packages from the repository root:

```bash
python -m pip install -r ../../requirements.txt
```

If you are already in the repository root, you can also use:

```bash
python -m pip install -r requirements.txt
```

## 2. Current workflow in main.py

The entry point now performs the following steps:

1. Load or generate synthetic concentration data for the requested experiments.
2. Run symbolic regression on concentration profiles.
3. Optionally optimize concentration-model parameters.
4. Rank concentration models by AIC per experiment/species.
5. Compute numerical derivatives from the best concentration models.
6. Run symbolic regression on the global rate model.
7. Optimize the rate-model parameters.
8. Rank final rate candidates by AIC, optionally using a hold-out validation set.
9. Save JSON snapshots and generate the final plot.


## 3. Quick start: pure SR

1. Open the folder:

```bash
cd "LLM-guided-SR/Modular_Bioprocess"
```

2. Review and adjust the settings in config.py before running, especially:
   - EXPERIMENTS_TO_RUN
   - BASE_DIR
   - SHARED_DATA_DIR
   - ALL_INITIAL_CONDITIONS
   - ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION
   - USE_HOLDOUT_VALIDATION_FOR_AIC

3. Run the pipeline:

```bash
python main.py
```

4. The workflow will generate results and figures under the directory configured in config.py (typically BASE_DIR/Global).

## 4. Important configuration flags

The updated config.py includes several options worth being aware of:

- ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION: switches the optional parameter-optimization step for concentration models on or off.
- USE_HOLDOUT_VALIDATION_FOR_AIC: if enabled, the AIC ranking is computed on a hold-out validation set rather than on the training experiments. The default is False. This hold-out set is different from the regular validation outputs and should not be confused with files such as best_rate_models_validation.json. In this project, the term "validation" in the model-selection workflow is not the same as the validation set used later for MAE, MSE, and R² metrics, which is handled in confidence_intervals.py, compute_validation_metrics.py, and generate_validation_data.py.
- AIC_VALIDATION_EXPERIMENTS and AIC_VALIDATION_INITIAL_CONDITIONS: define the validation experiments and initial conditions for the hold-out AIC mode.
- INCLUDE_GROUND_TRUTH_MODEL_IN_AIC: adds the known ground-truth kinetic equation to the AIC comparison.
- GROUND_TRUTH_RATE_EQUATION and GROUND_TRUTH_NUM_PARAMS: define the ground-truth benchmark that is compared against the SR candidates.

For the experimental runs already executed, the corresponding initial conditions are defined directly in config.py under ALL_INITIAL_CONDITIONS. In other words, the full set of run-specific starting conditions used across iterations is stored in the module configuration rather than in a separate run log.

The symbolic models passed into MBDoE at each iteration are kept in the corresponding MBDoE.py file inside this modular folder, where the candidate equations for each experiment are listed as commented examples and can be reused or adapted for new runs.

## 5. Main outputs

Running main.py produces JSON outputs such as:

- BASE_DIR/Global/best_rate_models_all_experiments.json
- BASE_DIR/Global/best_rate_models_validation.json only when a separate validation-style output is explicitly requested by the workflow; in the default setup, the AIC comparison should be performed on the same training set and this file should not be generated
- BASE_DIR/Global/experiment_data.json
- BASE_DIR/Global/model_evaluation_results.json
- SHARED_DATA_DIR/synthetic_data_step1.json
- SHARED_DATA_DIR/synthetic_data_step1.npz

The exact file names depend on the configuration in config.py and whether hold-out validation is enabled.

## 6. Quick start: SR + LLM

1. Run the pure SR workflow first as described above.
2. Make sure the file best_rate_models_all_experiments.json has been generated. In the default workflow, the AIC comparison is performed on the training set and best_rate_models_validation.json should not be generated.
3. From the repository root, open the prompt folder and run the matching script for this case:

```bash
cd "LLM Prompts"
python LLM_call_Bio.py
```

4. If the script cannot find the JSON file, edit the hard-coded path inside the corresponding script in the LLM Prompts folder and point it to the generated result.
5. The LLM script analyzes the best SR candidates and writes its output to the temporary directory or current working directory, depending on the execution environment.

## 7. Main files

- config.py – experiment setup, paths, optimization flags, AIC validation options, and the ground-truth model settings.
- main.py – full workflow entry point and orchestration of the pipeline.
- data_generation.py – synthetic data generation from the kinetic model.
- concentration_models.py – concentration-model symbolic regression and optional parameter optimization.
- rate_models.py – rate-model symbolic regression and parameter fitting.
- evaluation.py – AIC/NLL-based model comparison and model ranking.
- result_saver.py – persistence of experiment data and evaluation snapshots.
- plotting.py – output visualization.
- MBDoE.py – model-based design-of-experiments utility for comparing symbolic models with ODE-solving optimization routines.

## 8. Notes

- The SR-only mode does not require any LLM call.
- The SR + LLM mode adds a second step in which the LLM reviews the best SR-generated equations and proposes new kinetic forms.
- If you want to change the case study configuration, update config.py before running main.py.
- MBDoE.py is currently a supporting utility for experiment-design-style optimization and is not the main pipeline entry point.
- The MAE, MSE, and R² metrics are produced through the validation utilities in confidence_intervals.py, compute_validation_metrics.py, and generate_validation_data.py, and are separate from the AIC-related validation terminology used in this README.
