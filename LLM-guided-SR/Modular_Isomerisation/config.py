"""
Configuration module for the iterative pipeline.
Contains all global constants and parameters.
"""

import numpy as np

# ============================================================================
# Random Seed
# ============================================================================
np.random.seed(1998)

# ============================================================================
# Optimization Parameters
# ============================================================================
PARAM_BOUNDS = (-10, 10)
STEP8_MAX_SOLVE_SECONDS = 5
STEP7_MAX_SOLVE_SECONDS = 1.0
STEP7_COARSE_MAX_SOLVE_SECONDS = 0.35
STEP7_COARSE_TIME_STRIDE = 3
STEP7_PRESCREEN_FACTOR = 3
ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION = False

# ============================================================================
# Experimental Configuration
# ============================================================================
# Each run should use a dedicated folder name and iteration number.
# Update these values for each new run/iteration based on MBDoE results.
RUN_NAME = "RunWithLLM1"
ITERATION_NUMBER = 1

EXPERIMENTS_TO_RUN = [1, 2]  # Update per iteration based on MBDoE selection
BASE_DIR = f"ADOK+LLM/ADoK-S/Results/SI/{RUN_NAME}/It{ITERATION_NUMBER}"
SHARED_DATA_DIR = f"ADOK+LLM/ADoK-S/Results/SI/{RUN_NAME}/Shared"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = False
AIC_VALIDATION_EXPERIMENTS = [1, 2, 3]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    "val_ic_1": np.array([2 , 2]),
    "val_ic_2": np.array([10, 2]),
    "val_ic_3": np.array([10, 0]),
}
VALIDATION_DIR = "ADOK+LLM/ADoK-S/Results/SI/Validation"

# Ground truth model for comparison
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "(7 * A - 3 * B) / (4 * A + 2 * B + 6)"
GROUND_TRUTH_NUM_PARAMS = 5

# Update ALL_INITIAL_CONDITIONS at each iteration using the initial conditions
# selected from MBDoE after evaluating the two lowest-AIC models.
ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-2
    "ic_1": np.array([2 , 0]),
    "ic_2": np.array([10, 1]),

    # Experiment 4 - Noise 0.1

    # Experiment 1 with LLM
    #"ic_3": np.array([0.1, 10]),
    #"ic_4": np.array([10, 7.74196499])

    # Experiment 2 with LLM
    #"ic_3": np.array([0.1, 10])

    # Experiment 3 with LLM
    #"ic_3": np.array([0.1, 10])

    # Experiment 4 without LLM
    #"ic_3": np.array([0.1, 10])

    # Experiment 5 without LLM
    #"ic_3": np.array([0.1, 0.16914882]),
    #"ic_4": np.array([0.1, 3.77764198]),
    #"ic_5": np.array([8.78510725, 10])

    # Experiment 6 without LLM
    #"ic_3": np.array([0.1, 10]),
    #"ic_4": np.array([0.1, 1.97272418]),
    #"ic_5": np.array([10, 10])

    # Experiment 7 without LLM
    #"ic_3": np.array([0.1, 10])

}

# ============================================================================
# Chemical System Configuration
# ============================================================================
SPECIES = ["A", "B"]
STOICH_COEFFS = {"A": -1, "B": 1}

# ============================================================================
# Time Configuration
# ============================================================================
TIMESTEPS = 30
TIME = np.linspace(0, 10, TIMESTEPS)
T_SPAN = [0, np.max(TIME)]
T_EVAL = list(TIME)

# ============================================================================
# Data Generation Configuration
# ============================================================================
NOISE_STD = 0.1
