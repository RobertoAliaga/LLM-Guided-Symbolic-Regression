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
EXPERIMENTS_TO_RUN = [1, 2, 3, 4]
BASE_DIR = "ADOK+LLM/ADoK-S/Results/DoNO/ExpWithLLM5/It3"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results/DoNO/ExpWithLLM5/Shared"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = False
AIC_VALIDATION_EXPERIMENTS = [1, 2, 3]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    "val_ic_1": np.array([5 , 0, 3]),
    "val_ic_2": np.array([0 , 2, 3]),
    "val_ic_3": np.array([5 , 2, 0]),
}

# Ground truth model for comparison
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "(2 * NO**2) / (1 + 5 * NO)"
GROUND_TRUTH_NUM_PARAMS = 3

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-2
    "ic_1": np.array([5 , 0, 0]),
    "ic_2": np.array([10, 0, 0]),
    
    # Experiment 5 - Noise 0.1
    "ic_3": np.array([0.1, 0.1, 0.40544484]),
    "ic_4": np.array([10, 0.1, 0.1])
}

# ============================================================================
# Chemical System Configuration
# ============================================================================
SPECIES = ["NO", "Ni", "Ox"]
STOICH_COEFFS = {"NO": -1, "Ni": 1, "Ox": 0.5}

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
