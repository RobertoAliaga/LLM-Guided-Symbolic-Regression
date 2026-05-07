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
EXPERIMENTS_TO_RUN = [1, 2, 3, 4, 5, 6]
BASE_DIR = "ADOK+LLM/ADoK-S/Results/HoT/ExpWithLLM4/It4"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results/HoT/ExpWithLLM4/Shared"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = False
AIC_VALIDATION_EXPERIMENTS = [1, 2, 3]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    "val_ic_1": np.array([1, 3, 0, 3]),
    "val_ic_2": np.array([1, 8, 2, 0.5]),
    "val_ic_3": np.array([5, 3, 0, 0.5]),
}

# Ground truth model for comparison
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "(2 * H * T) / (1 + 9 * B + 5 * T)"
GROUND_TRUTH_NUM_PARAMS = 3

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-5
    "ic_1": np.array([1, 8, 2, 3]),
    "ic_2": np.array([5, 8, 0, 0.5]),
    "ic_3": np.array([1, 3, 0, 0.5]),
    
    # Experiment 1 - Noise 0.1
    #"ic_4": np.array([4.6367585, 8, 2, 0.5])

    # Experiment 2 - Noise 0.1
    #"ic_4": np.array([5, 3.09224476, 1.13758703e-03, 7.03957870e-01])

    # Experiment 3 - Noise 0.1
    #"ic_4": np.array([5,  3,  0,  0.5])

    # Experiment 4 - Noise 0.1
    "ic_4": np.array([4.64109785, 6.01850359, 1.40811911, 2.53430094]),
    "ic_5": np.array([4.43863467, 6.60235454, 1.48337059, 1.32074777]),
    "ic_6": np.array([5, 4.06394078, 2, 0.67055427]),

}

# ============================================================================
# Chemical System Configuration
# ============================================================================
SPECIES = ["T", "H", "B", "M"]
STOICH_COEFFS = {"T": -1, "H": -1, "B": 1, "M": 1}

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
