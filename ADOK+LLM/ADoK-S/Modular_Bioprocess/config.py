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
EXPERIMENTS_TO_RUN = [1, 2]
BASE_DIR = "ADOK+LLM/ADoK-S/Results/Bio/ExpWithoutLLM1/It1"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results/Bio/ExpWithLLM1/Shared"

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
GROUND_TRUTH_RATE_EQUATION = "3 * S/(2 + S) * (1 - B/(7 + B)) * B"
GROUND_TRUTH_NUM_PARAMS = 3

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-5
    "ic_1": np.array([1, 8, 2]),
    "ic_2": np.array([5, 8, 0]),
    "ic_3": np.array([1, 3, 0]),
    
    # Experiment 1 - Noise 0.1


}

# ============================================================================
# Chemical System Configuration
# ============================================================================
Y_BS = 5
Y_PS = 2

SPECIES = ["B", "S", "P"]
STOICH_COEFFS = {"B": 1, "S": -1/Y_BS, "P": Y_PS/Y_BS}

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
