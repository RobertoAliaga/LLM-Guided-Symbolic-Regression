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

EXPERIMENTS_TO_RUN = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]  # Update per iteration based on MBDoE selection
BASE_DIR = f"ADOK+LLM/ADoK-S/Results/DoNO/{RUN_NAME}/It{ITERATION_NUMBER}"
SHARED_DATA_DIR = f"ADOK+LLM/ADoK-S/Results/DoNO/{RUN_NAME}/Shared"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = False
AIC_VALIDATION_EXPERIMENTS = [1, 2, 3]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    "val_ic_1": np.array([5 , 0, 3]),
    "val_ic_2": np.array([0 , 2, 3]),
    "val_ic_3": np.array([5 , 2, 0]),
}
VALIDATION_DIR = "ADOK+LLM/ADoK-S/Results/DoNO/Validation"

# Ground truth model for comparison
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "(2 * NO**2) / (1 + 5 * NO)"
GROUND_TRUTH_NUM_PARAMS = 3

# Update ALL_INITIAL_CONDITIONS at each iteration using the initial conditions
# selected from MBDoE after evaluating the two lowest-AIC models.
ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-2
    "ic_1": np.array([5 , 0, 0]),
    "ic_2": np.array([10, 0, 0]),

    # Run 9 without LLM
    #"ic_3": np.array([0.1, 0.1, 0.1]),
    #"ic_4": np.array([1.15203002, 1.46617865, 0.31288874]),
    #"ic_5": np.array([10, 2, 0.94897204]),
    #"ic_6": np.array([2.41087487, 0.10626278, 2.2762377]),
    #"ic_7": np.array([10, 0.10101109,  2.37115026]),
    #"ic_8": np.array([2.30189303, 0.21088364, 1.94769963])
    
    # Run 10 without LLM
    #"ic_3": np.array([3.57497337, 2, 0.1]),
    #"ic_4": np.array([10, 0.11191958, 3]),
    #"ic_5": np.array([0.1, 1.09333477, 0.1]),
    #"ic_6": np.array([1.32260061, 0.10000045, 1.46531223]),
    #"ic_7": np.array([10, 2, 0.13061023]),
    #"ic_8": np.array([0.1, 0.1, 0.88962045]),
    #"ic_9": np.array([10, 2, 0.1]),
    #"ic_10": np.array([0.1, 2, 1.65969449]),
    #"ic_11": np.array([10, 2, 0.12494943]),
    #"ic_12": np.array([0.17504994, 0.1, 2.24024592]),
    #"ic_13": np.array([10, 2, 0.21919149])

    # Run 11 without LLM
    #"ic_3": np.array([10, 2, 3]),
    #"ic_4": np.array([3.56414769, 1.31672326, 2.34529597]),
    #"ic_5": np.array([0.1, 0.1, 2.88523504]),
    #"ic_6": np.array([5.0543353, 0.1, 3]),
    #"ic_7": np.array([0.1, 0.1, 0.37573208]),
    #"ic_8": np.array([0.1, 0.1, 2.87305932]),
    #"ic_9": np.array([2.72561883, 0.32160352, 1.66971558]),
    #"ic_10": np.array([3.4556333, 0.1, 0.23211025]),
    #"ic_11": np.array([1.5812049, 0.1, 3]),
    #"ic_12": np.array([2.20523195, 0.1, 0.87407098]),
    #"ic_13": np.array([0.1, 0.1, 1.31017675]),
    #"ic_14": np.array([10, 0.1, 0.39679445]),
    #"ic_15": np.array([2.1985215, 0.1, 2.53230663])

    # Run 12 without LLM
    #"ic_3": np.array([10, 2, 3]),
    #"ic_4": np.array([0.1, 0.1, 0.1]),
    #"ic_5": np.array([6.1221692, 0.55131767, 0.27178931]),
    #"ic_6": np.array([0.10000193, 0.57769257, 1.83983689]),
    #"ic_7": np.array([0.1, 0.1, 3]),
    #"ic_8": np.array([1.45921085, 0.10000053, 1.89714778]),
    #"ic_9": np.array([0.89963708, 2, 1.45135879]),
    #"ic_10": np.array([10, 2, 0.11985586]),
    #"ic_11": np.array([10, 0.1, 0.1]),
    #"ic_12": np.array([0.1, 0.1, 0.17634762]),
    #"ic_13": np.array([0.17748539, 0.1, 0.45871369]),
    #"ic_14": np.array([0.18483379, 0.1, 0.1]),
    #"ic_15": np.array([0.81688163, 2, 0.93814689])

    # Run 14 with LLM
    #"ic_3": np.array([0.1, 2, 0.1]),
    #"ic_4": np.array([0.1, 0.63616815, 0.1]),
    #"ic_5": np.array([0.25422445, 1.97694651, 0.16793075])

    # Run 15 with LLM
    #"ic_3": np.array([10, 2, 3]),
    #"ic_4": np.array([0.1, 0.1, 0.1])

    # Run 16 with LLM
    #"ic_3": np.array([10, 2, 0.13149927]),
    #"ic_4": np.array([0.1, 0.43365006, 0.74656489]),
    #"ic_5": np.array([0.1, 0.1, 0.61074682])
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
