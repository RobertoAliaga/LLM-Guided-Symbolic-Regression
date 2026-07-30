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

EXPERIMENTS_TO_RUN = [1, 2, 3]  # Update per iteration based on MBDoE selection
BASE_DIR = f"ADOK+LLM/ADoK-S/Results_original/Bio/{RUN_NAME}/It{ITERATION_NUMBER}"
SHARED_DATA_DIR = f"ADOK+LLM/ADoK-S/Results_original/Bio/{RUN_NAME}/Shared"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = False
AIC_VALIDATION_EXPERIMENTS = [1, 2, 3]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    #"val_ic_1": np.array([1, 3, 0, 3]),
    #"val_ic_2": np.array([1, 8, 2, 0.5]),
    #"val_ic_3": np.array([5, 3, 0, 0.5]),
}
VALIDATION_DIR = "ADOK+LLM/ADoK-S/Results/Bio/Validation"

# Ground truth model for comparison
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "0.5 * Sub/(2 + Sub) * (1 - B/(7 + B)) * B"
GROUND_TRUTH_NUM_PARAMS = 3

# Update ALL_INITIAL_CONDITIONS at each iteration using the initial conditions
# selected from MBDoE after evaluating the two lowest-AIC models.
ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-5
    "ic_1": np.array([1, 8, 1]),
    "ic_2": np.array([0.5, 10, 0]),
    
    # Experiment 1 without LLM - Noise 0.1
    #"ic_3": np.array([0.1, 20, 5]),
    #"ic_4": np.array([0.1, 13.05423002, 2.16743132]),
    #"ic_5": np.array([2, 2, 0]),
    #"ic_6": np.array([0.1, 20, 0]),
    #"ic_7": np.array([0.22361784, 5.48469576, 1.2576784]),
    #"ic_8": np.array([2, 20, 1.53227694]),
    #"ic_9": np.array([0.27943783, 3.71517766, 0])

    # Experiment 2 without LLM - Noise 0.1
    #"ic_3": np.array([2, 20, 5]),
    #"ic_4": np.array([1.99997545, 19.68904106, 0.02062171]),
    #"ic_5": np.array([0.12067178, 11.50178988, 3.88686101]),
    #"ic_6": np.array([2, 2, 0]),
    #"ic_7": np.array([0.1, 20, 0]),
    #"ic_8": np.array([2, 7.65659523, 3.07093151]),
    #"ic_9": np.array([0.17352637, 3.0519692, 3.76937959]) #falta correr

    # Experiment 3 without LLM - Noise 0.1
    #"ic_3": np.array([0.79186245, 20, 5]),
    #"ic_4": np.array([1.91566015, 2.27920224, 1.12613139])

    # Experiment 4 without LLM - Noise 0.1
    #"ic_3": np.array([2, 20, 5]),
    #"ic_4": np.array([1.81500645, 3.01441696, 0.10562311]),
    #"ic_5": np.array([0.85720806, 4.68495685, 4.92858492]),
    #"ic_6": np.array([0.72638369, 7.38815868, 0.01930995]),
    #"ic_7": np.array([1.23544768e-01, 20, 3.33646369e-03]),
    #"ic_8": np.array([0.47693472, 3.044776, 0.05458548]),
    #"ic_9": np.array([2, 2, 0.16722186]),
    #"ic_10": np.array([0.5436901, 2, 0.02115704]),
    #"ic_11": np.array([0.1, 10.40584534, 0])

    # Experiment 1 with LLM
    #"ic_3": np.array([2, 20, 5]),
    #"ic_4": np.array([1.99989144e+00, 1.99999881e+01, 1.32797743e-04]),
    #"ic_5": np.array([0.1, 2, 0.78145139])

    # Experiment 2 with LLM
    #"ic_3": np.array([2, 20, 5]),
    #"ic_4": np.array([0.1, 5.68667756, 2.83686979])

    # Experiment 7 with LLM
    #"ic_3": np.array([2, 20, 3.78366488]),
}

# ============================================================================
# Chemical System Configuration
# ============================================================================
Y_BS = 5
Y_PS = 2

SPECIES = ["B", "Sub", "P"]
STOICH_COEFFS = {"B": 1, "Sub": -1/Y_BS, "P": Y_PS/Y_BS}

# ============================================================================
# Time Configuration
# ============================================================================
TIMESTEPS = 30
TIME = np.linspace(0, 15, TIMESTEPS)
T_SPAN = [0, np.max(TIME)]
T_EVAL = list(TIME)

# ============================================================================
# Data Generation Configuration
# ============================================================================
NOISE_STD = 0.1
