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
BASE_DIR = "ADOK+LLM/ADoK-S/Results_original/Bio/ExpSmallLLM4/It3"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results_original/Bio/ExpSmallLLM4/Shared"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = False
AIC_VALIDATION_EXPERIMENTS = [1, 2, 3]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    #"val_ic_1": np.array([1, 3, 0, 3]),
    #"val_ic_2": np.array([1, 8, 2, 0.5]),
    #"val_ic_3": np.array([5, 3, 0, 0.5]),
}
VALIDATION_DIR = "ADOK+LLM/ADoK-S/Results_original/Bio/Validation"

# Ground truth model for comparison
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "0.5 * Sub/(2 + Sub) * (1 - B/(7 + B)) * B"
GROUND_TRUTH_NUM_PARAMS = 3

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-5
    "ic_1": np.array([1, 8, 1]),
    "ic_2": np.array([0.5, 10, 0]),
    #"ic_3": np.array([0.05, 2.5, 0])
    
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
    #"ic_4": np.array([1.91566015, 2.27920224, 1.12613139]),
    #"ic_5": np.array([0.05, 2.5, 0])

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

    # Experiment 1 only LLM
    #"ic_3": np.array([0.7221737, 5.27514825, 0.70007931]),
    #"ic_4": np.array([1.99928800, 1.98114144e+01, 8.34743944e-03]),
    #"ic_5": np.array([1.99987515, 2.0011709,  0]),
    #"ic_6": np.array([1.00052915e-01, 1.98560506e+01, 2.48850561e-04]),
    #"ic_7": np.array([2, 20, 0]),
    #"ic_8": np.array([2, 1.99999935e+01, 5.67348696e-04]),
    #"ic_9": np.array([0.99474385, 3.54062699, 0.46831896]),
    #"ic_10": np.array([0.1, 20, 0]),
    #"ic_11": np.array([0.1, 20, 8.62948192e-07]),
    #"ic_12": np.array([0.53545404, 19.99360885, 0.42363911]),
    #"ic_13": np.array([0.22955828, 20, 0.60012308])

    # Experiment 2 only LLM
    #"ic_3": np.array([1.1397621, 20, 1.50067046]),
    #"ic_4": np.array([2, 20, 0]),
    #"ic_5": np.array([2, 20, 1.00788026]),
    #"ic_6": np.array([1.21694484, 20, 5]),
    #"ic_7": np.array([2, 4.64435768, 5 ])

    # Experiment 4 only LLM
    #"ic_3": np.array([1.22634026, 9.87339287, 3.58331989]),
    #"ic_4": np.array([2, 20, 5]),
    #"ic_5": np.array([2, 20, 0]),
    #"ic_6": np.array([0.1, 20, 0]),
    #"ic_7": np.array([0.73141146, 4.53875073, 2.36557925])

    # Experiment 1 Smaller LLM
    #"ic_3": np.array([0.5914507, 20, 5])

    # Experiment 2 Smaller LLM
    #"ic_3": np.array([0.34900957, 20, 5]),
    #"ic_4": np.array([0.42958492, 3.23520152, 0.00459162]),
    #"ic_5": np.array([ 0.25878878, 13.29499045, 4.05554807]),
    #"ic_6": np.array([0.1, 7.41676259, 3.03229007])

    # Experiment 3 Smaller LLM
    #"ic_3": np.array([1.83702933, 2.0002863, 5]),
    #"ic_4": np.array([0.17398646, 17.945895, 4.69853146])

    # Experiment 4 Smaller LLM
    "ic_3": np.array([2, 20, 5]),
    "ic_4": np.array([0.39535082, 3.30429187, 5])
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
