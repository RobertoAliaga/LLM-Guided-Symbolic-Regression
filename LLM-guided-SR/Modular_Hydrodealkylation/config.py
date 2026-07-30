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
BASE_DIR = f"ADOK+LLM/ADoK-S/Results/HoT/{RUN_NAME}/It{ITERATION_NUMBER}"
SHARED_DATA_DIR = f"ADOK+LLM/ADoK-S/Results/HoT/{RUN_NAME}/Shared"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = False
AIC_VALIDATION_EXPERIMENTS = [1, 2, 3]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    "val_ic_1": np.array([1, 3, 0, 3]),
    "val_ic_2": np.array([1, 8, 2, 0.5]),
    "val_ic_3": np.array([5, 3, 0, 0.5]),
}
VALIDATION_DIR = "ADOK+LLM/ADoK-S/Results/HoT/Validation"

# Ground truth model for comparison
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "(2 * H * T) / (1 + 9 * B + 5 * T)"
GROUND_TRUTH_NUM_PARAMS = 3

# Update ALL_INITIAL_CONDITIONS at each iteration using the initial conditions
# selected from MBDoE after evaluating the two lowest-AIC models.
ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-5
    "ic_1": np.array([1, 8, 2, 3]),
    "ic_2": np.array([5, 8, 0, 0.5]),
    #"ic_3": np.array([1, 3, 0, 0.5]),
    
    # Experiment 1 - Noise 0.1
    #"ic_4": np.array([4.6367585, 8, 2, 0.5])

    # Experiment 2 - Noise 0.1
    #"ic_4": np.array([5, 3.09224476, 1.13758703e-03, 7.03957870e-01])

    # Experiment 3 - Noise 0.1
    #"ic_4": np.array([5,  3,  0,  0.5])

    # Experiment 4 - Noise 0.1
    #"ic_4": np.array([4.64109785, 6.01850359, 1.40811911, 2.53430094]),
    #"ic_5": np.array([4.43863467, 6.60235454, 1.48337059, 1.32074777]),
    #"ic_6": np.array([5, 4.06394078, 2, 0.67055427]),

    # Experiment 8 without LLM
    #"ic_3": np.array([5, 3, 9.9402067e-04, 3]),
    #"ic_4": np.array([1, 4.69072889, 0, 0.5]),
    #"ic_5": np.array([2.16156930, 8, 6.91789194e-04, 2.67501779]),
    #"ic_6": np.array([2.40593465, 3.07305778, 0, 0.7117061]),
    #"ic_7": np.array([5, 8, 2, 3]),
    #"ic_8": np.array([5, 4.21086395, 2, 3])

    # Experiment 9 without LLM
    #"ic_3": np.array([1, 3, 0.01364804, 0.5]),
    #"ic_4": np.array([5, 3.77989745, 0, 3]),
    #"ic_5": np.array([5, 7.84339715, 2, 0.5]),
    #"ic_6": np.array([5, 3, 3.59390421e-04, 2.04293588]),
    #"ic_7": np.array([1.08689938, 3, 1.55786654e-03, 5.00000000e-01]),
    #"ic_8": np.array([1, 3.43885543, 0, 2.92174583]),
    #"ic_9": np.array([2.20310685, 8, 9.17407485e-04, 3])

    # Experiment 10 without LLM
    #"ic_3": np.array([5, 3, 2, 0.5]),
    #"ic_4": np.array([5, 4.65750198, 1.37660226, 2.9483168]),
    #"ic_5": np.array([2.79098285, 3.46617451, 0.95560386, 2.46173131]),
    #ic_6": np.array([5, 4.85405445, 3.34118372e-04, 5.17901678e-01]),
    #"ic_7": np.array([1, 3, 2, 0.5]),
    #"ic_8": np.array([4.95756591, 8, 2, 0.58624616]),
    #"ic_9": np.array([3.37768473, 8, 2, 3]),
    #"ic_10": np.array([1.55734861, 3, 0, 0.85198696])

    # Experiment 11 without LLM
    #"ic_3": np.array([1, 3, 1.06641608e-03, 0.5]),
    #"ic_4": np.array([5, 7.25646655, 2.39106330e-05, 3]),
    #"ic_5": np.array([5, 3, 0, 0.5]),
    #"ic_6": np.array([1, 3, 2, 0.5]),
    #"ic_7": np.array([4.79755258, 3.22278503, 1.2983656, 2.96164983]),
    #"ic_8": np.array([5, 8, 2, 3]),
    #"ic_9": np.array([3.80027422, 5.09023631, 2, 0.5]),
    #"ic_10": np.array([5, 4.20317786, 2, 3]),
    #"ic_11": np.array([1.00594412, 3, 0, 0.5]),
    #"ic_12": np.array([1, 3, 2, 3]),
    #"ic_13": np.array([1, 3, 0, 2.71934462])

    # Experiment 12 without LLM
    #"ic_3": np.array([5, 3, 1.12806648e-04, 2.53516132]),
    #"ic_4": np.array([5, 4.30554023, 2, 3]),
    #"ic_5": np.array([5, 7.7038438, 2, 0.5]),
    #"ic_6": np.array([1, 3, 2, 0.5]),
    #"ic_7": np.array([5, 7.16145057, 1.95025815e-04, 3]),
    #"ic_8": np.array([1.34613522, 3, 0, 0.5]),
    #"ic_9": np.array([1, 3, 2, 3]),
    #"ic_10": np.array([2.30650204, 8, 0.0251792, 0.5]),
    #"ic_11": np.array([5, 8, 2, 3]),
    #"ic_12": np.array([1.50115103, 3, 0, 2.85908167]),
    #"ic_13": np.array([1.95331417, 3, 0, 2.95640713]),
    #"ic_14": np.array([5, 4.67699869, 0, 0.98061119])

    # Exp 5 with LLM
    #"ic_3": np.array([5, 3, 0, 3]),
    #"ic_4": np.array([5, 8, 2, 1.32189433]),
    #"ic_5": np.array([5, 3, 0, 0.5])

    # Exp 6 with LLM
    #"ic_3": np.array([5, 5.2327493, 1.1999706e-04, 3]),
    #"ic_4": np.array([1.50971505, 7.62782855, 0.01927194, 0.94926036]),
    #"ic_5": np.array([5, 3, 0, 3])

    # Exp 7 with LLM
    #"ic_3": np.array([5, 3, 0.01900064, 3]),
    #"ic_4": np.array([2.13318922, 3.93476101, 0.00475484, 1.01011647]),
    #"ic_5": np.array([4.82971666, 3.93573416, 2, 1.81846949]),
    #"ic_6": np.array([5, 8, 2, 0.70802578])

    # Exp 8 with LLM
    #"ic_3": np.array([5, 3, 0.53461313, 2.47602773]),
    #"ic_4": np.array([5, 4.43817898, 2, 0.5]),
    #"ic_5": np.array([1.59784352, 3.00137627, 0, 2.16727523])

    # Exp 9 with LLM
    #"ic_3": np.array([5, 3, 9.80658025e-07, 2.99999538]),
    #"ic_4": np.array([5, 8, 2, 0.5]),
    #"ic_5": np.array([1.90521225, 3.67589761, 0.57537181, 2.53583217]),
    #"ic_6": np.array([3.10732533, 7.69999047, 0.02458778, 2.9998571]),
    #"ic_7": np.array([1.54852788, 3, 6.34627055e-06, 2.98813890])

    # Exp 10 with LLM
    #"ic_3": np.array([2.24787652, 3, 0.05740926, 0.5]),
    #"ic_4": np.array([5, 3, 2, 0.5])

    # Exp 11 with LLM
    "ic_3": np.array([5, 3, 0.43276262, 3]),
    "ic_4": np.array([5, 3, 2, 0.5]),
    "ic_5": np.array([1.55893066, 3.00218464, 8.48219250e-04, 2.38960849]),
    "ic_6": np.array([3.7166933, 7.93933754, 2, 0.9076545])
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
