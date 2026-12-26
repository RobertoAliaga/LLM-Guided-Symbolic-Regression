"""
Configuration module for the iterative pipeline.
Contains all global constants and parameters.
"""

import numpy as np

# ============================================================================
# Random Seed
# ============================================================================
np.random.seed(2004)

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
BASE_DIR = "ADOK+LLM/ADoK-S/Results/SI/NewRun6WithLLM/It1"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results/SI/NewRun6WithLLM/Shared"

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

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-2
    "ic_1": np.array([2 , 0]),
    "ic_2": np.array([10, 1]),

    # ===== Theoretical isomerisation -- ADoK-S =====
 
# Run 041 -- 2 iterations  (old run 17)
    #"ic_3": np.array([0.1, 10])
 
# Run 042 -- 2 iterations  (old run 18)
    #"ic_3": np.array([0.1, 10])
 
# Run 043 -- 2 iterations  (new run 1)
    #"ic_3": np.array([0.27070868, 10])
 
# Run 044 -- 3 iterations  (new run 6)
    #"ic_3": np.array([0.1, 10])
    #"ic_4": np.array([9.09767799, 7.49274361])
 
# Run 045 -- 4 iterations  (old run 19)
    #"ic_3": np.array([0.1, 10])
    #"ic_4": np.array([0.1, 1.97272418])
    #"ic_5": np.array([10, 10])
 
# Run 046 -- 4 iterations  (old run 20)
    #"ic_3": np.array([0.1, 0.16914882])
    #"ic_4": np.array([0.1, 3.77764198])
    #"ic_5": np.array([8.78510725, 10])
 
# Run 047 -- 4 iterations  (new run 4)
    #"ic_3": np.array([0.1, 10])
    #"ic_4": np.array([10, 5.06120397])
    #"ic_5": np.array([10, 10])
 
# Run 048 -- 5 iterations  (new run 3)
    #"ic_3": np.array([0.31835787, 0.10013864])
    #"ic_4": np.array([8.24743502, 0.1])
    #"ic_5": np.array([10, 10])
    #"ic_6": np.array([0.10160528, 10])
 
# Run 049 -- 6 iterations  (new run 2)
    #"ic_3": np.array([0.1, 10])
    #"ic_4": np.array([10, 10])
    #"ic_5": np.array([0.1, 0.24250818])
    #"ic_6": np.array([4.10968456, 0.1])
    #"ic_7": np.array([10, 0.1])
 
# Run 050 -- 8 iterations  (new run 5)
    #"ic_3": np.array([0.1, 10])
    #"ic_4": np.array([10, 0.1])
    #"ic_5": np.array([0.1, 0.1])
    #"ic_6": np.array([10, 10])
    #"ic_7": np.array([4.60579866, 0.47121263])
    #"ic_8": np.array([3.84203313, 5.55605937])
    #"ic_9": np.array([10, 8.48703885])
 
# ===== Theoretical isomerisation -- DASyR-LLM =====
 
# Run 051 -- 1 iteration  (old run 21)
    # no MBDoE experiments
 
# Run 052 -- 1 iteration  (old run 22)
    # no MBDoE experiments
 
# Run 053 -- 1 iteration  (new run 1)
    # no MBDoE experiments
 
# Run 054 -- 1 iteration  (new run 2)
    # no MBDoE experiments
 
# Run 055 -- 1 iteration  (new run 6)
    # no MBDoE experiments
 
# Run 056 -- 2 iterations  (old run 23)
    #"ic_3": np.array([0.1, 10])
 
# Run 057 -- 2 iterations  (new run 4)
    #"ic_3": np.array([0.1, 10])
 
# Run 058 -- 2 iterations  (new run 5)
    #"ic_3": np.array([0.27649616, 9.99999987])
 
# Run 059 -- 3 iterations  (old run 24)
    #"ic_3": np.array([0.1, 10])
    #"ic_4": np.array([10, 7.74196499])
 
# Run 060 -- 4 iterations  (new run 3, second version)
    #"ic_3": np.array([10, 10])
    #"ic_4": np.array([0.1, 10])
    #"ic_5": np.array([0.55321721, 9.76609671])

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
