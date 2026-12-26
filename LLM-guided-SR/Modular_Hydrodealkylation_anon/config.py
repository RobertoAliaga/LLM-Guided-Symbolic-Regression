"""
Configuration module for the iterative pipeline.
Contains all global constants and parameters.
"""

import numpy as np

# ============================================================================
# Random Seed
# ============================================================================
np.random.seed(2000)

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
BASE_DIR = "ADOK+LLM/ADoK-S/Results/HoT_Anon/Run4WithLLM/It5"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results/HoT_Anon/Run4WithLLM/Shared"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = False
AIC_VALIDATION_EXPERIMENTS = [1, 2, 3]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    "val_ic_1": np.array([1, 3, 0, 3]),
    "val_ic_2": np.array([1, 8, 2, 0.5]),
    "val_ic_3": np.array([5, 3, 0, 0.5]),
}
VALIDATION_DIR = "ADOK+LLM/ADoK-S/Results/HoT_Anon/Validation"

# Ground truth model for comparison
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "(0.5 * A * B) / (1 + 7 * C + 3 * A)"
GROUND_TRUTH_NUM_PARAMS = 3

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-2
    "ic_1": np.array([1, 8, 2, 3]),
    "ic_2": np.array([5, 8, 0, 0.5]),

    # ===== Anonymised hydrodealkylation of toluene -- ADoK-S =====
 
# Run 101 -- 4 iterations  (run 6)
    #"ic_3": np.array([5, 3, 0.45886838, 0.50000003])
    #"ic_4": np.array([2.03847229, 4.09544354, 1.56157291e-05, 7.63727920e-01])
    #"ic_5": np.array([5, 7.99999899, 0, 3])
 
# Run 102 -- 5 iterations  (run 1)
    #"ic_3": np.array([5, 3, 2, 0.5])
    #"ic_4": np.array([5, 8, 2,  0.64810097])
    #"ic_5": np.array([1.00178869, 3.00223720, 8.94393267e-04, 1.77619008])
    #"ic_6": np.array([4.99996611, 5.05334268, 0.00881086, 2.99994069])
 
# Run 103 -- 5 iterations  (run 9)
    #"ic_3": np.array([5, 3, 2, 0.5])
    #"ic_4": np.array([5, 3.00000018, 1.03896428e-03, 3])
    #"ic_5": np.array([1.77276504, 4.08550623, 1.04424471e-05, 0.5])
    #"ic_6": np.array([1.89494909, 3, 0.36367839, 0.5])
 
# Run 104 -- 6 iterations  (run 3)
    #"ic_3": np.array([5, 3, 2, 3])
    #"ic_4": np.array([1, 8, 2, 0.5])
    #"ic_5": np.array([5, 3, 0, 3])
    #"ic_6": np.array([1.71628796, 4.1589273, 0, 0.76630241])
    #"ic_7": np.array([1, 3, 2.19983133e-10, 2.15753063])
 
# Run 105 -- 6 iterations  (run 5)
    #"ic_3": np.array([4.99999881, 3.00000000, 1.11734574e-04, 5.00003641e-01])
    #"ic_4": np.array([5, 8, 0, 3])
    #"ic_5": np.array([1, 8, 2, 0.5])
    #"ic_6": np.array([5, 8, 2, 1.90168377])
    #"ic_7": np.array([2.55306516, 3.00000021, 3.71428635e-04, 2.86585387])
 
# Run 106 -- 8 iterations  (run 2)
    #"ic_3": np.array([5, 3, 2, 0.5])
    #"ic_4": np.array([5, 8, 2, 0.56792192])
    #"ic_5": np.array([1, 3, 0, 0.5])
    #"ic_6": np.array([5, 3.83024123, 1.31651180e-04, 3])
    #"ic_7": np.array([1, 4.81273552, 0.34254118, 0.5])
    #"ic_8": np.array([4.99999894, 8, 2, 0.55746761])
    #"ic_9": np.array([1.19668582, 3, 0, 1.30610088])
 
# Run 107 -- 11 iterations  (run 8)
    #"ic_3": np.array([5, 3, 0, 3])
    #"ic_4": np.array([5, 3, 2, 0.5])
    #"ic_5": np.array([4.89114215, 5.66534283, 0.00763401, 1.7582628])
    #"ic_6": np.array([1, 3, 4.50996851e-07, 0.5])
    #"ic_7": np.array([1.00000020e+00, 3.00000006e+00, 1.03719285e-07, 5.00000072e-01])
    #"ic_8": np.array([1.00000012, 7.17544874, 1.15234406e-08, 1.37486956])
    #"ic_9": np.array([1.00057666, 7.99999772, 4.64893566e-03, 2.32551646])
    #"ic_10": np.array([1.13938425, 7.90868251, 0, 0.68924715])
    #"ic_11": np.array([5, 8, 2, 0.95075647])
    #"ic_12": np.array([1, 3, 0, 1.27814111])
 
# Run 108 -- 12 iterations  (run 4)
    #"ic_3": np.array([5, 3, 2, 3])
    #"ic_4": np.array([3.39110552, 3.74594977, 1.07746743e-04, 1.38269867])
    #"ic_5": np.array([5, 8, 0, 3])
    #"ic_6": np.array([4.99995502, 3.3746815, 0.30743359, 3])
    #"ic_7": np.array([5, 8, 2, 0.50859756])
    #"ic_8": np.array([5, 3, 1.78603763, 0.5])
    #"ic_9": np.array([1.18463561, 8, 0, 2.46726085])
    #"ic_10": np.array([2.15976365, 8, 0, 1.24567575])
    #"ic_11": np.array([5, 8, 2, 0.61719104])
    #"ic_12": np.array([1, 3, 0, 0.5])
    #"ic_13": np.array([1.00000042, 3, 0, 0.6669138])
 
# Run 109 -- 12 iterations, did not converge  (run 7)
    #"ic_3": np.array([4.99999988, 3.00000000, 1.18372604e-07, 1.93909883])
    #"ic_4": np.array([5, 8, 2, 3])
    #"ic_5": np.array([5, 4.34349504, 0.00652117, 2.84364073])
    #"ic_6": np.array([1, 3, 2, 1.58651908])
    #"ic_7": np.array([4.77924743, 4.43279427, 0, 1.48680625])
    #"ic_8": np.array([4.10144817, 3.54459476, 2, 0.5])
    #"ic_9": np.array([3.51086012, 3, 1.99689711, 2.96886655])
    #"ic_10": np.array([4.99999999, 8, 2, 0.5])
    #"ic_11": np.array([3.218495, 3, 2, 2.58179623])
    #"ic_12": np.array([4.99951694, 5.88639869, 0.07942271, 2.27699777])
    #"ic_13": np.array([1.05746593, 8.00000000, 1.77201835e-03, 2.76451571])
 
# Run 110 -- 12 iterations  (run 10)
    #"ic_3": np.array([4.99998845, 3.58894586, 8.45444654e-05, 2.99996165])
    #"ic_4": np.array([1, 3, 0, 0.5])
    #"ic_5": np.array([1, 8, 4.00449563e-05, 2.73173161])
    #"ic_6": np.array([5, 4.38163482, 2, 0.5])
    #"ic_7": np.array([2.35925651, 3, 2, 3])
    #"ic_8": np.array([4.83363395, 8, 2, 0.58990664])
    #"ic_9": np.array([2.21339453, 8, 2, 3])
    #"ic_10": np.array([5, 7.2145261, 1.37643613, 2.27896187])
    #"ic_11": np.array([3.49700489, 3.35480859, 0.00648132, 2.8560153])
    #"ic_12": np.array([1, 8, 2, 2.52820621])
    #"ic_13": np.array([4.99999655, 4.24914112, 4.07273479e-06, 1.57183680])
 
# ===== Anonymised hydrodealkylation of toluene -- DASyR-LLM =====
 
# Run 111 -- 2 iterations  (run 2)
    #"ic_3": np.array([5, 3.40583421, 1.30052927e-04, 3])
 
# Run 112 -- 2 iterations  (run 10)
    #"ic_3": np.array([5, 3, 0, 1.46536978])
 
# Run 113 -- 3 iterations  (run 7)
    #"ic_3": np.array([5, 3, 0.44588293, 1.1526828])
    #"ic_4": np.array([1.20339004, 7.27924687, 0.93020954, 0.69884328])
 
# Run 114 -- 3 iterations  (run 8, second version)
    #"ic_3": np.array([5, 8, 2, 0.5])
    #"ic_4": np.array([1.06080226, 3.06273572, 0.08623669, 1.69427631])
 
# Run 115 -- 3 iterations  (run 9)
    #"ic_3": np.array([5, 8, 2, 0.5])
    #"ic_4": np.array([1, 3, 2, 3])
 
# Run 116 -- 4 iterations  (run 1)
    #"ic_3": np.array([5, 3, 0.27359253, 0.5])
    #"ic_4": np.array([5, 8, 2, 0.60485161])
    #"ic_5": np.array([4.99920628, 7.99955942, 1.54412322e-03, 3])
 
# Run 117 -- 4 iterations  (run 5)
    #"ic_3": np.array([4.00858665, 3.00000019, 1.44676117e-06, 2.95968839])
    #"ic_4": np.array([5, 3, 2, 0.5])
    #"ic_5": np.array([1, 3, 0, 1.1533124])
 
# Run 118 -- 5 iterations  (run 4)
    #"ic_3": np.array([5, 3, 0, 0.5])
    #"ic_4": np.array([5, 8, 0.49339658, 3])
    #"ic_5": np.array([5, 8, 2, 0.53279851])
    #"ic_6": np.array([1.10112289, 3.10745027, 1.24869100e-03, 5.95927433e-01])
 
# Run 119 -- 5 iterations  (run 6)
    #"ic_3": np.array([5, 3, 0.15599387, 2.09250755])
    #"ic_4": np.array([1.69714908, 3.62372402, 0, 1.07460053])
    #"ic_5": np.array([1, 3, 0.1, 3])
    #"ic_6": np.array([3.48131347, 7.99999987, 0.07206626, 3])
 
# Run 120 -- 6 iterations  (run 3, second version)
    #"ic_3": np.array([5, 3, 0.56844673, 1.49842835])
    #"ic_4": np.array([1, 8, 0.01182972, 0.5])
    #"ic_5": np.array([4.0445577, 8, 0, 2.99999896])
    #"ic_6": np.array([5, 8, 1.57168398, 1.53919418])
    #"ic_7": np.array([4.92175922, 8, 2, 0.5])


}
  
# ============================================================================
# Chemical System Configuration
# ============================================================================
SPECIES = ["A", "B", "C", "D"]
STOICH_COEFFS = {"A": -1, "B": -1, "C": 1, "D": 1}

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
