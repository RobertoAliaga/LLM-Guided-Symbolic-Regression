"""
Configuration module for the iterative pipeline.
Contains all global constants and parameters.
"""

import numpy as np

# ============================================================================
# Random Seed
# ============================================================================
np.random.seed(2001)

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
BASE_DIR = "ADOK+LLM/ADoK-S/Results/DoNO/NewRun2WithLLM/It5"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results/DoNO/NewRun2WithLLM/Shared"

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

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-2
    "ic_1": np.array([5 , 0, 0]),
    "ic_2": np.array([10, 0, 0]),

    # ===== Decomposition of nitrous oxide -- ADoK-S =====
 
# Run 021 -- 5 iterations  (new run 2)
    #"ic_3": np.array([10, 2, 0.12696752])
    #"ic_4": np.array([0.1, 1.09616195, 1.20551739])
    #"ic_5": np.array([0.1, 0.1, 3])
    #"ic_6": np.array([10, 1.94454966, 3])
 
# Run 022 -- 6 iterations  (old run 9)
    #"ic_3": np.array([0.1, 0.1, 0.1])
    #"ic_4": np.array([1.15203002, 1.46617865, 0.31288874])
    #"ic_5": np.array([10, 2, 0.94897204])
    #"ic_6": np.array([2.41087487, 0.10626278, 2.2762377])
    #"ic_7": np.array([10, 0.10101109,  2.37115026])
    #"ic_8": np.array([2.30189303, 0.21088364, 1.94769963])   # extra: beyond the MBDoE steps of this run
 
# Run 023 -- 6 iterations  (new run 10)
    #"ic_3": np.array([10, 2, 0.63186964])
    #"ic_4": np.array([10, 1.63804903, 3])
    #"ic_5": np.array([0.1, 0.66975623, 0.63699276])
    #"ic_6": np.array([0.17004325, 0.1, 0.630076 ])
    #"ic_7": np.array([0.10168517, 2, 0.1])
 
# Run 024 -- 7 iterations  (new run 9)
    #"ic_3": np.array([10, 2, 1.19449871])
    #"ic_4": np.array([0.1, 0.45726035, 2.26691938])
    #"ic_5": np.array([3.21076142, 0.16530639, 2.7185242])
    #"ic_6": np.array([10, 0.35507974, 0.97650949])
    #"ic_7": np.array([0.53227078, 0.35520527, 0.1])
    #"ic_8": np.array([10, 0.35491694, 0.22479199])
 
# Run 025 -- 8 iterations  (old run 10)
    #"ic_3": np.array([3.57497337, 2, 0.1])
    #"ic_4": np.array([10, 0.11191958, 3])
    #"ic_5": np.array([0.1, 1.09333477, 0.1])
    #"ic_6": np.array([1.32260061, 0.10000045, 1.46531223])
    #"ic_7": np.array([10, 2, 0.13061023])
    #"ic_8": np.array([0.1, 0.1, 0.88962045])
    #"ic_9": np.array([10, 2, 0.1])
    #"ic_10": np.array([0.1, 2, 1.65969449])   # extra: beyond the MBDoE steps of this run
    #"ic_11": np.array([10, 2, 0.12494943])   # extra: beyond the MBDoE steps of this run
    #"ic_12": np.array([0.17504994, 0.1, 2.24024592])   # extra: beyond the MBDoE steps of this run
    #"ic_13": np.array([10, 2, 0.21919149])   # extra: beyond the MBDoE steps of this run
 
# Run 026 -- 11 iterations  (new run 8)
    #"ic_3": np.array([0.1, 0.25417829, 0.23840547])
    #"ic_4": np.array([0.1, 0.1, 1.3402155])
    #"ic_5": np.array([0.12589679, 0.10678941, 0.37920689])
    #"ic_6": np.array([0.67939802, 0.1, 0.29979456])
    #"ic_7": np.array([0.25334257, 0.27056846, 2.52010808])
    #"ic_8": np.array([10, 0.1,  0.61674931])
    #"ic_9": np.array([10, 2, 0.27028876])
    #"ic_10": np.array([2.29428045, 1.55236002, 0.1])
    #"ic_11": np.array([3.83672263, 0.11094878, 0.50234497])
    #"ic_12": np.array([0.99337877, 1.91801532, 2.96521777])
 
# Run 027 -- 12 iterations, did not converge  (old run 11)
    #"ic_3": np.array([10, 2, 3])
    #"ic_4": np.array([3.56414769, 1.31672326, 2.34529597])
    #"ic_5": np.array([0.1, 0.1, 2.88523504])
    #"ic_6": np.array([5.0543353, 0.1, 3])
    #"ic_7": np.array([0.1, 0.1, 0.37573208])
    #"ic_8": np.array([0.1, 0.1, 2.87305932])
    #"ic_9": np.array([2.72561883, 0.32160352, 1.66971558])
    #"ic_10": np.array([3.4556333, 0.1, 0.23211025])
    #"ic_11": np.array([1.5812049, 0.1, 3])
    #"ic_12": np.array([2.20523195, 0.1, 0.87407098])
    #"ic_13": np.array([0.1, 0.1, 1.31017675])
    #"ic_14": np.array([10, 0.1, 0.39679445])   # extra: beyond the MBDoE steps of this run
    #"ic_15": np.array([2.1985215, 0.1, 2.53230663])   # extra: beyond the MBDoE steps of this run
 
# Run 028 -- 12 iterations, did not converge  (old run 12)
    #"ic_3": np.array([10, 2, 3])
    #"ic_4": np.array([0.1, 0.1, 0.1])
    #"ic_5": np.array([6.1221692, 0.55131767, 0.27178931])
    #"ic_6": np.array([0.10000193, 0.57769257, 1.83983689])
    #"ic_7": np.array([0.1, 0.1, 3])
    #"ic_8": np.array([1.45921085, 0.10000053, 1.89714778])
    #"ic_9": np.array([0.89963708, 2, 1.45135879])
    #"ic_10": np.array([10, 2, 0.11985586])
    #"ic_11": np.array([10, 0.1, 0.1])
    #"ic_12": np.array([0.1, 0.1, 0.17634762])
    #"ic_13": np.array([0.17748539, 0.1, 0.45871369])
    #"ic_14": np.array([0.18483379, 0.1, 0.1])   # extra: beyond the MBDoE steps of this run
    #"ic_15": np.array([0.81688163, 2, 0.93814689])   # extra: beyond the MBDoE steps of this run
 
# Run 029 -- 12 iterations, did not converge  (new run 3)
    #"ic_3": np.array([0.32468025, 0.1, 0.99988612])
    #"ic_4": np.array([0.1, 0.1, 0.77750235])
    #"ic_5": np.array([0.96514786, 1.22750485, 0.4920052])
    #"ic_6": np.array([1.43681598, 0.1, 3])
    #"ic_7": np.array([2.65923104, 0.60461063, 0.84582659])
    #"ic_8": np.array([10, 2, 0.90077008])
    #"ic_9": np.array([10, 0.1, 3])
    #"ic_10": np.array([0.1, 0.1, 0.1])
    #"ic_11": np.array([1.4725646, 2, 0.42815106])
    #"ic_12": np.array([0.10003726, 2, 0.1])
    #"ic_13": np.array([10, 2, 0.12774557])
 
# Run 030 -- 12 iterations, did not converge  (new run 7)
    #"ic_3": np.array([0.1, 0.1, 2.92643376])
    #"ic_4": np.array([0.1, 0.1, 0.1])
    #"ic_5": np.array([2.57071383, 1.39466563, 0.34205767])
    #"ic_6": np.array([4.85202287, 0.68429268, 2.13222649])
    #"ic_7": np.array([10, 2, 2.18789032])
    #"ic_8": np.array([0.1, 0.1, 2.26412112])
    #"ic_9": np.array([0.10290843, 0.1, 2.93981031])
    #"ic_10": np.array([0.11318451, 0.1, 0.12544545])
    #"ic_11": np.array([0.12215797, 0.8155688, 2.37431494])
    #"ic_12": np.array([0.16450241, 2, 2.61644328])
    #"ic_13": np.array([10, 2, 0.12790721])
 
# ===== Decomposition of nitrous oxide -- DASyR-LLM =====
 
# Run 031 -- 1 iteration  (old run 13)
    # no MBDoE experiments
 
# Run 032 -- 1 iteration  (new run 3)
    # no MBDoE experiments
 
# Run 033 -- 2 iterations  (old run 14)
    #"ic_3": np.array([0.1, 2, 0.1])
    #"ic_4": np.array([0.1, 0.63616815, 0.1])   # extra: beyond the MBDoE steps of this run
    #"ic_5": np.array([0.25422445, 1.97694651, 0.16793075])   # extra: beyond the MBDoE steps of this run
 
# Run 034 -- 2 iterations  (new run 7)
    #"ic_3": np.array([0.1, 0.20252511, 1.95521014])
 
# Run 035 -- 3 iterations  (old run 15)
    #"ic_3": np.array([10, 2, 3])
    #"ic_4": np.array([0.1, 0.1, 0.1])
 
# Run 036 -- 3 iterations  (new run 4)
    #"ic_3": np.array([10, 2, 0.15988325])
    #"ic_4": np.array([0.13833883, 0.1, 2.99998388])
 
# Run 037 -- 3 iterations  (new run 5)
    #"ic_3": np.array([10, 2, 0.68280061])
    #"ic_4": np.array([10, 0.27739537, 3])
 
# Run 038 -- 4 iterations  (old run 16)
    #"ic_3": np.array([10, 2, 0.13149927])
    #"ic_4": np.array([0.1, 0.43365006, 0.74656489])
    #"ic_5": np.array([0.1, 0.1, 0.61074682])
 
# Run 039 -- 4 iterations  (new run 1)
    #"ic_3": np.array([10, 1.83638624, 3])
    #"ic_4": np.array([0.1, 0.1, 0.87457338])
    #"ic_5": np.array([1.93828288, 0.59016942, 0.31676937])
 
# Run 040 -- 5 iterations  (new run 2)
    #"ic_3": np.array([10, 0.1, 3])
    #"ic_4": np.array([0.1, 0.1, 0.66965644])
    #"ic_5": np.array([3.59969579, 0.1, 0.89458207])
    #"ic_6": np.array([0.26105414, 0.10000829, 0.63019368])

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
