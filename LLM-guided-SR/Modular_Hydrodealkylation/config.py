"""
Configuration module for the iterative pipeline.
Contains all global constants and parameters.
"""

import numpy as np

# ============================================================================
# Random Seed
# ============================================================================
np.random.seed(1999)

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
BASE_DIR = "ADOK+LLM/ADoK-S/Results/HoT/NewRun4WithLLM/It3"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results/HoT/NewRun4WithLLM/Shared"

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

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-5
    "ic_1": np.array([1, 8, 2, 3]),
    "ic_2": np.array([5, 8, 0, 0.5]),
    
    # ===== Hydrodealkylation of toluene -- ADoK-S =====
 
# Run 001 -- 3 iterations  (new run 1)
    #"ic_3": np.array([5, 3, 8.92931421e-04, 1.35607109])
    #"ic_4": np.array([1.58725314, 3, 1.31696618e-07, 1.54170544])
 
# Run 002 -- 6 iterations  (new run 5)
    #"ic_3": np.array([5, 3, 0, 3])
    #"ic_4": np.array([1, 7.89897521, 0.89170888, 1.69940577])
    #"ic_5": np.array([5, 8, 4.15406009e-08, 1.62839061])
    #"ic_6": np.array([1.14647186, 8, 0, 3])
    #"ic_7": np.array([2.41140645, 7.85567374, 4.73822217e-03, 1.93184251])
 
# Run 003 -- 7 iterations  (old run 1)
    #"ic_3": np.array([5, 3, 9.9402067e-04, 3])
    #"ic_4": np.array([1, 4.69072889, 0, 0.5])
    #"ic_5": np.array([2.16156930, 8, 6.91789194e-04, 2.67501779])
    #"ic_6": np.array([2.40593465, 3.07305778, 0, 0.7117061])
    #"ic_7": np.array([5, 8, 2, 3])
    #"ic_8": np.array([5, 4.21086395, 2, 3])
 
# Run 004 -- 8 iterations  (old run 2)
    #"ic_3": np.array([1, 3, 0.01364804, 0.5])
    #"ic_4": np.array([5, 3.77989745, 0, 3])
    #"ic_5": np.array([5, 7.84339715, 2, 0.5])
    #"ic_6": np.array([5, 3, 3.59390421e-04, 2.04293588])
    #"ic_7": np.array([1.08689938, 3, 1.55786654e-03, 5.00000000e-01])
    #"ic_8": np.array([1, 3.43885543, 0, 2.92174583])
    #"ic_9": np.array([2.20310685, 8, 9.17407485e-04, 3])
 
# Run 005 -- 8 iterations  (new run 2)
    #"ic_3": np.array([5, 3, 0.82928397, 3])
    #"ic_4": np.array([1, 8, 2, 0.5])
    #"ic_5": np.array([5, 4.45141648, 2, 1.90214551])
    #"ic_6": np.array([5, 8, 2, 0.82530293])
    #"ic_7": np.array([3.51629551, 5.0747411, 0.04856591, 2.55753286])
    #"ic_8": np.array([5, 8, 2, 0.72272116])
    #"ic_9": np.array([4.99345704, 3.88677009, 0.00947453, 2.63361118])
 
# Run 006 -- 8 iterations  (new run 4)
    #"ic_3": np.array([5, 8, 2, 1.04404338])
    #"ic_4": np.array([5, 3.00788461, 0.00759889, 1.05284525])
    #"ic_5": np.array([1, 7.99999995, 0.01518618, 0.80106036])
    #"ic_6": np.array([4.99999933, 8, 0, 3])
    #"ic_7": np.array([1, 7.99999570, 8.07860406e-04, 2.77319827])
    #"ic_8": np.array([4.3236306, 6.54880788, 1.99970316, 0.96270122])
    #"ic_9": np.array([2.74634687, 4.50851863, 2.73867377e-03, 5.97221963e-01])
    #"ic_10": np.array([2.19836725, 3.33166936, 0.01102004, 3])
    #"ic_11": np.array([1.40046292, 3.00172822, 6.90232650e-04, 1.34160802])
 
# Run 007 -- 9 iterations  (old run 3)
    #"ic_3": np.array([5, 3, 2, 0.5])
    #"ic_4": np.array([5, 4.65750198, 1.37660226, 2.9483168])
    #"ic_5": np.array([2.79098285, 3.46617451, 0.95560386, 2.46173131])
    #"ic_6": np.array([5, 4.85405445, 3.34118372e-04, 5.17901678e-01])
    #"ic_7": np.array([1, 3, 2, 0.5])
    #"ic_8": np.array([4.95756591, 8, 2, 0.58624616])
    #"ic_9": np.array([3.37768473, 8, 2, 3])
    #"ic_10": np.array([1.55734861, 3, 0, 0.85198696])
 
# Run 008 -- 11 iterations  (new run 3)
    #"ic_3": np.array([1.36699044, 8, 0.20063271, 0.71150717])
    #"ic_4": np.array([1.93116528, 3.35869178, 1.11256109e-06, 3])
    #"ic_5": np.array([5, 3, 2, 0.71069882])
    #"ic_6": np.array([1.30581847, 3.00000141, 0, 0.5])
    #"ic_7": np.array([1.37061342, 8, 0, 0.5])
    #"ic_8": np.array([1.47470043, 4.12150357, 0.0177507, 0.5])
    #"ic_9": np.array([5, 8, 2, 0.52153448])
    #"ic_10": np.array([2.84960089, 3.15038083, 2.63878215e-04, 5.35486349e-01])
    #"ic_11": np.array([4.99999992, 7.99998215, 0.0102478, 2.89982545])
    #"ic_12": np.array([5, 4.79333966, 2, 0.51843955])
 
# Run 009 -- 11 iterations  (new run 6)
    #"ic_3": np.array([1.00001771, 3.63538322, 1.29251316e-04, 5.00001950e-01])
    #"ic_4": np.array([1, 3.81500469, 0.93307821, 0.5])
    #"ic_5": np.array([4.99999768, 3.00000075, 3.18937807e-06, 2.11913751])
    #"ic_6": np.array([2.19770692, 3.16916293, 0.02398161, 2.88672961])
    #"ic_7": np.array([4.99422195, 7.54486135, 1.8008202, 2.71183346])
    #"ic_8": np.array([4.23176143, 7.12940409, 0.39095324, 1.26699654])
    #"ic_9": np.array([5, 7.4006157, 2, 2.16797985])
    #"ic_10": np.array([5, 7.95914414, 2, 0.8187316])
    #"ic_11": np.array([1.75131827, 3.05649149, 0.02183929, 2.71277265])
    #"ic_12": np.array([4.82426756, 6.7192882, 1.39024201, 0.53693288])
 
# Run 010 -- 12 iterations  (old run 4)
    #"ic_3": np.array([1, 3, 1.06641608e-03, 0.5])
    #"ic_4": np.array([5, 7.25646655, 2.39106330e-05, 3])
    #"ic_5": np.array([5, 3, 0, 0.5])
    #"ic_6": np.array([1, 3, 2, 0.5])
    #"ic_7": np.array([4.79755258, 3.22278503, 1.2983656, 2.96164983])
    #"ic_8": np.array([5, 8, 2, 3])
    #"ic_9": np.array([3.80027422, 5.09023631, 2, 0.5])
    #"ic_10": np.array([5, 4.20317786, 2, 3])
    #"ic_11": np.array([1.00594412, 3, 0, 0.5])
    #"ic_12": np.array([1, 3, 2, 3])
    #"ic_13": np.array([1, 3, 0, 2.71934462])
 
# ===== Hydrodealkylation of toluene -- DASyR-LLM =====
 
# Run 011 -- 1 iteration  (new run 1)
    # no MBDoE experiments
 
# Run 012 -- 2 iterations  (new run 2)
    #"ic_3": np.array([4.9125591, 3, 1.9817261, 0.50000052])
 
# Run 013 -- 3 iterations  (old run 5)
    #"ic_3": np.array([2.24787652, 3, 0.05740926, 0.5])
    #"ic_4": np.array([5, 3, 2, 0.5])
 
# Run 014 -- 3 iterations  (new run 4)
    #"ic_3": np.array([5, 8, 2, 3])
    #"ic_4": np.array([1.66265911, 3, 7.20494818e-10, 2.58029925])
 
# Run 015 -- 3 iterations  (new run 6)
    #"ic_3": np.array([5, 3, 0.27551345, 3])
    #"ic_4": np.array([5, 5.0155292, 2, 0.5])
 
# Run 016 -- 4 iterations  (old run 6)
    #"ic_3": np.array([5, 3, 0.53461313, 2.47602773])
    #"ic_4": np.array([5, 4.43817898, 2, 0.5])
    #"ic_5": np.array([1.59784352, 3.00137627, 0, 2.16727523])
 
# Run 017 -- 4 iterations  (new run 5)
    #"ic_3": np.array([5, 3, 0.34705967, 2.94230068])
    #"ic_4": np.array([1.82476872, 8, 0.01158974, 2.99895792])
    #"ic_5": np.array([1, 3, 0, 0.5])
 
# Run 018 -- 5 iterations  (old run 7)
    #"ic_3": np.array([5, 3, 0.01900064, 3])
    #"ic_4": np.array([2.13318922, 3.93476101, 0.00475484, 1.01011647])
    #"ic_5": np.array([4.82971666, 3.93573416, 2, 1.81846949])
    #"ic_6": np.array([5, 8, 2, 0.70802578])
 
# Run 019 -- 6 iterations  (old run 8)
    #"ic_3": np.array([5, 3, 9.80658025e-07, 2.99999538])
    #"ic_4": np.array([5, 8, 2, 0.5])
    #"ic_5": np.array([1.90521225, 3.67589761, 0.57537181, 2.53583217])
    #"ic_6": np.array([3.10732533, 7.69999047, 0.02458778, 2.9998571])
    #"ic_7": np.array([1.54852788, 3, 6.34627055e-06, 2.98813890])
 
# Run 020 -- 6 iterations  (new run 3)
    #"ic_3": np.array([5, 3, 0.42280655, 2.12482652])
    #"ic_4": np.array([1, 7.00915083, 1.28093210e-04, 5])
    #"ic_5": np.array([5, 5.19250354, 2, 0.6633814])
    #"ic_6": np.array([2.55091437, 3, 0 ,3])
    #"ic_7": np.array([4.99931152, 7.99931021, 0.01062269, 2.90725791])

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
