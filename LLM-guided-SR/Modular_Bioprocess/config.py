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
BASE_DIR = "ADOK+LLM/ADoK-S/Results/Bio/NewRun4WithLLM/It2"
SHARED_DATA_DIR = "ADOK+LLM/ADoK-S/Results/Bio/NewRun4WithLLM/Shared"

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

ALL_INITIAL_CONDITIONS = {
    # Original initial conditions for experiments 1-5
    "ic_1": np.array([1, 8, 1]),
    "ic_2": np.array([0.5, 10, 0]),    

    # Run 061 -- 3 iterations  (old run 25)
    #"ic_3": np.array([0.79186245, 20, 5])
    #"ic_4": np.array([1.91566015, 2.27920224, 1.12613139])
    #"ic_5": np.array([0.05, 2.5, 0])   # extra: the run converged before this experiment was used
 
# Run 062 -- 4 iterations  (new run 3)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([0.1, 18.35182764, 0.33976341])
    #"ic_5": np.array([2, 2, 5])
 
# Run 063 -- 5 iterations  (new run 6)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([0.1, 2, 5])
    #"ic_5": np.array([1.61012065, 2, 5])
    #"ic_6": np.array([0.1, 5.44772086, 4.35080414e-03])
 
# Run 064 -- 7 iterations  (new run 1)
    #"ic_3": np.array([0.68651998, 19.89912454, 4.30087605])
    #"ic_4": np.array([0.1, 19.99999935, 0])
    #"ic_5": np.array([2, 2, 5])
    #"ic_6": np.array([0.1, 4.56678578, 0])
    #"ic_7": np.array([0.17096111, 2.73876364, 4.99476749])
    #"ic_8": np.array([0.11648276, 3.16422085, 0.50118483])
 
# Run 065 -- 8 iterations  (old run 26)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([1.99997545, 19.68904106, 0.02062171])
    #"ic_5": np.array([0.12067178, 11.50178988, 3.88686101])
    #"ic_6": np.array([2, 2, 0])
    #"ic_7": np.array([0.1, 20, 0])
    #"ic_8": np.array([2, 7.65659523, 3.07093151])
    #"ic_9": np.array([0.17352637, 3.0519692, 3.76937959])
 
# Run 066 -- 8 iterations  (old run 27)
    #"ic_3": np.array([0.1, 20, 5])
    #"ic_4": np.array([0.1, 13.05423002, 2.16743132])
    #"ic_5": np.array([2, 2, 0])
    #"ic_6": np.array([0.1, 20, 0])
    #"ic_7": np.array([0.22361784, 5.48469576, 1.2576784])
    #"ic_8": np.array([2, 20, 1.53227694])
    #"ic_9": np.array([0.27943783, 3.71517766, 0])
 
# Run 067 -- 8 iterations  (new run 5)
    #"ic_3": np.array([1.99918518, 2.00000934, 0.00217336])
    #"ic_4": np.array([1.17172603, 8.36913077, 5])
    #"ic_5": np.array([2, 15.59187143,  0.02082668])
    #"ic_6": np.array([0.1, 20, 0.03397254])
    #"ic_7": np.array([0.1, 4.40809302, 1.13874568])
    #"ic_8": np.array([1.72036361e-01, 4.45398845, 5.66609764e-05])
    #"ic_9": np.array([0.1, 1.99957453e+01, 9.02276599e-04])
 
# Run 068 -- 10 iterations  (old run 28)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([1.81500645, 3.01441696, 0.10562311])
    #"ic_5": np.array([0.85720806, 4.68495685, 4.92858492])
    #"ic_6": np.array([0.72638369, 7.38815868, 0.01930995])
    #"ic_7": np.array([1.23544768e-01, 20, 3.33646369e-03])
    #"ic_8": np.array([0.47693472, 3.044776, 0.05458548])
    #"ic_9": np.array([2, 2, 0.16722186])
    #"ic_10": np.array([0.5436901, 2, 0.02115704])
    #"ic_11": np.array([0.1, 10.40584534, 0])
 
# Run 069 -- 10 iterations  (new run 2)
    #"ic_3": np.array([1.22823447, 19.61907459, 0.84632298])
    #"ic_4": np.array([0.1, 12.65042247, 5])
    #"ic_5": np.array([1.38064948, 6.03124192, 1.17211779])
    #"ic_6": np.array([0.52548783, 8.95735135, 5])
    #"ic_7": np.array([0.1, 20, 0])
    #"ic_8": np.array([0.1, 2, 1.88536154e-03])
    #"ic_9": np.array([2, 8.71459962, 5])
    #"ic_10": np.array([2, 2, 0])
    #"ic_11": np.array([0.24333382, 6.51611778, 0])
 
# Run 070 -- 12 iterations  (new run 4)
    #"ic_3": np.array([0.47558217, 8.88683059, 0.14121475])
    #"ic_4": np.array([0.1, 2, 5])
    #"ic_5": np.array([1.99999997, 2, 0])
    #"ic_6": np.array([0.23501528, 17.17729846, 1.21086721])
    #"ic_7": np.array([2, 20, 5])
    #"ic_8": np.array([0.41758299, 3.0503825, 4.44500776])
    #"ic_9": np.array([0.1, 20, 0])
    #"ic_10": np.array([0.35311513, 20, 2.88105818])
    #"ic_11": np.array([0.1, 6.75279311, 0])
    #"ic_12": np.array([0.44816833, 2.36702678, 0.1570363])
    #"ic_13": np.array([0.1, 20, 5])
 
# ===== Bacterial protein production -- DASyR-LLM =====
 
# Run 071 -- 1 iteration  (old run 29)
    # no MBDoE experiments
 
# Run 072 -- 1 iteration  (old run 30)
    # no MBDoE experiments
 
# Run 073 -- 1 iteration  (old run 31)
    # no MBDoE experiments
 
# Run 074 -- 1 iteration  (new run 1)
    # no MBDoE experiments
 
# Run 075 -- 1 iteration  (new run 3)
    # no MBDoE experiments
 
# Run 076 -- 1 iteration  (new run 5)
    # no MBDoE experiments
 
# Run 077 -- 1 iteration  (new run 6)
    # no MBDoE experiments
 
# Run 078 -- 2 iterations  (new run 2)
    #"ic_3": np.array([2, 20, 5])
 
# Run 079 -- 2 iterations  (new run 4)
    #"ic_3": np.array([2, 2, 4.93175295e-04])
 
# Run 080 -- 3 iterations  (old run 32)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([0.1, 5.68667756, 2.83686979])
 
# ===== Ablation -- LLM only, without data =====
 
# Run 121 -- 6 iterations  (old run 33)
    #"ic_3": np.array([1.1397621, 20, 1.50067046])
    #"ic_4": np.array([2, 20, 0])
    #"ic_5": np.array([2, 20, 1.00788026])
    #"ic_6": np.array([1.21694484, 20, 5])
    #"ic_7": np.array([2, 4.64435768, 5 ])
 
# Run 122 -- 12 iterations  (old run 34)
    #"ic_3": np.array([0.7221737, 5.27514825, 0.70007931])
    #"ic_4": np.array([1.99928800, 1.98114144e+01, 8.34743944e-03])
    #"ic_5": np.array([1.99987515, 2.0011709,  0])
    #"ic_6": np.array([1.00052915e-01, 1.98560506e+01, 2.48850561e-04])
    #"ic_7": np.array([2, 20, 0])
    #"ic_8": np.array([2, 1.99999935e+01, 5.67348696e-04])
    #"ic_9": np.array([0.99474385, 3.54062699, 0.46831896])
    #"ic_10": np.array([0.1, 20, 0])
    #"ic_11": np.array([0.1, 20, 8.62948192e-07])
    #"ic_12": np.array([0.53545404, 19.99360885, 0.42363911])
    #"ic_13": np.array([0.22955828, 20, 0.60012308])
 
# Run 123 -- 12 iterations  (Without_data3)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([0.1, 20, 0.654176])
    #"ic_5": np.array([0.60572124, 19.9999815, 1.39946162])
    #"ic_6": np.array([2, 1.99995241e+01, 6.56000134e-07])
    #"ic_7": np.array([2, 20, 0])
    #ic_8": np.array([2, 20, 1.19587205])
    #ic_9": np.array([1.8205572, 2.69218428, 1.15642957])
    #ic_10": np.array([0.1, 3.93492005, 1.06398761])
    #"ic_11": np.array([0.1, 20, 2.19154728e-03])
    #"ic_12": np.array([1.90046646, 20, 5])
    #"ic_13": np.array([0.1, 5.39340365, 1.61215459])
 
# ===== Ablation -- LLM only, with data =====
 
# Run 124 -- 1 iteration  (old run 35)
    # no MBDoE experiments
 
# Run 125 -- 6 iterations  (old run 36)
    #"ic_3": np.array([1.22634026, 9.87339287, 3.58331989])
    #"ic_4": np.array([2, 20, 5])
    #"ic_5": np.array([2, 20, 0])
    #"ic_6": np.array([0.1, 20, 0])
    #"ic_7": np.array([0.73141146, 4.53875073, 2.36557925])
 
# Run 126 -- 7 iterations  (With_data3)
    #"ic_3": np.array([0.10000011, 4.92519703, 5])
    #"ic_4": np.array([2, 20, 1.61007638e-02])
    #"ic_5": np.array([2, 20, 5])
    #"ic_6": np.array([2, 2, 5])
    #"ic_7": np.array([2, 3.99546194, 0.04231386])
    #"ic_8": np.array([2, 1.99931493e+01, 6.64875959e-03])
 
# ===== Ablation -- Reduced-size LLM (Qwen3-8B) =====
 
# Run 127 -- 1 iteration  (ExpSmallLLM5)
    #"ic_3": np.array([2, 2, 0.41123506])   # extra: the run converged before this experiment was used
 
# Run 128 -- 2 iterations  (old run 37)
    #"ic_3": np.array([0.5914507, 20, 5])
 
# Run 129 -- 3 iterations  (old run 38)
    #"ic_3": np.array([1.83702933, 2.0002863, 5])
    #"ic_4": np.array([0.17398646, 17.945895, 4.69853146])
 
# Run 130 -- 3 iterations  (old run 39)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([0.39535082, 3.30429187, 5])
 
# Run 131 -- 5 iterations  (old run 40)
    #"ic_3": np.array([0.34900957, 20, 5])
    #"ic_4": np.array([0.42958492, 3.23520152, 0.00459162])
    #"ic_5": np.array([ 0.25878878, 13.29499045, 4.05554807])
    #"ic_6": np.array([0.1, 7.41676259, 3.03229007])
 
# ===== Ablation -- Less-informed prompt, level 1 =====
 
# Run 132 -- 1 iteration  (Less_Info1_1)
    # no MBDoE experiments
 
# Run 133 -- 1 iteration  (Less_Info1_3)
    # no MBDoE experiments
 
# Run 134 -- 2 iterations  (Less_Info1_5)
    #"ic_3": np.array([2, 20, 5])
 
# Run 135 -- 3 iterations  (Less_Info1_2)
    #"ic_3": np.array([0.1, 20, 5])
    #"ic_4": np.array([1.28769261, 1.99999999e+01, 5.15657444e-03])
 
# Run 136 -- 3 iterations  (Less_Info1_4)
    #"ic_3": np.array([2, 20, 0.25553202])
    #"ic_4": np.array([1.99987887, 2, 0])
 
# ===== Ablation -- Less-informed prompt, level 2 =====
 
# Run 137 -- 1 iteration  (Less_Info2_1)
    # no MBDoE experiments
 
# Run 138 -- 2 iterations  (Less_Info2_2)
    #"ic_3": np.array([0.38052235, 19.14063468, 4.26171527])
 
# Run 139 -- 2 iterations  (Less_Info2_3)
    #"ic_3": np.array([0.22145377, 16.05276965, 3.71277256])
 
# Run 140 -- 4 iterations  (Less_Info2_4)
    #"ic_3": np.array([1.99999885e+00, 1.99853628e+01, 4.96623736e-03])
    #"ic_4": np.array([0.1, 4.62810004, 5])
    #"ic_5": np.array([0.1, 19.99999999, 5])
 
# Run 141 -- 4 iterations  (Less_Info2_5)
    #"ic_3": np.array([2, 2, 0])
    #"ic_4": np.array([1.56091025, 3.52625533, 1.89678896])
    #"ic_5": np.array([0.35507121, 20, 5])
 
# ===== Ablation -- Less-informed prompt, level 3 =====
 
# Run 142 -- 1 iteration  (Less_Info3_1)
    # no MBDoE experiments
 
# Run 143 -- 1 iteration  (Less_Info3_5)
    # no MBDoE experiments
 
# Run 144 -- 2 iterations  (Less_Info3_2)
    #"ic_3": np.array([2, 20, 0.34742006])
 
# Run 145 -- 3 iterations  (Less_Info3_3)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([0.1, 7.82193522, 5])
 
# Run 146 -- 6 iterations  (Less_Info3_4)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([2, 20, 0])
    #"ic_5": np.array([1.64677319, 3.35275254, 0.38757025])
    #"ic_6": np.array([0.1, 4.97989308, 5])
    #"ic_7": np.array([0.44894086, 11.62192513, 3.07059915])
 
# ===== Ablation -- ADoK-S, three SR repetitions =====
 
# Run 147 -- 4 iterations  (MoreSR_2)
    #"ic_3": np.array([0.81802354, 3.10432962, 3.29769407])
    #"ic_4": np.array([0.1, 2, 0.09625246])
    #"ic_5": np.array([0.1, 20, 5])
 
# Run 148 -- 4 iterations  (MoreSR_4)
    #"ic_3": np.array([0.1, 20, 5])
    #"ic_4": np.array([2, 20, 4.97715228e-04])
    #"ic_5": np.array([2, 2, 0.12504978])
 
# Run 149 -- 5 iterations  (MoreSR_1)
    #"ic_3": np.array([2, 2.95871557, 4.9999987])
    #"ic_4": np.array([0.11246854, 20, 5])
    #"ic_5": np.array([0.1, 9.11391194, 1.04597854])
    #"ic_6": np.array([2, 20, 0])
 
# Run 150 -- 9 iterations  (MoreSR_5)
    #"ic_3": np.array([2, 20, 5])
    #"ic_4": np.array([0.10226092, 2, 5])
    #"ic_5": np.array([0.1, 20, 4.23590639e-05])
    #"ic_6": np.array([2, 2, 1.63005055e-03])
    #"ic_7": np.array([2, 5.66227787, 0.40418494])
    #"ic_8": np.array([2, 20, 0.04754606])
    #"ic_9": np.array([0.2227649, 7.8359837, 2.16713724])
    #"ic_10": np.array([0.1, 20, 0])
 
# Run 151 -- 9 iterations  (MoreSR_3)
    #"ic_3": np.array([0.41470817, 4.91995739, 4.35321812])
    #"ic_4": np.array([0.23816726, 19.37448887, 4.81498587])
    #"ic_5": np.array([2, 2, 0.05475656])
    #"ic_6": np.array([0.1, 2, 4.76913047])
    #"ic_7": np.array([0.11910106, 20, 4.12810667])
    #"ic_8": np.array([1.08969104, 3.36757523, 2.10116485])
    #"ic_9": np.array([0.1, 2, 0.00564551])
    #"ic_10": np.array([2, 20, 0.48447082])
 
# ===== Ablation -- No critique =====
 
# Run 152 -- 1 iteration  (No_Critique3)
    # no MBDoE experiments
 
# Run 153 -- 2 iterations  (No_Critique2)
    #"ic_3": np.array([0.1, 20, 0])
 
# Run 154 -- 3 iterations  (No_Critique1)
    #"ic_3": np.array([2, 20, 0])
    #"ic_4": np.array([1.62020508, 6.56345821, 0.00839032])
 
# Run 155 -- 3 iterations  (No_Critique5)
    #"ic_3": np.array([1.61408493, 2, 1.34788421e-03])
    #"ic_4": np.array([0.15987488, 2, 0.11904913])
 
# Run 156 -- 6 iterations  (No_Critique4)
    #"ic_3": np.array([0.38312053, 3.02859516, 2.41594571])
    #"ic_4": np.array([1.74984629, 17.59833318, 0.50349671])
    #"ic_5": np.array([0.15878216, 2.51538327, 3.5191045])
    #"ic_6": np.array([0.23392565, 2, 0])
    #"ic_7": np.array([0.1, 20, 0])

   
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
