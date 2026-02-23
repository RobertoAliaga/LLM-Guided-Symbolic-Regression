"##############################################################################"
"######################## Importing important packages ########################"
"##############################################################################"

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import pandas as pd
from pysr import PySRRegressor
from sympy import *
#from scipy.misc import derivative as der
import numdifftools as nd
import re
from scipy.integrate import solve_ivp
import itertools as it 
from time import perf_counter
import matplotlib.cm as cm
from scipy.optimize import minimize
from beecolpy import abc
import os
np.random.seed(1998)
PARAM_BOUNDS = (-30, 30)

"##############################################################################"
"###################### CONFIGURATION - SELECT EXPERIMENTS ####################"
"##############################################################################"

# SELECT WHICH EXPERIMENTS TO RUN
# Option 1: Single experiment (uncomment one)
# EXPERIMENTS_TO_RUN = [1]    # Run only Experiment 1
# EXPERIMENTS_TO_RUN = [7]    # Run only Experiment 7

# Option 2: Multiple experiments (uncomment)
EXPERIMENTS_TO_RUN = [7]    # Change this list to select experiments: [1, 2, 3] or [7] etc.

# Define all available initial conditions
ALL_INITIAL_CONDITIONS = {
    #"ic_1": np.array([1, 8, 2, 3]),
    #"ic_2": np.array([5, 8, 0, 0.5]),
    #"ic_3": np.array([5, 3, 0, 0.5]),
    #"ic_4": np.array([1, 3, 0, 3]),
    #"ic_5": np.array([1, 8, 2, 0.5]),
    
    #"ic_6": np.array([1.94826324, 7.50278396, 1.23241117, 2.50459284]),
    "ic_7": np.array([2.55993151, 5.65413,    0.34092095, 2.33720479])
}

# Create initial conditions dict for selected experiments
initial_conditions = {}
for exp_num in EXPERIMENTS_TO_RUN:
    ic_key = f"ic_{exp_num}"
    if ic_key in ALL_INITIAL_CONDITIONS:
        initial_conditions[ic_key] = ALL_INITIAL_CONDITIONS[ic_key]
    else:
        print(f"Warning: Experiment {exp_num} (ic_{exp_num}) not found in ALL_INITIAL_CONDITIONS")

"##############################################################################"
"####################### Synthetic data from case study #######################"
"##############################################################################"

# Case study
def kinetic_model(t, z):
    k_1 = 2 
    k_2 = 9 
    k_3 = 5
    dTdt = (-1) * ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dHdt = (-1) * ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dBdt = ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dMdt = ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dzdt = [dTdt, dHdt, dBdt, dMdt]
    return dzdt

# Plotting the data given
species = ['T', 'H', 'B', 'M']

num_exp = len(initial_conditions)
num_species = len(species)

timesteps = 30
time = np.linspace(0, 10, timesteps)
t = [0, np.max(time)]
t_eval = list(time)
STD = 0.2
noise = [np.random.normal(0, STD, size = (num_species, timesteps)) for i in range(num_exp)]
in_silico_data = {}
no_noise_data = {}

for i, exp_num in enumerate(EXPERIMENTS_TO_RUN):
    ic_key = f"ic_{exp_num}"
    ic = initial_conditions[ic_key]
    solution = solve_ivp(kinetic_model, t, ic, t_eval = t_eval, method = "RK45")
    in_silico_data[f"exp_{exp_num}"] = np.clip(solution.y + noise[i], 0, 1e99)
    no_noise_data[f"exp_{exp_num}"] = solution.y

print(np.round(time,3))
print(np.round(in_silico_data[f"exp_{EXPERIMENTS_TO_RUN[0]}"],3).tolist())

"##############################################################################"
"###################### Symbolic Regresion Concentration ######################"
"##############################################################################"
# Running symbolic regression and making csv file with best expressions for
# The concentration profiles - an expression dependent on time
# The while loop is to ensure that the algorithm runs until it gets results

for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    for j in range(num_species):
        successful = False
        while successful is False:
            try:
                X = time.reshape(-1, 1)
                Y = in_silico_data[exp_key][j].reshape(-1, 1)

                model = PySRRegressor(
                    niterations = 200,
                    binary_operators = ["+", "*", "/", "-"],
                    unary_operators = ["exp"],
                    model_selection = "accuracy",
                    elementwise_loss = "loss(x, y) = (x - y)^2",
                    maxsize = 9,
                    timeout_in_seconds = 300,
                    parsimony = 1e-5,
                    run_id = f"{species[j]}_{exp_num}",
                    output_directory = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}/SR/",
                )

                model.fit(X, Y, variable_names = ["t"])
                successful = True
            except Exception as e:
                print(f"SR failed for exp {exp_num}, species {j}: {e}")
                break

"##############################################################################"
"###################### Optimize Concentration Profiles ########################"
"##############################################################################"

def optimize_sr_equation(equation_str, time_data, concentration_data):
    # Extract numeric constants from SR equation and optimize them
    # The equation_str should contain 'x0' for time variable
    
    import re
    
    # Find all numeric constants in the equation
    numeric_pattern = r'[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?'
    numeric_matches = re.findall(numeric_pattern, equation_str)
    
    if not numeric_matches:
        # No parameters to optimize, just evaluate
        try:
            eq_eval = equation_str.replace("exp", "np.exp")
            predictions = np.array([eval(eq_eval.replace("t", str(t_val))) for t_val in time_data])
            if not np.all(np.isfinite(predictions)):
                raise ValueError("Non-finite predictions for equation without params")
            SSE = (concentration_data - predictions) ** 2
            return np.array([]), np.sum(SSE), equation_str, np.array([])
        except Exception as e:
            print(f"    WARNING: Failed to evaluate equation with no params: {equation_str}")
            print(f"    Error: {type(e).__name__}: {e}")
            return np.array([]), 1e99, equation_str, np.array([])
    
    # Create parameterized equation by replacing numeric constants with c0, c1, etc.
    param_equation = equation_str
    for i, match in enumerate(numeric_matches):
        param_equation = param_equation.replace(match, f"c{i}", 1)  # Replace first occurrence only
    
    def model(time_points, params):
        # Evaluate the parameterized equation with current parameters
        eq = param_equation
        for i, p in enumerate(params):
            eq = eq.replace(f"c{i}", str(p))
        
        try:
            eq_eval = eq.replace("exp", "np.exp")
            with np.errstate(over='raise', invalid='raise'):
                predictions = np.array([eval(eq_eval.replace("t", str(t_val))) for t_val in time_points])
            return predictions
        except (OverflowError, FloatingPointError) as e:
            # Overflow or invalid float - equation with these parameters is numerically unstable
            raise ValueError(f"Non-finite predictions for equation: {eq}")
        except Exception as e:
            print(f"    WARNING: Unexpected error evaluating equation: {eq}")
            print(f"    Error: {type(e).__name__}: {e}")
            raise
    
    def sse(params):
        predictions = model(time_data, params)
        if not np.all(np.isfinite(predictions)):
            raise ValueError("Non-finite predictions during optimization")
        residuals = concentration_data - predictions
        if not np.all(np.isfinite(residuals)):
            raise ValueError("Non-finite residuals during optimization")
        with np.errstate(over='raise', invalid='raise'):
            SSE = residuals ** 2
        return np.sum(SSE)
    
    # Set up optimization
    num_params = len(numeric_matches)
    x0_init = np.array([float(m) for m in numeric_matches])  # Keep original SR constants
    bounds = [PARAM_BOUNDS for _ in range(num_params)]

    def safe_sse(params):
        try:
            return sse(params), True
        except Exception as e:
            return 1e99, False

    # Multi-start optimization
    best_params = x0_init
    best_sse, ok = safe_sse(x0_init)
    if not ok:
        print("    WARNING: Using initial params due to optimization failure at start")

    for _ in range(10):
        x0_start = np.random.uniform(0.1, 10, num_params)
        try:
            res = minimize(sse, x0_start, method='L-BFGS-B', bounds=bounds)
            if np.isfinite(res.fun) and res.fun < best_sse:
                best_sse = res.fun
                best_params = res.x
        except Exception:
            continue
    
    return best_params, best_sse, param_equation, x0_init

# Optimize concentration models for each species from SR equations
optimized_concentrations = {}
best_model_conc = {}  # Store best model for each species

for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    print(f"\n{'='*70}")
    print(f"Processing Experiment {exp_num} - Concentration Models")
    print(f"{'='*70}")
    
    best_model_conc[exp_key] = {}
    
    for j in range(num_species):
        spec_name = species[j]
        
        if j == 0:
            file_name = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}/SR/{spec_name}_{exp_num}/hall_of_fame.csv"
        elif j == 1:
            file_name = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}/SR/{spec_name}_{exp_num}/hall_of_fame.csv"
        elif j == 2:
            file_name = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}/SR/{spec_name}_{exp_num}/hall_of_fame.csv"
        else:
            file_name = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}/SR/{spec_name}_{exp_num}/hall_of_fame.csv"
        
        # Read SR equations from CSV
        data = pd.read_csv(file_name)
        equations = data["Equation"].values
        pysr_loss = data["Loss"].values  # Get PySR's Loss (MSE from SR)
        
        concentration_obs = in_silico_data[exp_key][j]
        
        # Keep track of all models with their SSE and AIC values
        all_models = []
        
        for idx, eq in enumerate(equations):
            try:
                # Optimize parameters from SR equation using actual concentration data
                best_params, eq_sse, param_equation, init_params = optimize_sr_equation(str(eq), time, concentration_obs)

                optimized_equation = param_equation
                for i, p in enumerate(best_params):
                    optimized_equation = optimized_equation.replace(f"c{i}", str(p))
                
                # Count parameters
                num_params = len(best_params) if len(best_params) > 0 else 0
                
                # Calculate AIC: AIC = 2k + n*ln(SSE/n) where k is number of parameters and n is number of data points
                n_data = len(time)
                aic = 2 * num_params + n_data * np.log(eq_sse / n_data) if eq_sse > 0 else 1e99
                
                all_models.append({
                    'index': idx,
                    'equation': equations[idx],
                    'equation_param': param_equation,
                    'equation_optimized': optimized_equation,
                    'initial_params': init_params,
                    'parameters': best_params,
                    'num_params': num_params,
                    'sse': eq_sse,
                    'aic': aic
                })
            except Exception as e:
                print(f"    Error on equation {idx}: {e}")
                continue
        
        # Sort by AIC (best first)
        all_models.sort(key=lambda x: x['aic'])
        
        # Keep top 10 models
        top_n = min(10, len(all_models))
        optimized_concentrations[f"{exp_key}_{spec_name}"] = all_models[:top_n]
        
        # Select best model (lowest AIC) for derivative calculation
        best_model_conc[exp_key][spec_name] = all_models[0]

        best = best_model_conc[exp_key][spec_name]
        if len(best['initial_params']) > 0:
            delta = best['parameters'] - best['initial_params']
            print(f"  Best {spec_name} param diff: init={best['initial_params']}, opt={best['parameters']}, delta={delta}")
        
        print(f"\n{spec_name}: Top {top_n} models (sorted by AIC):")
        print(f"  {'Rank':<5} {'AIC':<12} {'SSE':<12} {'Params':<8}")
        print(f"  {'-'*5} {'-'*12} {'-'*12} {'-'*8}")
        for rank, model in enumerate(all_models[:top_n], 1):
            print(f"  {rank:<5} {model['aic']:<12.6f} {model['sse']:<12.6f} {model['num_params']:<8}")