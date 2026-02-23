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
PARAM_BOUNDS = (-100.0, 100.0)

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
            SSE = (concentration_data - predictions)**2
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
            return np.full_like(time_points, 1e99, dtype=float)
        except Exception as e:
            print(f"    WARNING: Unexpected error evaluating equation: {eq}")
            print(f"    Error: {type(e).__name__}: {e}")
            return np.full_like(time_points, 1e99, dtype=float)
    
    def sse(params):
        predictions = model(time_data, params)
        SSE = (concentration_data - predictions)**2
        return np.sum(SSE)
    
    # Set up optimization
    num_params = len(numeric_matches)
    x0 = np.array([float(m) for m in numeric_matches])  # Use original values as initial guess
    bounds = [PARAM_BOUNDS for _ in range(num_params)]
    
    # Multi-start optimization
    best_params = x0
    best_sse = sse(x0)
    
    for _ in range(10):
        res = minimize(sse, x0, method='L-BFGS-B', bounds=bounds)
        if res.fun < best_sse:
            best_sse = res.fun
            best_params = res.x
        x0 = np.random.uniform(0.1, 10, num_params)
    
    return best_params, best_sse, param_equation, x0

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
        
        print(f"\n{spec_name}: Top {top_n} models (sorted by AIC):")
        print(f"  {'Rank':<5} {'AIC':<12} {'SSE':<12} {'Params':<8}")
        print(f"  {'-'*5} {'-'*12} {'-'*12} {'-'*8}")
        for rank, model in enumerate(all_models[:top_n], 1):
            print(f"  {rank:<5} {model['aic']:<12.6f} {model['sse']:<12.6f} {model['num_params']:<8}")

"##############################################################################"
"############ Plot Best Concentration Models vs Data ##########################"
"##############################################################################"

def evaluate_concentration_model(equation_str, params, time_data):
    # Replace c0, c1, ... in equation with optimized parameters and evaluate.
    eq = str(equation_str)
    for i, p in enumerate(params):
        eq = eq.replace(f"c{i}", str(p))
    eq = eq.replace("exp", "np.exp")

    predictions = np.zeros_like(time_data, dtype=float)
    for idx, t_val in enumerate(time_data):
        try:
            with np.errstate(over='ignore', invalid='ignore'):
                predictions[idx] = eval(eq.replace("t", str(t_val)))
        except Exception:
            predictions[idx] = np.nan
    return predictions

color_1 = ['salmon', 'royalblue', 'darkviolet', 'limegreen']
marker = ['o', 'o', 'o', 'o']

for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    if exp_key not in best_model_conc:
        continue

    output_dir = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}"
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_ylabel("Concentrations (M)", fontsize=12)
    ax.set_xlabel("Time (h)", fontsize=12)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=11)

    for j, spec_name in enumerate(species):
        if spec_name not in best_model_conc[exp_key]:
            continue

        best_model = best_model_conc[exp_key][spec_name]
        y_data = in_silico_data[exp_key][j]
        equation_param = best_model.get('equation_param', best_model['equation'])
        y_pred = evaluate_concentration_model(equation_param, best_model['parameters'], time)

        ax.plot(time, y_data, marker[j], markersize=4, label=spec_name, color=color_1[j])
        ax.plot(time, y_pred, color=color_1[j], linestyle='-')

    ax.grid(alpha=0.5)
    ax.legend(loc='upper right', fontsize=10)

    plot_file = f"{output_dir}/best_concentration_models_vs_data_Exp{exp_num}.png"
    plt.tight_layout()
    plt.savefig(plot_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot_file}")

# Save optimized concentration results to file
import json
import os

for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    
    # Prepare data for JSON serialization (convert numpy arrays to lists)
    optimized_results_to_save = {}
    for spec in species:
        dict_key = f"{exp_key}_{spec}"
        if dict_key in optimized_concentrations:
            optimized_results_to_save[spec] = []
            for model in optimized_concentrations[dict_key]:
                optimized_results_to_save[spec].append({
                    'equation': str(model.get('equation_optimized', model['equation'])),
                    'equation_param': str(model.get('equation_param', model['equation'])),
                    'initial_params': model['initial_params'].tolist() if isinstance(model['initial_params'], np.ndarray) else list(model['initial_params']) if len(model['initial_params']) > 0 else [],
                    'parameters': model['parameters'].tolist() if isinstance(model['parameters'], np.ndarray) else list(model['parameters']) if len(model['parameters']) > 0 else [],
                    'sse': float(model['sse']),
                    'aic': float(model['aic']),
                    'num_params': int(model['num_params']),
                    'index': int(model['index'])
                })
    
    # Create output directory if it doesn't exist
    output_dir = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save to JSON file
    output_file = f"{output_dir}/optimized_concentration_models_Exp{exp_num}.json"
    with open(output_file, 'w') as f:
        json.dump(optimized_results_to_save, f, indent=4)
    
    print(f"\nOptimized concentration models saved to: {output_file}")

"##############################################################################"
"#################### Calculate Derivatives ####################################"
"##############################################################################"

# Calculate derivatives from the best concentration models for each species
derivatives_dict = {}  # Will store derivatives for each experiment

for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    print(f"\nCalculating derivatives for Experiment {exp_num}...")
    
    derivatives_exp = {}
    
    for spec_name in ['T', 'H', 'B', 'M']:
        if exp_key not in best_model_conc or spec_name not in best_model_conc[exp_key]:
            continue
        
        best_model = best_model_conc[exp_key][spec_name]
        equation = str(best_model.get('equation_param', best_model['equation']))
        params = best_model['parameters']
        
        # Replace parameters in equation with their optimized values
        param_equation = equation
        for i, p in enumerate(params):
            param_equation = param_equation.replace(f"c{i}", str(p))
        
        # Create a function for the concentration model
        def conc_func(t_val, eq=param_equation):
            eq_eval = eq.replace("exp", "np.exp").replace("t", str(t_val))
            try:
                with np.errstate(over='ignore', invalid='ignore'):
                    result = eval(eq_eval)
                return result if np.isfinite(result) else np.nan
            except Exception:
                return np.nan
        
        # Calculate derivatives numerically
        derivatives = np.zeros(timesteps)
        
        # Suppress numdifftools warnings for cleaner output
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            der = nd.Derivative(conc_func, step=1e-6)
            
            for h in range(timesteps):
                try:
                    derivatives[h] = der(time[h])
                    if not np.isfinite(derivatives[h]):
                        derivatives[h] = np.nan
                except Exception:
                    derivatives[h] = np.nan
        
        derivatives_exp[spec_name] = derivatives
        print(f"  {spec_name}: Derivatives calculated (AIC={best_model['aic']:.6f})")
    
    derivatives_dict[exp_key] = derivatives_exp

"##############################################################################"
"#################### Save Estimated Derivatives to File #######################"
"##############################################################################"

# Save derivatives to CSV and JSON files for each experiment
for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    if exp_key not in derivatives_dict:
        continue
    
    derivatives_exp = derivatives_dict[exp_key]
    output_dir = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save derivatives to CSV file
    derivatives_df = pd.DataFrame({
        'Time': time,
        'T_derivative': derivatives_exp.get('T', np.full(timesteps, np.nan)),
        'H_derivative': derivatives_exp.get('H', np.full(timesteps, np.nan)),
        'B_derivative': derivatives_exp.get('B', np.full(timesteps, np.nan)),
        'M_derivative': derivatives_exp.get('M', np.full(timesteps, np.nan))
    })
    
    derivatives_output_file = f"{output_dir}/estimated_derivatives_Exp{exp_num}.csv"
    derivatives_df.to_csv(derivatives_output_file, index=False)
    print(f"Estimated derivatives saved to: {derivatives_output_file}")
    
    # Also save as JSON for consistency with other results
    derivatives_json = {
        'Time': time.tolist(),
        'T_derivative': derivatives_exp.get('T', np.full(timesteps, np.nan)).tolist(),
        'H_derivative': derivatives_exp.get('H', np.full(timesteps, np.nan)).tolist(),
        'B_derivative': derivatives_exp.get('B', np.full(timesteps, np.nan)).tolist(),
        'M_derivative': derivatives_exp.get('M', np.full(timesteps, np.nan)).tolist()
    }
    
    derivatives_json_file = f"{output_dir}/estimated_derivatives_Exp{exp_num}.json"
    with open(derivatives_json_file, 'w') as f:
        json.dump(derivatives_json, f, indent=4)
    print(f"Estimated derivatives also saved as JSON: {derivatives_json_file}")

print("\n" + "="*70)
print("STEP 2: Symbolic Regression on RATES (Derivatives)")
print("="*70)

# Create output directories for rate models if they don't exist
for exp_num in EXPERIMENTS_TO_RUN:
    rate_model_dir = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}/Rate Models"
    os.makedirs(rate_model_dir, exist_ok=True)

"##############################################################################"
"•••••••••• Part 1: Define Helper Functions for Rate Optimization •••••••••••"
"##############################################################################"

def optimize_rate_equation(equation_str, concentration_data, derivatives_exp, stoich_coeffs):
    # Extract numeric constants from rate equation and optimize them
    # The equation_str should contain 'T', 'H', 'B', 'M' for concentration variables
    
    import re
    
    # Find all numeric constants in the equation
    numeric_pattern = r'[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?'
    numeric_matches = re.findall(numeric_pattern, equation_str)
    
    def system_sse(rate_pred):
        total_sse = 0.0
        for spec_name, coeff in stoich_coeffs.items():
            if spec_name not in derivatives_exp:
                continue
            target = derivatives_exp[spec_name]
            pred = coeff * rate_pred
            total_sse += np.sum((target - pred) ** 2)
        return total_sse
    
    if not numeric_matches:
        # No parameters to optimize, just evaluate
        try:
            eq_eval = equation_str.replace("exp", "np.exp")
            predictions = evaluate_rate_equation(eq_eval, concentration_data)
            return np.array([]), system_sse(predictions), equation_str, np.array([])
        except Exception as e:
            print(f"    WARNING: Failed to evaluate rate equation with no params: {equation_str}")
            print(f"    Error: {type(e).__name__}: {e}")
            return np.array([]), 1e99, equation_str, np.array([])
    
    # Create parameterized equation by replacing numeric constants with c0, c1, etc.
    param_equation = equation_str
    for i, match in enumerate(numeric_matches):
        param_equation = param_equation.replace(match, f"c{i}", 1)  # Replace first occurrence only
    
    def model(conc_data, params):
        # Evaluate the parameterized equation with current parameters
        eq = param_equation
        for i, p in enumerate(params):
            eq = eq.replace(f"c{i}", str(p))
        
        try:
            eq_eval = eq.replace("exp", "np.exp")
            predictions = evaluate_rate_equation(eq_eval, conc_data)
            return predictions
        except (OverflowError, FloatingPointError) as e:
            # Overflow or invalid float - equation with these parameters is numerically unstable
            return np.full(concentration_data.shape[0], 1e99, dtype=float)
        except Exception as e:
            print(f"    WARNING: Unexpected error evaluating rate equation: {eq}")
            print(f"    Error: {type(e).__name__}: {e}")
            return np.full(concentration_data.shape[0], 1e99, dtype=float)
    
    def sse(params):
        predictions = model(concentration_data, params)
        return system_sse(predictions)
    
    # Set up optimization
    num_params = len(numeric_matches)
    x0 = np.array([float(m) for m in numeric_matches])  # Use original values as initial guess
    bounds = [PARAM_BOUNDS for _ in range(num_params)]
    
    # Multi-start optimization
    best_params = x0
    best_sse = sse(x0)
    
    for _ in range(10):
        res = minimize(sse, x0, method='L-BFGS-B', bounds=bounds)
        if res.fun < best_sse:
            best_sse = res.fun
            best_params = res.x
        x0 = np.random.uniform(0.1, 10, num_params)
    
    return best_params, best_sse, param_equation, x0

def evaluate_rate_equation(equation_str, concentration_data):
    # Evaluate rate equation for all data points
    # concentration_data shape: (timesteps, 4) for [T, H, B, M]
    predictions = np.zeros(concentration_data.shape[0])
    
    for i in range(concentration_data.shape[0]):
        T, H, B, M = concentration_data[i, :]
        eq_eval = equation_str.replace("T", str(T)).replace("H", str(H)).replace("B", str(B)).replace("M", str(M))
        try:
            with np.errstate(over='ignore', invalid='ignore'):  # Suppress warnings for individual points
                predictions[i] = eval(eq_eval)
        except Exception as e:
            predictions[i] = 1e99
    
    return predictions

"##############################################################################"
"Part 2: Symbolic Regression on Rate Equations & Parameter Optimization"
"##############################################################################"

best_model_rate_dict = {}  # Store best model for each experiment

for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    print(f"\n{'='*70}")
    print(f"Processing Experiment {exp_num} - Rate Models")
    print(f"{'='*70}")
    
    # Access derivatives for this experiment
    if exp_key not in derivatives_dict:
        print(f"No derivatives available for {exp_key}")
        continue
    
    derivatives_exp = derivatives_dict[exp_key]
    
    # Prepare data for rate SR: concentrations are input features, derivatives are targets
    # Features: [T, H, B, M] concentrations at each time point
    # Targets: derivatives for each species
    
    # Get concentration data (features)
    X_rate = in_silico_data[exp_key].T  # Shape: (timesteps, 4)
    stoich_coeffs = {'T': -1, 'H': -1, 'B': 1, 'M': 1}
    rate_equations_by_spec = {}
    
    for spec_name in species:
        if spec_name not in derivatives_exp:
            print(f"{spec_name} derivatives not available for {exp_key}")
            continue
        
        Y_rate = derivatives_exp[spec_name].reshape(-1, 1)
        successful = False
        attempts = 0
        while successful is False and attempts < 3:
            try:
                rate_model_dir = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}/Rate Models"
                model_rate = PySRRegressor(
                    niterations=200,
                    binary_operators=["+", "*", "/", "-"],
                    unary_operators=["exp"],
                    model_selection="accuracy",
                    elementwise_loss="loss(x, y) = (x - y)^2",
                    maxsize=12,
                    timeout_in_seconds=300,
                    parsimony=1e-5,
                    run_id=f"rate_{spec_name}_{exp_num}",
                    output_directory=rate_model_dir,
                )
                
                model_rate.fit(X_rate, Y_rate, variable_names=["T", "H", "B", "M"])
                successful = True
            except Exception as e:
                attempts += 1
                print(f"SR failed for rate {spec_name} Exp{exp_num}, attempt {attempts}: {e}")
        
        if not successful:
            print(f"Could not generate rate models for {spec_name} in Experiment {exp_num}")
            continue
        
        # Read rate equations from the hall of fame
        rate_csv = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}/Rate Models/rate_{spec_name}_{exp_num}/hall_of_fame.csv"
        try:
            rate_data = pd.read_csv(rate_csv)
            rate_equations = rate_data["Equation"].values
        except Exception as e:
            print(f"Could not read rate equations from {rate_csv}: {e}")
            rate_equations = []
        
        if len(rate_equations) == 0:
            print(f"No rate equations found for {spec_name}")
            continue
        
        rate_equations_by_spec[spec_name] = rate_equations
    
    if len(rate_equations_by_spec) == 0:
        print(f"No rate equations found for Experiment {exp_num}")
        continue
    
    # Keep track of all rate models with their SSE and AIC values
    all_rate_models = []
    
    for spec_name, rate_equations in rate_equations_by_spec.items():
        for idx, eq in enumerate(rate_equations):
            try:
                # Optimize parameters from SR equation using all derivatives and stoichiometry
                best_params, eq_sse, param_equation, init_params = optimize_rate_equation(
                    str(eq),
                    X_rate,
                    derivatives_exp,
                    stoich_coeffs
                )
                
                optimized_equation = param_equation
                for i, p in enumerate(best_params):
                    optimized_equation = optimized_equation.replace(f"c{i}", str(p))
                
                # Count parameters
                num_params = len(best_params) if len(best_params) > 0 else 0
                
                # Calculate AIC using combined SSE across all species
                n_species = len(derivatives_exp)
                n_data = len(time) * n_species
                aic = 2 * num_params + n_data * np.log(eq_sse / n_data) if eq_sse > 0 else 1e99
                all_rate_models.append({
                    'index': idx,
                    'equation': str(eq),
                    'equation_param': param_equation,
                    'equation_optimized': optimized_equation,
                    'initial_params': init_params,
                    'parameters': best_params,
                    'sse': eq_sse,
                    'num_params': num_params,
                    'aic': aic,
                    'source_species': spec_name
                })
            except Exception as e:
                print(f"    Error on rate equation {spec_name} idx {idx}: {e}")
                continue
    
    if len(all_rate_models) == 0:
        print(f"No valid rate models found")
        continue
    
    # Sort by AIC (best first)
    all_rate_models.sort(key=lambda x: x['aic'])
    
    # Select the best model
    best_model_rate_dict[exp_key] = all_rate_models[0]
    
    print(f"\nRate Equation: Best model (selected by AIC):")
    model = all_rate_models[0]
    print(f"  INDEX = {model['index']}, AIC = {model['aic']:.6f}, SSE = {model['sse']:.6f}, Params = {model['num_params']}")
    print(f"  Source species: {model.get('source_species', 'unknown')}")
    print(f"  Equation: {model.get('equation_optimized', model['equation'])}")
    print(f"\nStoichiometric coefficients:")
    print(f"  T: -1 (reactant)")
    print(f"  H: -1 (reactant)")
    print(f"  B: +1 (product)")
    print(f"  M: +1 (product)")
    
    # Save best rate model to file
    output_dir = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}"
    os.makedirs(output_dir, exist_ok=True)
    
    best_rate_results_to_save = {
        'equation': str(model.get('equation_optimized', model['equation'])),
        'equation_param': str(model.get('equation_param', model['equation'])),
        'initial_params': model['initial_params'].tolist() if isinstance(model['initial_params'], np.ndarray) else list(model['initial_params']) if len(model['initial_params']) > 0 else [],
        'parameters': model['parameters'].tolist() if isinstance(model['parameters'], np.ndarray) else list(model['parameters']) if len(model['parameters']) > 0 else [],
        'sse': float(model['sse']),
        'aic': float(model['aic']),
        'num_params': int(model['num_params']),
        'index': int(model['index']),
        'source_species': model.get('source_species', None),
        'stoichiometric_coefficients': {
            'T': -1,
            'H': -1,
            'B': 1,
            'M': 1
        }
    }
    
    # Save to JSON file
    output_rate_file = f"{output_dir}/best_rate_model_Exp{exp_num}.json"
    with open(output_rate_file, 'w') as f:
        json.dump(best_rate_results_to_save, f, indent=4)
    
    print(f"\nBest rate model (with stoichiometric coefficients) saved to: {output_rate_file}")

print("\n" + "="*70)
print("STEP 3: Create Integrated Rate Model Function")
print("="*70)

def rate_model_function(z0, rate_equation_str, rate_params, t, t_eval):
    """
    Create an ODE system from a single rate equation with stoichiometric coefficients.
    
    Parameters:
    - z0: initial conditions [T, H, B, M]
    - rate_equation_str: the rate equation (single expression)
    - rate_params: optimized parameters for the rate equation
    - t: time span [t_start, t_end]
    - t_eval: time points for evaluation
    
    Returns:
    - sol.y: solution array (species x timesteps)
    
    The rate r is computed from rate_equation_str, then applied with stoichiometric coefficients:
    - dT/dt = -r (reactant, coeff = -1)
    - dH/dt = -r (reactant, coeff = -1)
    - dB/dt = +r (product, coeff = +1)
    - dM/dt = +r (product, coeff = +1)
    """
    # Prepare rate equation with optimized parameters
    eq = str(rate_equation_str)
    for i, p in enumerate(rate_params):
        eq = eq.replace(f"c{i}", str(p))
    eq = eq.replace("exp", "np.exp")
    
    def nest(t, z):
        # Evaluate rate expression
        eq_eval = eq.replace("T", str(z[0])).replace("H", str(z[1])).replace("B", str(z[2])).replace("M", str(z[3]))
        try:
            r = eval(eq_eval)
        except:
            r = 0
        
        # Apply stoichiometric coefficients
        dTdt = -r    # T consumed
        dHdt = -r    # H consumed
        dBdt = r     # B produced
        dMdt = r     # M produced
        dzdt = [dTdt, dHdt, dBdt, dMdt]
        return dzdt
    
    sol = solve_ivp(nest, t, z0, t_eval=t_eval, method="RK45")
    return sol.y, sol.t, sol.status

# Test the integrated rate models with initial conditions
for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    if exp_key not in best_model_rate_dict:
        print(f"\nNo rate model available for Experiment {exp_num}")
        continue
    
    print(f"\nTesting integrated rate model for Experiment {exp_num}:")
    rate_model = best_model_rate_dict[exp_key]
    ic_test = initial_conditions[f"ic_{exp_num}"]
    t_span = [0, np.max(time)]
    y_pred, t_pred, status = rate_model_function(
        ic_test, 
        rate_model.get('equation_param', rate_model['equation']),
        rate_model['parameters'],
        t_span, 
        list(time)
    )
    
    if status == 0:
        print("✓ Rate model executed successfully")
        print(f"  Final concentrations predicted: T={y_pred[0,-1]:.4f}, H={y_pred[1,-1]:.4f}, B={y_pred[2,-1]:.4f}, M={y_pred[3,-1]:.4f}")
    else:
        print(f"✗ Rate model execution returned status: {status}")

    # Plot final ODE model vs data (single plot per experiment)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_ylabel("Concentrations (M)", fontsize=12)
    ax.set_xlabel("Time (h)", fontsize=12)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=11)

    y_data = in_silico_data[exp_key]
    for j, spec_name in enumerate(species):
        ax.plot(time, y_data[j], marker[j], markersize=4, label=f"{spec_name} data", color=color_1[j])
        ax.plot(t_pred, y_pred[j], color=color_1[j], linestyle='-')

    ax.grid(alpha=0.5)
    ax.legend(loc='upper right', fontsize=10)

    output_dir = f"ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Exp{exp_num}"
    os.makedirs(output_dir, exist_ok=True)
    plot_file = f"{output_dir}/final_ode_model_vs_data_Exp{exp_num}.png"
    plt.tight_layout()
    plt.savefig(plot_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {plot_file}")

print("\n" + "="*70)
print("STEP 4: Summary of Best Models")
print("="*70)

for exp_num in EXPERIMENTS_TO_RUN:
    exp_key = f"exp_{exp_num}"
    print(f"\n{'='*70}")
    print(f"EXPERIMENT {exp_num}")
    print(f"{'='*70}")
    
    print(f"\nConcentration Models (one per species, obtained by optimizing SR equations):")
    if exp_key in best_model_conc:
        for spec in ['T', 'H', 'B', 'M']:
            if spec in best_model_conc[exp_key]:
                print(f"  {spec}: AIC={best_model_conc[exp_key][spec]['aic']:.6f}")
                print(f"       Eq: {best_model_conc[exp_key][spec].get('equation_optimized', best_model_conc[exp_key][spec]['equation'])}")
    else:
        print("  (No concentration models available)")
    
    print(f"\nRate Model (single equation for the reaction rate):")
    if exp_key in best_model_rate_dict:
        model = best_model_rate_dict[exp_key]
        print(f"  AIC={model['aic']:.6f}, SSE={model['sse']:.6f}, Params={model['num_params']}")
        print(f"  Eq: {model.get('equation_optimized', model['equation'])}")
        print(f"\n  Applied with stoichiometric coefficients:")
        print(f"    dT/dt = -r,  dH/dt = -r,  dB/dt = +r,  dM/dt = +r")
    else:
        print("  (No rate model available)")

print("\n" + "="*70)
print("WORKFLOW COMPLETE")
print("="*70)
