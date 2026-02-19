"##############################################################################"
"######################## COMPLETE WORKFLOW ####################################"
"######################## Step 1-8: Concentrations + Rates #####################"
"##############################################################################"
"""
WORKFLOW:
1) Generación de datos sintéticos
2) Regresión simbólica para encontrar modelo de concentración
3) Optimización de los parámetros de modelos de concentración
4) Selección del modelo de concentración para cada especie, utilizando AIC
5) Cálculo de derivadas en base al modelo de concentración
6) Uso de las derivadas como datos para aplicar regresión simbólica y encontrar un modelo de tasas
7) Optimizar parámetros de modelos de tasas
8) Selección del modelo de tasas en base a su AIC
"""

"##############################################################################"
"######################## Importing important packages ########################"
"##############################################################################"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import pandas as pd
from pysr import PySRRegressor
from sympy import *
import numdifftools as nd
import re
import warnings
import json

# Suppress SymPy deprecation warnings
warnings.filterwarnings('ignore', category=DeprecationWarning, module='sympy')

np.random.seed(1998)


"##############################################################################"
"############# STEP 1: SYNTHETIC DATA GENERATION ##############################"
"##############################################################################"

print("="*70)
print("STEP 1: GENERATING SYNTHETIC DATA")
print("="*70)

# Define the true kinetic model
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

# Setup experimental conditions
species = ['T', 'H', 'B', 'M']
initial_conditions = {
    #"ic_1": np.array([1, 8, 2, 3]),
    #"ic_2": np.array([5, 8, 0, 0.5]),
    #"ic_3": np.array([5, 3, 0, 0.5]),
    #"ic_4": np.array([1, 3, 0, 3]),
    "ic_5": np.array([1, 8, 2, 0.5]),
}

num_exp = len(initial_conditions)
num_species = len(species)

# Generate time grid and noise
timesteps = 30
time = np.linspace(0, 10, timesteps)
t_span = [0, np.max(time)]
STD = 0.2

# Generate synthetic data from kinetic model
in_silico_data = {}
no_noise_data = {}

for i in range(num_exp):
    ic = initial_conditions[f"ic_{i+1}"]
    solution = solve_ivp(kinetic_model, t_span, ic, t_eval=time, method="RK45")
    noise = np.random.normal(0, STD, size=(num_species, timesteps))
    in_silico_data[f"exp_{i+1}"] = np.clip(solution.y + noise, 0, 1e99)
    no_noise_data[f"exp_{i+1}"] = solution.y

print(f"Generated {num_exp} experiments with {num_species} species")
print(f"Timesteps: {timesteps}, Noise level (STD): {STD}\n")


"##############################################################################"
"##### STEP 2-4: SYMBOLIC REGRESSION + OPTIMIZATION + SELECTION FOR ############"
"####################### CONCENTRATION MODELS #################################"
"##############################################################################"

print("="*70)
print("STEPS 2-4: SYMBOLIC REGRESSION ON CONCENTRATIONS")
print("            OPTIMIZATION AND AIC-BASED SELECTION")
print("="*70)

def optimize_sr_equation(equation_str, time_data, concentration_data):
    """
    Extract numeric constants from SR equation and optimize them.
    Handles SymPy expressions from PySR.
    """
    import re
    
    # Convert SymPy expression to callable function
    try:
        from sympy import symbols, lambdify
        t = symbols('x0')
        expr = sympify(equation_str)
        equation_func = lambdify(t, expr, 'numpy')
    except:
        return np.array([]), 1e99
    
    # Find all numeric constants in the equation
    numeric_pattern = r'[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?'
    numeric_matches = re.findall(numeric_pattern, equation_str)
    
    if not numeric_matches:
        # No parameters to optimize, just evaluate
        try:
            predictions = equation_func(time_data)
            SSE = (concentration_data - predictions)**2
            return np.array([]), np.sum(SSE)
        except:
            return np.array([]), 1e99
    
    # Create parameterized equation
    param_equation = equation_str
    for i, match in enumerate(numeric_matches):
        param_equation = param_equation.replace(match, f"c{i}", 1)
    
    def model(t, params):
        try:
            eq = param_equation
            for i, p in enumerate(params):
                eq = eq.replace(f"c{i}", str(float(p)))
            expr = sympify(eq)
            func = lambdify(symbols('x0'), expr, 'numpy')
            predictions = func(t)
            return predictions
        except:
            return np.full_like(t, 1e99, dtype=float)
    
    def sse(params):
        predictions = model(time_data, params)
        if np.any(np.isnan(predictions)) or np.any(np.isinf(predictions)):
            return 1e99
        SSE = (concentration_data - predictions)**2
        return np.sum(SSE)
    
    # Multi-start optimization
    num_params = len(numeric_matches)
    x0 = np.array([float(m) for m in numeric_matches])
    bounds = [(0.0001, 100) for _ in range(num_params)]
    
    best_params = x0
    best_sse = sse(x0)
    
    for _ in range(10):
        try:
            res = minimize(sse, x0, method='L-BFGS-B', bounds=bounds)
            if res.fun < best_sse:
                best_sse = res.fun
                best_params = res.x
        except:
            pass
        x0 = np.random.uniform(0.0001, 100, num_params)
    
    return best_params, best_sse

# Run Symbolic Regression for each species
best_model_conc = {}
sr_concentration_models = {}

for spec_idx, spec_name in enumerate(species):
    print(f"\n--- Symbolic Regression for {spec_name} ---")
    
    y_conc = in_silico_data["exp_1"][spec_idx]
    X_time = time.reshape(-1, 1)
    
    # Run PySR
    model = PySRRegressor(
        niterations=50,
        populations=30,
        population_size=30,
        ncyclesperiteration=100,
        verbosity=0,
        loss="L2DistLoss()",
    )
    
    model.fit(X_time, y_conc, variable_names=["t"])
    
    # Extract equations and evaluate
    equations_df = model.equations_
    equations_df = equations_df.sort_values('loss').reset_index(drop=True)
    
    print(f"   Generated {len(equations_df)} equations by PySR")
    
    all_models = []
    for idx, row in equations_df.iterrows():
        equation_str = row['equation']
        
        try:
            params, eq_sse = optimize_sr_equation(equation_str, time, y_conc)
            num_params = len(params)
            aic = 2 * eq_sse + 2 * num_params
            
            all_models.append({
                'index': idx,
                'equation': equation_str,
                'parameters': params,
                'sse': eq_sse,
                'num_params': num_params,
                'aic': aic,
                'loss': float(row['loss'])
            })
        except Exception as e:
            print(f"     Error processing equation {idx}: {str(e)}")
            continue
    
    print(f"   Successfully optimized {len(all_models)} out of {len(equations_df)} equations")
    
    if len(all_models) == 0:
        print(f"   WARNING: No valid models for {spec_name}!")
        continue
    
    # Sort by AIC
    all_models.sort(key=lambda x: x['aic'])
    
    # Keep top 10 models
    top_n = min(10, len(all_models))
    sr_concentration_models[spec_name] = all_models[:top_n]
    best_model_conc[spec_name] = all_models[0]
    
    print(f"\nTop {top_n} SR models for {spec_name} (sorted by AIC):")
    for rank, model in enumerate(all_models[:top_n], 1):
        print(f"  Rank {rank}: AIC={model['aic']:.6f}, SSE={model['sse']:.6f}, #Params={model['num_params']}")
        print(f"           Eq: {model['equation'][:80]}...")

# Save SR concentration results
print("\n" + "="*70)
print("Saving concentration model results...")
sr_results_to_save = {}
for spec, models_list in sr_concentration_models.items():
    sr_results_to_save[spec] = []
    for model in models_list:
        sr_results_to_save[spec].append({
            'equation': str(model['equation']),
            'parameters': model['parameters'].tolist() if isinstance(model['parameters'], np.ndarray) else model['parameters'],
            'sse': float(model['sse']),
            'aic': float(model['aic']),
            'num_params': int(model['num_params']),
            'loss': float(model['loss']),
        })

output_file = "concentration_models.json"
with open(output_file, 'w') as f:
    json.dump(sr_results_to_save, f, indent=4)
print(f"Saved to: {output_file}\n")


"##############################################################################"
"########## STEP 5: CALCULATE DERIVATIVES FROM BEST CONCENTRATION ############"
"##############################################################################"

print("="*70)
print("STEP 5: CALCULATING DERIVATIVES FROM BEST CONCENTRATION MODELS")
print("="*70)

derivatives_exp1 = {}

for spec_name in species:
    if spec_name not in best_model_conc:
        continue
    
    best_model = best_model_conc[spec_name]
    equation = str(best_model['equation'])
    params = best_model['parameters']
    
    # Replace parameters with optimized values
    param_equation = equation
    for i, p in enumerate(params):
        param_equation = param_equation.replace(f"c{i}", str(p))
    
    # Create function
    def conc_func(t, eq=param_equation):
        eq_eval = eq.replace("x0", str(t))
        try:
            return eval(eq_eval)
        except:
            return np.nan
    
    # Calculate derivatives
    derivatives = np.zeros(timesteps)
    der = nd.Derivative(conc_func, step=1e-6)
    
    for h in range(timesteps):
        try:
            derivatives[h] = der(time[h])
        except:
            derivatives[h] = np.nan
    
    derivatives_exp1[spec_name] = derivatives
    print(f"\n{spec_name}: Derivatives calculated (AIC={best_model['aic']:.6f})")
    print(f"         Eq: {best_model['equation'][:80]}...")


"##############################################################################"
"##### STEP 6-8: SYMBOLIC REGRESSION + OPTIMIZATION + SELECTION FOR ##########"
"############################ RATE MODELS ####################################"
"##############################################################################"

print("\n" + "="*70)
print("STEPS 6-8: SYMBOLIC REGRESSION ON RATES")
print("            OPTIMIZATION AND AIC-BASED SELECTION")
print("="*70)

# Prepare concentration data from exp 1 for rate models
X_concentrations = in_silico_data["exp_1"].T  # Shape: (timesteps, 4)

# Run Symbolic Regression for each species rate
best_model_rates = {}
sr_rate_models = {}

for spec_idx, spec_name in enumerate(species):
    print(f"\n--- Symbolic Regression for {spec_name} rate ---")
    
    y_rates = derivatives_exp1[spec_name]
    
    # Run PySR
    model = PySRRegressor(
        niterations=50,
        populations=30,
        population_size=30,
        ncyclesperiteration=100,
        verbosity=0,
        loss="L2DistLoss()",
    )
    
    model.fit(X_concentrations, y_rates, variable_names=species)
    
    # Extract equations and evaluate
    equations_df = model.equations_
    equations_df = equations_df.sort_values('loss').reset_index(drop=True)
    
    print(f"   Generated {len(equations_df)} equations by PySR")
    
    all_models = []
    for idx, row in equations_df.iterrows():
        equation_str = row['equation']
        
        try:
            params, eq_sse = optimize_sr_equation(equation_str, X_concentrations.flatten(), y_rates)
            num_params = len(params)
            aic = 2 * eq_sse + 2 * num_params
            
            all_models.append({
                'index': idx,
                'equation': equation_str,
                'parameters': params,
                'sse': eq_sse,
                'num_params': num_params,
                'aic': aic,
                'loss': float(row['loss'])
            })
        except Exception as e:
            print(f"     Error processing equation {idx}: {str(e)}")
            continue
    
    print(f"   Successfully optimized {len(all_models)} out of {len(equations_df)} equations")
    
    if len(all_models) == 0:
        print(f"   WARNING: No valid models for {spec_name} rate!")
        continue
    
    # Sort by AIC
    all_models.sort(key=lambda x: x['aic'])
    
    # Keep top 10 models
    top_n = min(10, len(all_models))
    sr_rate_models[spec_name] = all_models[:top_n]
    best_model_rates[spec_name] = all_models[0]
    
    print(f"\nTop {top_n} SR rate models for {spec_name} (sorted by AIC):")
    for rank, model in enumerate(all_models[:top_n], 1):
        print(f"  Rank {rank}: AIC={model['aic']:.6f}, SSE={model['sse']:.6f}, #Params={model['num_params']}")
        print(f"           Eq: {model['equation'][:80]}...")

# Save SR rate results
print("\n" + "="*70)
print("Saving rate model results...")
sr_results_rates = {}
for spec, models_list in sr_rate_models.items():
    sr_results_rates[spec] = []
    for model in models_list:
        sr_results_rates[spec].append({
            'equation': str(model['equation']),
            'parameters': model['parameters'].tolist() if isinstance(model['parameters'], np.ndarray) else model['parameters'],
            'sse': float(model['sse']),
            'aic': float(model['aic']),
            'num_params': int(model['num_params']),
            'loss': float(model['loss']),
        })

output_file_rates = "rate_models.json"
with open(output_file_rates, 'w') as f:
    json.dump(sr_results_rates, f, indent=4)
print(f"Saved to: {output_file_rates}\n")

"##############################################################################"
"######################## FINAL RESULT SUMMARY ################################"
"##############################################################################"

print("="*70)
print("FINAL KINETIC MODEL (System Representation)")
print("="*70)
print("\nBest concentration models (with optimized parameters):")
for spec_name in species:
    if spec_name in best_model_conc:
        model = best_model_conc[spec_name]
        print(f"\n{spec_name}:")
        print(f"  Equation: {model['equation']}")
        print(f"  AIC: {model['aic']:.6f}")
        print(f"  SSE: {model['sse']:.6f}")
        if len(model['parameters']) > 0:
            print(f"  Parameters: {model['parameters']}")

print("\n" + "-"*70)
print("Best rate models (derived from concentration derivatives):")
for spec_name in species:
    if spec_name in best_model_rates:
        model = best_model_rates[spec_name]
        print(f"\nd{spec_name}/dt:")
        print(f"  Equation: {model['equation']}")
        print(f"  AIC: {model['aic']:.6f}")
        print(f"  SSE: {model['sse']:.6f}")
        if len(model['parameters']) > 0:
            print(f"  Parameters: {model['parameters']}")

print("\n" + "="*70)
print("WORKFLOW COMPLETE")
print("="*70)
