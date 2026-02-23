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