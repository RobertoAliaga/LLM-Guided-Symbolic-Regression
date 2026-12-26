"""
Rate models module.
Handles rate equation symbolic regression, parameter optimization, and model building.
"""

import json
import os
import re
from collections import Counter
from time import perf_counter

import numpy as np
from pysr import PySRRegressor
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from config import (
    BASE_DIR,
    SPECIES,
    STOICH_COEFFS,
    TIME,
    T_SPAN,
    T_EVAL,
    PARAM_BOUNDS,
    STEP8_MAX_SOLVE_SECONDS,
    STEP7_MAX_SOLVE_SECONDS,
    STEP7_COARSE_MAX_SOLVE_SECONDS,
    STEP7_COARSE_TIME_STRIDE,
    STEP7_PRESCREEN_FACTOR,
)
from helpers import read_equation_strings, derivative_to_rate_equation


def run_rate_sr(experiments, in_silico_data, derivatives_dict):
    """
    Run symbolic regression on rate equations using global concatenated data.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    in_silico_data : dict
        Dictionary of concentration data
    derivatives_dict : dict
        Dictionary of computed derivatives
    """
    exp_keys = [f"exp_{exp_num}" for exp_num in experiments if f"exp_{exp_num}" in derivatives_dict]
    if not exp_keys:
        return

    rate_model_dir = f"{BASE_DIR}/Global/Rate Models"
    os.makedirs(rate_model_dir, exist_ok=True)

    X_rate_all = np.vstack([in_silico_data[exp_key].T for exp_key in exp_keys])

    for spec in SPECIES:
        y_blocks = [
            derivatives_dict[exp_key][spec].reshape(-1, 1)
            for exp_key in exp_keys
            if spec in derivatives_dict[exp_key]
        ]
        if not y_blocks:
            continue

        Y_rate_all = np.vstack(y_blocks)
        successful = False
        attempts = 0

        while not successful and attempts < 3:
            try:
                model_rate = PySRRegressor(
                    niterations=1000,
                    binary_operators=["+", "*", "/", "-"],
                    unary_operators=["sqrt"],
                    model_selection="accuracy",
                    elementwise_loss="loss(x, y) = (x - y)^2",
                    maxsize=25,
                    timeout_in_seconds=300,
                    parsimony=1e-5,
                    run_id=f"rate_{spec}_global",
                    output_directory=rate_model_dir,
                )

                model_rate.fit(X_rate_all, Y_rate_all, variable_names=["A", "B", "C"])
                successful = True
            except Exception as e:
                attempts += 1
                print(f"Global SR failed for rate {spec}, attempt {attempts}: {e}")


def evaluate_rate_equation(equation_str, concentration_data):
    """
    Evaluate rate equation at given concentration data.
    
    Parameters:
    -----------
    equation_str : str
        Rate equation string
    concentration_data : array-like
        Concentration data [N, len(SPECIES)] where columns correspond to SPECIES
    
    Returns:
    --------
    array-like
        Predictions for the rate
    """
    predictions = np.zeros(concentration_data.shape[0])

    for i in range(concentration_data.shape[0]):
        # Unpack concentrations according to SPECIES
        conc_values = concentration_data[i, :]
        eq_eval = equation_str
        for j, spec in enumerate(SPECIES):
            eq_eval = eq_eval.replace(spec, str(conc_values[j]))
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                predictions[i] = eval(eq_eval)
        except Exception:
            predictions[i] = 1e99

    return predictions


def simulate_concentrations_from_rate(
    equation_str,
    observed_concentrations,
    stoich_coeffs,
    initial_condition=None,
):
    """
    Simulate concentration profiles by integrating rate equation ODE.
    
    Parameters:
    -----------
    equation_str : str
        Rate equation
    observed_concentrations : array-like
        Observed concentration data
    stoich_coeffs : dict
        Stoichiometric coefficients
    initial_condition : array-like
        Initial condition for integration
    
    Returns:
    --------
    array-like
        Predicted concentrations
    """
    z0 = np.array(initial_condition, dtype=float) if initial_condition is not None else observed_concentrations[:, 0]
    eq_eval = equation_str.replace("exp", "np.exp").replace("sqrt", "np.sqrt")
    time_start = perf_counter()

    def ode_system(t, z):
        try:
            rate_val = eval(eq_eval, {"np": np}, {"A": z[0], "B": z[1], "C": z[2]})
            if not np.isfinite(rate_val):
                raise FloatingPointError("Non-finite rate")
        except Exception:
            rate_val = 1e20

        return [stoich_coeffs[spec] * rate_val for spec in SPECIES]

    def timeout_event(t, z):
        return STEP8_MAX_SOLVE_SECONDS - (perf_counter() - time_start)

    timeout_event.terminal = True

    try:
        solution = solve_ivp(
            ode_system,
            T_SPAN,
            z0,
            t_eval=T_EVAL,
            method="BDF",
            events=timeout_event,
        )
        if solution.status == 1 and (perf_counter() - time_start) >= STEP8_MAX_SOLVE_SECONDS:
            return np.full_like(observed_concentrations, 1e20, dtype=float)
        if (not solution.success) or solution.y.shape != observed_concentrations.shape:
            return np.full_like(observed_concentrations, 1e20, dtype=float)
        return np.clip(solution.y, 0, 1e99)
    except Exception:
        return np.full_like(observed_concentrations, 1e20, dtype=float)


def SR_model_global(z0, equation_code, t_span, t_eval_d, params=None, timeout_seconds=STEP7_MAX_SOLVE_SECONDS):
    """Simulate ODE with SR model - similar to Parameter_estimation.py SR_model.
    
    Args:
        z0: Initial condition
        equation_code: Compiled equation code
        t_span: Time span [t_start, t_end]
        t_eval_d: Time points to evaluate
        params: Parameters as array
        timeout_seconds: Per-ODE wall-clock timeout in seconds
    """
    if params is None:
        params = np.array([])
    else:
        params = np.asarray(params, dtype=float)

    time_start = perf_counter()

    def timeout_event(t, z):
        return timeout_seconds - (perf_counter() - time_start)

    timeout_event.terminal = True
    timeout_event.direction = -1

    def nest(t, z):
        p = params
        if not np.all(np.isfinite(z)) or np.max(np.abs(z)) > 1e6:
            raise FloatingPointError("State exploded")
        rate = eval(equation_code, {"np": np}, {"z": z, "p": p})
        if not np.isfinite(rate) or abs(rate) > 1e6:
            raise FloatingPointError("Rate exploded")
        dAdt = (-0.5) * rate
        dBdt = (-1) * rate
        dCdt = (1) * rate
        dzdt = [dAdt, dBdt, dCdt]
        return dzdt

    sol = solve_ivp(
        nest,
        t_span,
        z0,
        method="RK45",
        t_eval=t_eval_d,
        events=timeout_event,
        rtol=1e-3,
        atol=1e-6,
    )
    if sol.status == 1 and (perf_counter() - time_start) >= timeout_seconds:
        raise TimeoutError("Step 7 ODE solve timed out")
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message if hasattr(sol, 'message') else 'unknown error'}")
    return sol.y


def parameterize_rate_equation(equation):
    """
    Replace numeric literals in rate equation with p[0], p[1], etc.
    
    Parameters:
    -----------
    equation : str
        Equation string
    
    Returns:
    --------
    tuple
        (parameterized_equation, initial_guess_array)
    """
    numeric_pattern = re.compile(r"([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)")
    initial_guess = []

    def replace_numeric(match):
        idx = len(initial_guess)
        initial_guess.append(float(match.group(1)))
        return f"p[{idx}]"

    parameterized = numeric_pattern.sub(replace_numeric, equation)
    return parameterized, np.array(initial_guess, dtype=float)


def optimize_rate_equation_global(equation_str, exp_conc_data, derivatives_dict, stoich_coeffs, experiments, in_silico_data, initial_conditions):
    """Optimize rate equation parameters globally via ODE integration with multistart.
    
    Uses ODE integration (like Parameter_estimation.py) with adaptive multistart iterations.
    The equation is compiled once and reused for efficiency.
    
    Adaptive strategy based on number of parameters:
    - 1-3 params: 5 multistart iterations, maxiter=40
    - 4 params: 3 multistart iterations, maxiter=25
    - 5+ params: SKIP optimization (too expensive, use initial params)

    Extra acceleration safeguards:
    - Coarse pre-screening on sparse time grid before full multistart
    - Per-solve timeout protection to avoid hanging on pathological starts
    - maxfun cap for each L-BFGS-B run
    """
    parameterized_eq, initial_guess = parameterize_rate_equation(equation_str)

    if initial_guess.size == 0:
        return np.array([]), 0, equation_str, np.array([])

    num_params = len(initial_guess)
    
    # Adaptive optimization settings based on parameter count
    if num_params >= 5:
        print(f"      WARNING: Model has {num_params} parameters (≥5). Skipping optimization (too expensive).")
        print(f"      Using initial parameters without optimization.")
        # Return with initial parameters, no optimization
        return initial_guess, 0, parameterized_eq, initial_guess
    elif num_params == 4:
        multistart_iterations = 3
        maxiter = 25
        strategy = "REDUCED (4 params)"
    else:  # 1-3 params
        multistart_iterations = 5
        maxiter = 40
        strategy = "FULL (≤3 params)"

    maxfun = max(24, 10 * (num_params + 1))
    
    print(f"      Optimizing model with {num_params} parameters | Strategy: {strategy}")
    print(f"      Settings: multistart={multistart_iterations}, maxiter={maxiter}, maxfun={maxfun}")
    print(f"      Initial params: {initial_guess}")

    # Prepare equation for evaluation: replace species with z indices
    equation_for_eval = (
        str(parameterized_eq)
        .replace("A", "z[0]")
        .replace("B", "z[1]")
        .replace("C", "z[2]")
        .replace("exp", "np.exp")
        .replace("sqrt", "np.sqrt")
        .replace("square", "np.square")
    )
    # Compile equation ONCE for efficiency
    equation_code = compile(equation_for_eval, "<parameterized_rate_model>", "eval")

    scale = np.maximum(np.abs(initial_guess), 1.0)
    lower_bound = initial_guess - 10 * scale
    upper_bound = initial_guess + 10 * scale
    bounds = [(lower_bound[i], upper_bound[i]) for i in range(len(initial_guess))]

    coarse_indices = np.arange(0, len(TIME), STEP7_COARSE_TIME_STRIDE)
    if coarse_indices[-1] != len(TIME) - 1:
        coarse_indices = np.append(coarse_indices, len(TIME) - 1)
    coarse_time = TIME[coarse_indices]
    
    # Define SSE function that uses compiled equation code
    def simulate_with_params(params, t_eval_points=TIME, obs_indices=None, solve_timeout=STEP7_MAX_SOLVE_SECONDS):
        """Simulate ODE and compute SSE - uses pre-compiled equation code."""
        params_arr = np.asarray(params, dtype=float)
        penalty = 1e8 + 1e3 * float(np.sum(params_arr**2))

        if not np.all(np.isfinite(params_arr)):
            return penalty

        total_sse = 0.0

        for exp_num in experiments:
            exp_key = f"exp_{exp_num}"
            ic_key = f"ic_{exp_num}"

            if exp_key not in in_silico_data or ic_key not in initial_conditions:
                continue

            observed = in_silico_data[exp_key]
            ic = initial_conditions[ic_key]
            observed_eval = observed if obs_indices is None else observed[:, obs_indices]

            try:
                predicted = SR_model_global(
                    ic,
                    equation_code,
                    [0, 10],
                    t_eval_points,
                    params_arr,
                    timeout_seconds=solve_timeout,
                )
            except Exception:
                return penalty

            if predicted.shape != observed_eval.shape or not np.all(np.isfinite(predicted)):
                return penalty

            total_sse += np.sum((observed_eval - predicted) ** 2)

            if not np.isfinite(total_sse) or total_sse > penalty:
                return penalty

        if not np.isfinite(total_sse):
            return penalty
        return total_sse

    best_params = initial_guess.copy()
    best_sse = simulate_with_params(best_params)
    baseline_sse = float(best_sse)

    print(f"      Baseline SSE (initial params): {baseline_sse:.6e}")

    # Build a larger random pool, then keep only the best starts using a coarse objective.
    prescreen_candidates = [initial_guess.copy()]
    extra_candidates = max(multistart_iterations * STEP7_PRESCREEN_FACTOR - 1, 0)
    for _ in range(extra_candidates):
        prescreen_candidates.append(np.random.uniform(lower_bound, upper_bound))

    prescreen_scores = []
    for candidate in prescreen_candidates:
        score = simulate_with_params(
            candidate,
            t_eval_points=coarse_time,
            obs_indices=coarse_indices,
            solve_timeout=STEP7_COARSE_MAX_SOLVE_SECONDS,
        )
        prescreen_scores.append((float(score), candidate))

    prescreen_scores.sort(key=lambda item: item[0])
    selected_starts = [item[1] for item in prescreen_scores[:multistart_iterations]]

    best_coarse = prescreen_scores[0][0] if prescreen_scores else np.nan
    print(
        f"      Prescreen: {len(prescreen_candidates)} starts evaluated on coarse grid "
        f"(best coarse SSE={best_coarse:.6e})"
    )

    # Adaptive multistart optimization
    for i, x0 in enumerate(selected_starts):
        x0_arr = np.asarray(x0, dtype=float)
        start_sse = simulate_with_params(x0_arr)

        if not np.isfinite(start_sse) or start_sse >= 1e8:
            print(f"        Start {i+1}/{multistart_iterations}: skipped (penalized in full objective)")
            continue

        try:
            res = minimize(
                simulate_with_params, 
                x0_arr, 
                method="L-BFGS-B", 
                bounds=bounds,
                options={
                    "maxiter": maxiter,
                    "maxfun": maxfun,
                    "ftol": 1e-6,
                    "gtol": 1e-5,
                    "eps": 1e-4,
                    "maxls": 20,
                }
            )
            if np.isfinite(res.fun) and res.fun < best_sse:
                best_sse = res.fun
                best_params = res.x.copy()
                print(f"        Start {i+1}/{multistart_iterations}: SSE improved to {res.fun:.6e}")
            else:
                print(f"        Start {i+1}/{multistart_iterations}: no improvement (SSE={res.fun:.6e})")
        except Exception:
            print(f"        Start {i+1}/{multistart_iterations}: optimizer failed")

    # Final report
    if best_sse < baseline_sse:
        improvement = baseline_sse - best_sse
        print(f"      ✓ Optimization successful | Final SSE: {best_sse:.6e} | Improvement: {improvement:.6e}")
    else:
        print(f"      ⚠ No improvement found | Keeping initial parameters | SSE: {best_sse:.6e}")

    return best_params, best_sse, parameterized_eq, initial_guess


def build_rate_models(experiments, in_silico_data, derivatives_dict, optimize_parameters=True, initial_conditions=None):
    """
    Load SR equations and optionally optimize parameters globally.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    in_silico_data : dict
        Dictionary of concentration data
    derivatives_dict : dict
        Dictionary of derivatives
    optimize_parameters : bool
        If True, optimize parameters globally across all experiments
    initial_conditions : dict
        Dictionary of initial conditions (required if optimize_parameters=True)
    
    Returns:
    --------
    dict
        Dictionary of rate models
    """
    rate_models = {}
    
    if optimize_parameters:
        # Load global equations from symbolic regression and optimize parameters globally
        exp_conc_data = {f"exp_{exp}": in_silico_data[f"exp_{exp}"] for exp in experiments if f"exp_{exp}" in in_silico_data}
        
        # Collect unique equations from global SR output
        equation_candidates = {}
        
        for spec in SPECIES:
            csv_path = f"{BASE_DIR}/Global/Rate Models/rate_{spec}_global/hall_of_fame.csv"
            if not os.path.exists(csv_path):
                continue
            equations = read_equation_strings(csv_path)

            for eq in equations:
                rate_equation = derivative_to_rate_equation(str(eq), spec)
                if rate_equation not in equation_candidates:
                    equation_candidates[rate_equation] = spec
        
        # Optimize each unique equation globally
        total_candidates = len(equation_candidates)
        print(f"    Total equation candidates to optimize: {total_candidates}")
        
        # Pre-analyze parameter counts to inform user about optimization strategy
        param_counts = []
        for rate_eq in equation_candidates.keys():
            _, init_guess = parameterize_rate_equation(rate_eq)
            param_counts.append(len(init_guess))
        
        count_distribution = Counter(param_counts)
        print(f"    Parameter distribution:")
        for n_params in sorted(count_distribution.keys()):
            count = count_distribution[n_params]
            if n_params >= 5:
                strategy_note = " [WILL SKIP - too expensive]"
            elif n_params == 4:
                strategy_note = " [REDUCED optimization]"
            else:
                strategy_note = " [FULL optimization]"
            print(f"      {n_params} parameters: {count} model(s){strategy_note}")
        print()
        
        for eq_idx, (rate_equation, spec) in enumerate(equation_candidates.items()):
            print(f"    [{eq_idx+1}/{total_candidates}] Starting optimization for species '{spec}'")
            print(f"      Equation: {rate_equation}")
            
            best_params, eq_sse, param_equation, init_params = optimize_rate_equation_global(
                rate_equation, exp_conc_data, derivatives_dict, STOICH_COEFFS, experiments, in_silico_data, initial_conditions
            )
            
            # Build optimized equation by replacing p[i] with parameter values
            optimized_equation = param_equation
            for i, p in enumerate(best_params):
                optimized_equation = optimized_equation.replace(f"p[{i}]", str(p))
            
            num_params = len(best_params)
            
            rate_models[f"global_{spec}_{eq_idx}"] = [{
                "index": eq_idx,
                "equation": rate_equation,
                "equation_param": param_equation,
                "equation_optimized": optimized_equation,
                "initial_params": init_params.tolist() if isinstance(init_params, np.ndarray) else init_params,
                "parameters": best_params.tolist() if isinstance(best_params, np.ndarray) else best_params,
                "sse": float(eq_sse),
                "num_params": int(num_params),
            }]
            print(f"      ✓ Model stored with final SSE: {eq_sse:.6e}\n")
    else:
        # Load pre-computed global equations without optimization
        from helpers import rate_n_param
        
        for spec in SPECIES:
            csv_path = f"{BASE_DIR}/Global/Rate Models/rate_{spec}_global/hall_of_fame.csv"
            if not os.path.exists(csv_path):
                continue

            equations = read_equation_strings(csv_path)
            eq_strings, param_counts = rate_n_param([str(eq) for eq in equations])

            models = []
            for idx, eq in enumerate(eq_strings):
                rate_equation = derivative_to_rate_equation(str(eq), spec)
                models.append(
                    {
                        "index": idx,
                        "equation": rate_equation,
                        "equation_param": rate_equation,
                        "equation_optimized": rate_equation,
                        "initial_params": [],
                        "parameters": [],
                        "sse": np.nan,
                        "num_params": int(param_counts[idx]),
                        "aic": np.nan,
                    }
                )

            rate_models[f"global_{spec}"] = models
    
    return rate_models
