"""
Concentration models module.
Handles concentration profile symbolic regression and model building.
"""

import json
import os
import re
import warnings

import numpy as np
import numdifftools as nd
from pysr import PySRRegressor
from scipy.optimize import minimize

from config import (
    BASE_DIR,
    PARAM_BOUNDS,
    SPECIES,
    TIME,
    TIMESTEPS,
)
from helpers import NLL, NLL_models, make_equation_func, number_param_from_equations


def run_concentration_sr(experiments, in_silico_data):
    """
    Run symbolic regression on concentration profiles for each species.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    in_silico_data : dict
        Dictionary of concentration data
    """
    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        for j, spec in enumerate(SPECIES):
            successful = False
            while not successful:
                try:
                    X = TIME.reshape(-1, 1)
                    Y = in_silico_data[exp_key][j].reshape(-1, 1)
                    output_dir = f"{BASE_DIR}/Exp{exp_num}/SR/"
                    model = PySRRegressor(
                        niterations=200,
                        binary_operators=["+", "*", "/", "-"],
                        unary_operators=["exp"],
                        model_selection="accuracy",
                        elementwise_loss="loss(x, y) = (x - y)^2",
                        maxsize=9,
                        timeout_in_seconds=300,
                        parsimony=1e-5,
                        run_id=f"{spec}_{exp_num}",
                        output_directory=output_dir,
                    )
                    model.fit(X, Y, variable_names=["t"])
                    successful = True
                except Exception as e:
                    print(f"SR failed for exp {exp_num}, species {spec}: {e}")
                    break


def optimize_sr_equation(equation_str, time_data, concentration_data):
    """
    Optimize parameters in a symbolic regression equation.
    
    Parameters:
    -----------
    equation_str : str
        Equation string with numeric literals
    time_data : array-like
        Time points
    concentration_data : array-like
        Observed concentration data
    
    Returns:
    --------
    tuple
        (optimized_params, sse, parameterized_equation, initial_params)
    """
    numeric_pattern = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"
    numeric_matches = re.findall(numeric_pattern, equation_str)

    if not numeric_matches:
        try:
            eq_eval = equation_str.replace("exp", "np.exp")
            predictions = np.array([eval(eq_eval.replace("t", str(t_val))) for t_val in time_data])
            SSE = (concentration_data - predictions) ** 2
            return np.array([]), np.sum(SSE), equation_str, np.array([])
        except Exception as e:
            print(f"WARNING: Failed to evaluate equation: {equation_str}")
            print(f"Error: {type(e).__name__}: {e}")
            return np.array([]), 1e99, equation_str, np.array([])

    param_equation = equation_str
    for i, match in enumerate(numeric_matches):
        param_equation = param_equation.replace(match, f"c{i}", 1)

    def model(time_points, params):
        eq = param_equation
        for i, p in enumerate(params):
            eq = eq.replace(f"c{i}", str(p))

        try:
            eq_eval = eq.replace("exp", "np.exp")
            with np.errstate(over="raise", invalid="raise"):
                predictions = np.array([eval(eq_eval.replace("t", str(t_val))) for t_val in time_points])
            return predictions
        except (OverflowError, FloatingPointError):
            return np.full_like(time_points, 1e99, dtype=float)
        except Exception as e:
            print(f"WARNING: Unexpected error evaluating equation: {eq}")
            print(f"Error: {type(e).__name__}: {e}")
            return np.full_like(time_points, 1e99, dtype=float)

    def sse(params):
        predictions = model(time_data, params)
        SSE = (concentration_data - predictions) ** 2
        return np.sum(SSE)

    num_params = len(numeric_matches)
    x0 = np.array([float(m) for m in numeric_matches])
    bounds = [PARAM_BOUNDS for _ in range(num_params)]

    best_params = x0
    best_sse = sse(x0)

    for _ in range(10):
        res = minimize(sse, x0, method="L-BFGS-B", bounds=bounds)
        if res.fun < best_sse:
            best_sse = res.fun
            best_params = res.x
        x0 = np.random.uniform(0.1, 10, num_params)

    return best_params, best_sse, param_equation, x0


def build_concentration_models(experiments, in_silico_data, optimize_parameters=True):
    """
    Build concentration models from symbolic regression equations.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    in_silico_data : dict
        Dictionary of concentration data
    optimize_parameters : bool
        Whether to optimize equation parameters
    
    Returns:
    --------
    tuple
        (optimized_concentrations_dict, best_models_dict)
    """
    from helpers import read_equation_strings
    
    optimized_concentrations = {}
    best_model_conc = {}

    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        best_model_conc[exp_key] = {}

        for j, spec in enumerate(SPECIES):
            csv_path = f"{BASE_DIR}/Exp{exp_num}/SR/{spec}_{exp_num}/hall_of_fame.csv"
            equations = read_equation_strings(csv_path)
            conc_obs = in_silico_data[exp_key][j]

            models = []
            for idx, eq in enumerate(equations):
                if optimize_parameters:
                    best_params, eq_sse, param_equation, init_params = optimize_sr_equation(
                        str(eq), TIME, conc_obs
                    )
                else:
                    best_params = np.array([])
                    init_params = np.array([])
                    param_equation = str(eq)
                    eq_eval = str(eq).replace("exp", "np.exp")
                    try:
                        predictions = np.array([eval(eq_eval.replace("t", str(t_val))) for t_val in TIME])
                        eq_sse = np.sum((conc_obs - predictions) ** 2)
                    except Exception:
                        eq_sse = 1e99

                optimized_equation = param_equation
                for i, p in enumerate(best_params):
                    optimized_equation = optimized_equation.replace(f"c{i}", str(p))

                models.append(
                    {
                        "index": idx,
                        "equation": str(eq),
                        "equation_param": param_equation,
                        "equation_optimized": optimized_equation,
                        "initial_params": init_params,
                        "parameters": best_params,
                    }
                )

            eq_funcs = [make_equation_func(m["equation_optimized"], "t") for m in models]
            param_counts = number_param_from_equations([m["equation_optimized"] for m in models])
            nll_vals = NLL_models(eq_funcs, TIME, conc_obs, NLL, TIMESTEPS)
            aic_vals = 2 * np.array(nll_vals) + 2 * np.array(param_counts)

            for k, model in enumerate(models):
                model["num_params"] = int(param_counts[k])
                model["nll"] = float(nll_vals[k])
                model["aic"] = float(aic_vals[k])

            models.sort(key=lambda x: x["aic"])
            optimized_concentrations[f"{exp_key}_{spec}"] = models
            best_model_conc[exp_key][spec] = models[0]

    return optimized_concentrations, best_model_conc


def save_concentration_models(experiments, optimized_concentrations):
    """
    Save concentration models to JSON files.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    optimized_concentrations : dict
        Dictionary of optimized concentration models
    """
    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        output_dir = f"{BASE_DIR}/Exp{exp_num}"
        os.makedirs(output_dir, exist_ok=True)

        optimized_results_to_save = {}
        for spec in SPECIES:
            dict_key = f"{exp_key}_{spec}"
            if dict_key not in optimized_concentrations:
                continue
            optimized_results_to_save[spec] = []
            for model in optimized_concentrations[dict_key]:
                optimized_results_to_save[spec].append(
                    {
                        "equation": str(model["equation_optimized"]),
                        "equation_param": str(model["equation_param"]),
                        "initial_params": model["initial_params"].tolist()
                        if isinstance(model["initial_params"], np.ndarray)
                        else list(model["initial_params"])
                        if len(model["initial_params"]) > 0
                        else [],
                        "parameters": model["parameters"].tolist()
                        if isinstance(model["parameters"], np.ndarray)
                        else list(model["parameters"])
                        if len(model["parameters"]) > 0
                        else [],
                        "nll": float(model["nll"]),
                        "aic": float(model["aic"]),
                        "num_params": int(model["num_params"]),
                        "index": int(model["index"]),
                    }
                )

        output_file = f"{output_dir}/optimized_concentration_models_Exp{exp_num}.json"
        with open(output_file, "w") as f:
            json.dump(optimized_results_to_save, f, indent=4)


def compute_derivatives(experiments, best_model_conc):
    """
    Compute numerical derivatives from best concentration models.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    best_model_conc : dict
        Dictionary of best concentration models per species
    
    Returns:
    --------
    dict
        Dictionary of computed derivatives
    """
    derivatives_dict = {}

    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        derivatives_exp = {}

        for spec in SPECIES:
            if spec not in best_model_conc.get(exp_key, {}):
                continue

            best_model = best_model_conc[exp_key][spec]
            equation = str(best_model.get("equation_param", best_model["equation"]))
            params = best_model["parameters"]

            param_equation = equation
            for i, p in enumerate(params):
                param_equation = param_equation.replace(f"c{i}", str(p))

            def conc_func(t_val, eq=param_equation):
                eq_eval = eq.replace("exp", "np.exp").replace("t", str(t_val))
                try:
                    with np.errstate(over="ignore", invalid="ignore"):
                        result = eval(eq_eval)
                    return result if np.isfinite(result) else np.nan
                except Exception:
                    return np.nan

            derivatives = np.zeros(TIMESTEPS)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                der = nd.Derivative(conc_func, step=1e-6, order=6)

                for h in range(TIMESTEPS):
                    try:
                        derivatives[h] = der(TIME[h])
                        if not np.isfinite(derivatives[h]):
                            derivatives[h] = np.nan
                    except Exception:
                        derivatives[h] = np.nan

            derivatives_exp[spec] = derivatives

        derivatives_dict[exp_key] = derivatives_exp

    return derivatives_dict


def save_derivatives(experiments, derivatives_dict):
    """
    Save computed derivatives to CSV and JSON files.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    derivatives_dict : dict
        Dictionary of derivatives
    """
    import pandas as pd
    
    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        if exp_key not in derivatives_dict:
            continue

        derivatives_exp = derivatives_dict[exp_key]
        output_dir = f"{BASE_DIR}/Exp{exp_num}"
        os.makedirs(output_dir, exist_ok=True)

        derivatives_df = pd.DataFrame(
            {
                "Time": TIME,
                "A_derivative": derivatives_exp.get("A", np.full(TIMESTEPS, np.nan)),
                "B_derivative": derivatives_exp.get("B", np.full(TIMESTEPS, np.nan)),
                "C_derivative": derivatives_exp.get("C", np.full(TIMESTEPS, np.nan)),
                "D_derivative": derivatives_exp.get("D", np.full(TIMESTEPS, np.nan)),
            }
        )

        derivatives_output_file = f"{output_dir}/estimated_derivatives_Exp{exp_num}.csv"
        derivatives_df.to_csv(derivatives_output_file, index=False)

        derivatives_json = {
            "Time": TIME.tolist(),
            "A_derivative": derivatives_exp.get("A", np.full(TIMESTEPS, np.nan)).tolist(),
            "B_derivative": derivatives_exp.get("B", np.full(TIMESTEPS, np.nan)).tolist(),
            "C_derivative": derivatives_exp.get("C", np.full(TIMESTEPS, np.nan)).tolist(),
            "D_derivative": derivatives_exp.get("D", np.full(TIMESTEPS, np.nan)).tolist(),
        }

        derivatives_json_file = f"{output_dir}/estimated_derivatives_Exp{exp_num}.json"
        with open(derivatives_json_file, "w") as f:
            json.dump(derivatives_json, f, indent=4)
