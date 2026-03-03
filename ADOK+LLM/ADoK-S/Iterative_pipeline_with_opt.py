"##############################################################################"
"######################## Importing important packages ########################"
"##############################################################################"

import json
import os
import re
import warnings
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pysr import PySRRegressor
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from sympy import Float, simplify

import numdifftools as nd

np.random.seed(1998)
PARAM_BOUNDS = (-10, 10)
STEP8_TOP_MODELS_PER_SPEC = 10
STEP8_MAX_SOLVE_SECONDS = 5
ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION = False
ENABLE_GLOBAL_RATE_PARAMETER_OPTIMIZATION = False

"##############################################################################"
"###################### CONFIGURATION - SELECT EXPERIMENTS ####################"
"##############################################################################"

EXPERIMENTS_TO_RUN = [1,2,3,4,5]
BASE_DIR = "ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene"

ALL_INITIAL_CONDITIONS = {
    "ic_1": np.array([1, 8, 2, 3]),
    "ic_2": np.array([5, 8, 0, 0.5]),
    "ic_3": np.array([5, 3, 0, 0.5]),
    "ic_4": np.array([1, 3, 0, 3]),
    "ic_5": np.array([1, 8, 2, 0.5]),
    "ic_6": np.array([1.94826324, 7.50278396, 1.23241117, 2.50459284]),
    "ic_7": np.array([2.55993151, 5.65413, 0.34092095, 2.33720479]),
}

SPECIES = ["T", "H", "B", "M"]
STOICH_COEFFS = {"T": -1, "H": -1, "B": 1, "M": 1}

TIMESTEPS = 30
TIME = np.linspace(0, 10, TIMESTEPS)
T_SPAN = [0, np.max(TIME)]
T_EVAL = list(TIME)
NOISE_STD = 0.2

"##############################################################################"
"####################### Synthetic data from case study #######################"
"##############################################################################"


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


"##############################################################################"
"############################ Helpers (from sym_reg_models.py) ################"
"##############################################################################"


def read_equation_strings(path):
    data = pd.read_csv(path)
    return data["Equation"].values


def make_equation_func(eq, var_name="t"):
    def f(x):
        equation = eq.replace("x0", var_name)
        equation = equation.replace("exp", "np.exp")
        return eval(equation.replace(var_name, str(x)))

    return f


def NLL(C, y_C, number_datapoints):
    likelihood = np.empty(number_datapoints)
    mse = np.empty(number_datapoints)

    for i in range(number_datapoints):
        mse[i] = (C[i] - y_C[i]) ** 2

    variance = np.sum(mse) / number_datapoints

    for i in range(number_datapoints):
        likelihood[i] = ((C[i] - y_C[i]) ** 2) / (2 * (variance)) - np.log(
            1 / (np.sqrt(2 * np.pi * (variance)))
        )

    return np.sum(likelihood)


def NLL_models(eq_list, t, data, NLL_species, number_datapoints):
    values = []

    for f in eq_list:
        y_T = []
        for a in t:
            y_T.append(f(a))
        values.append(NLL_species(data, y_T, number_datapoints))

    return values


def number_param_from_equations(equations):
    param = []
    for eq in equations:
        func = simplify(eq)
        things = list(func.atoms(Float))
        param.append(len(things))
    return param


def find_best_model(NLL_values, param):
    AIC = 2 * np.array(NLL_values) + 2 * np.array(param)
    index = np.where(AIC == np.min(AIC))
    return index[0][0]


def rate_n_param(equations):
    simple_traj = []
    param = []

    for eq in equations:
        func = simplify(eq)
        func = str(func)
        j = 0
        things = re.findall(r"(\*{2}|\*{0})(\d+\.?\d*)", func)

        for i in range(len(things)):
            if things[i][0] != "**":
                j += 1

        simple_traj.append(func)
        param.append(int(j))

    return simple_traj, param


def predicting_rate(equation, z):
    equation = str(equation)
    equation = equation.replace("T", "z[:, 0]")
    equation = equation.replace("H", "z[:, 1]")
    equation = equation.replace("B", "z[:, 2]")
    equation = equation.replace("M", "z[:, 3]")
    rate_pred = eval(equation)

    return rate_pred


def NLL_rates(rate_est, rate_pred, number_datapoints, num_exp):
    mse = (rate_est - rate_pred) ** 2
    variance = np.sum(mse) / (number_datapoints * num_exp)
    likelihood = ((rate_est - rate_pred) ** 2) / (2 * (variance)) - np.log(
        1 / (np.sqrt(2 * np.pi * (variance)))
    )

    return np.sum(likelihood)


"##############################################################################"
"############################ Pipeline Helpers ################################"
"##############################################################################"


def build_initial_conditions(experiments):
    initial_conditions = {}
    for exp_num in experiments:
        ic_key = f"ic_{exp_num}"
        if ic_key in ALL_INITIAL_CONDITIONS:
            initial_conditions[ic_key] = ALL_INITIAL_CONDITIONS[ic_key]
        else:
            print(f"Warning: Experiment {exp_num} (ic_{exp_num}) not found")
    return initial_conditions


def generate_data(experiments, initial_conditions):
    num_species = len(SPECIES)
    noise = [np.random.normal(0, NOISE_STD, size=(num_species, TIMESTEPS)) for _ in experiments]
    in_silico_data = {}
    no_noise_data = {}

    for i, exp_num in enumerate(experiments):
        ic_key = f"ic_{exp_num}"
        ic = initial_conditions[ic_key]
        solution = solve_ivp(kinetic_model, T_SPAN, ic, t_eval=T_EVAL, method="RK45")
        in_silico_data[f"exp_{exp_num}"] = np.clip(solution.y + noise[i], 0, 1e99)
        no_noise_data[f"exp_{exp_num}"] = solution.y

    return in_silico_data, no_noise_data


def run_concentration_sr(experiments, in_silico_data):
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
                der = nd.Derivative(conc_func, step=1e-6, order = 6)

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
                "T_derivative": derivatives_exp.get("T", np.full(TIMESTEPS, np.nan)),
                "H_derivative": derivatives_exp.get("H", np.full(TIMESTEPS, np.nan)),
                "B_derivative": derivatives_exp.get("B", np.full(TIMESTEPS, np.nan)),
                "M_derivative": derivatives_exp.get("M", np.full(TIMESTEPS, np.nan)),
            }
        )

        derivatives_output_file = f"{output_dir}/estimated_derivatives_Exp{exp_num}.csv"
        derivatives_df.to_csv(derivatives_output_file, index=False)

        derivatives_json = {
            "Time": TIME.tolist(),
            "T_derivative": derivatives_exp.get("T", np.full(TIMESTEPS, np.nan)).tolist(),
            "H_derivative": derivatives_exp.get("H", np.full(TIMESTEPS, np.nan)).tolist(),
            "B_derivative": derivatives_exp.get("B", np.full(TIMESTEPS, np.nan)).tolist(),
            "M_derivative": derivatives_exp.get("M", np.full(TIMESTEPS, np.nan)).tolist(),
        }

        derivatives_json_file = f"{output_dir}/estimated_derivatives_Exp{exp_num}.json"
        with open(derivatives_json_file, "w") as f:
            json.dump(derivatives_json, f, indent=4)


def run_rate_sr(experiments, in_silico_data, derivatives_dict):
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
                    niterations=200,
                    binary_operators=["+", "*", "/", "-"],
                    model_selection="accuracy",
                    elementwise_loss="loss(x, y) = (x - y)^2",
                    maxsize=25,
                    timeout_in_seconds=300,
                    parsimony=1e-5,
                    run_id=f"rate_{spec}_global",
                    output_directory=rate_model_dir,
                )

                model_rate.fit(X_rate_all, Y_rate_all, variable_names=["T", "H", "B", "M"])
                successful = True
            except Exception as e:
                attempts += 1
                print(f"Global SR failed for rate {spec}, attempt {attempts}: {e}")


def evaluate_rate_equation(equation_str, concentration_data):
    predictions = np.zeros(concentration_data.shape[0])

    for i in range(concentration_data.shape[0]):
        T, H, B, M = concentration_data[i, :]
        eq_eval = (equation_str.replace("T", str(T)).replace("H", str(H)).replace("B", str(B)).replace("M", str(M)))
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                predictions[i] = eval(eq_eval)
        except Exception:
            predictions[i] = 1e99

    return predictions


def simulate_concentrations_from_rate(equation_str, observed_concentrations, stoich_coeffs):
    z0 = observed_concentrations[:, 0]
    eq_eval = equation_str.replace("exp", "np.exp")
    time_start = perf_counter()

    def ode_system(t, z):
        try:
            rate_val = eval(eq_eval, {"np": np}, {"T": z[0], "H": z[1], "B": z[2], "M": z[3]})
            if not np.isfinite(rate_val):
                raise FloatingPointError("Non-finite rate")
        except Exception:
            rate_val = 1e99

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
            method="RK45",
            events=timeout_event,
        )
        if solution.status == 1 and (perf_counter() - time_start) >= STEP8_MAX_SOLVE_SECONDS:
            return np.full_like(observed_concentrations, 1e99, dtype=float)
        if (not solution.success) or solution.y.shape != observed_concentrations.shape:
            return np.full_like(observed_concentrations, 1e99, dtype=float)
        return np.clip(solution.y, 0, 1e99)
    except Exception:
        return np.full_like(observed_concentrations, 1e99, dtype=float)


def optimize_rate_equation(equation_str, concentration_data, derivatives_exp, stoich_coeffs):
    numeric_pattern = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"
    numeric_matches = re.findall(numeric_pattern, equation_str)

    def system_sse(eq_eval):
        predicted_concentrations = simulate_concentrations_from_rate(
            eq_eval, concentration_data, stoich_coeffs
        )
        return np.sum((concentration_data - predicted_concentrations) ** 2)

    if not numeric_matches:
        try:
            eq_eval = equation_str.replace("exp", "np.exp")
            return np.array([]), system_sse(eq_eval), equation_str, np.array([])
        except Exception as e:
            print(f"WARNING: Failed to evaluate rate equation: {equation_str}")
            print(f"Error: {type(e).__name__}: {e}")
            return np.array([]), 1e99, equation_str, np.array([])

    param_equation = equation_str
    for i, match in enumerate(numeric_matches):
        param_equation = param_equation.replace(match, f"c{i}", 1)

    def model(conc_data, params):
        eq = param_equation
        for i, p in enumerate(params):
            eq = eq.replace(f"c{i}", str(p))

        try:
            eq_eval = eq.replace("exp", "np.exp")
            return system_sse(eq_eval)
        except (OverflowError, FloatingPointError):
            return 1e99
        except Exception as e:
            print(f"WARNING: Unexpected error evaluating rate equation: {eq}")
            print(f"Error: {type(e).__name__}: {e}")
            return 1e99

    def sse(params):
        return model(concentration_data, params)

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


def optimize_rate_equation_global(equation_str, exp_conc_data, exp_derivatives, stoich_coeffs):
    numeric_pattern = r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"
    numeric_matches = re.findall(numeric_pattern, equation_str)

    def total_sse_for_eq(eq_eval):
        total_sse = 0.0
        for exp_key, conc_data in exp_conc_data.items():
            rate_pred = evaluate_rate_equation(eq_eval, conc_data)
            derivatives_exp = exp_derivatives[exp_key]
            for spec_name, coeff in stoich_coeffs.items():
                if spec_name not in derivatives_exp:
                    continue
                target = derivatives_exp[spec_name]
                pred = coeff * rate_pred
                total_sse += np.sum((target - pred) ** 2)
        return total_sse

    if not numeric_matches:
        eq_eval = equation_str.replace("exp", "np.exp")
        return np.array([]), total_sse_for_eq(eq_eval), equation_str, np.array([])

    param_equation = equation_str
    for i, match in enumerate(numeric_matches):
        param_equation = param_equation.replace(match, f"c{i}", 1)

    def sse(params):
        eq = param_equation
        for i, p in enumerate(params):
            eq = eq.replace(f"c{i}", str(p))
        eq_eval = eq.replace("exp", "np.exp")
        return total_sse_for_eq(eq_eval)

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


def build_rate_models(experiments, in_silico_data, derivatives_dict):
    rate_models = {}

    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        if exp_key not in derivatives_dict:
            continue

        concentration_obs = in_silico_data[exp_key]
        derivatives_exp = derivatives_dict[exp_key]

        for spec in SPECIES:
            csv_path = f"{BASE_DIR}/Exp{exp_num}/Rate Models/rate_{spec}_{exp_num}/hall_of_fame.csv"
            if not os.path.exists(csv_path):
                continue
            equations = read_equation_strings(csv_path)

            models = []
            for idx, eq in enumerate(equations):
                best_params, eq_sse, param_equation, init_params = optimize_rate_equation(
                    str(eq), concentration_obs, derivatives_exp, STOICH_COEFFS
                )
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
                        "sse": eq_sse,
                    }
                )

            eq_strings = [m["equation_optimized"] for m in models]
            _, param_counts = rate_n_param(eq_strings)
            n_data = concentration_obs.size
            for k, model in enumerate(models):
                model["num_params"] = int(param_counts[k])
                model["aic"] = 2 * model["num_params"] + n_data * np.log(
                    model["sse"] / n_data
                )

            models.sort(key=lambda x: x["aic"])
            rate_models[f"{exp_key}_{spec}"] = models

    return rate_models


def load_rate_models_from_sr(experiments):
    rate_models = {}

    _ = experiments
    for spec in SPECIES:
        csv_path = f"{BASE_DIR}/Global/Rate Models/rate_{spec}_global/hall_of_fame.csv"
        if not os.path.exists(csv_path):
            continue

        equations = read_equation_strings(csv_path)
        eq_strings, param_counts = rate_n_param([str(eq) for eq in equations])
        eq_strings = eq_strings[:STEP8_TOP_MODELS_PER_SPEC]
        param_counts = param_counts[:STEP8_TOP_MODELS_PER_SPEC]

        models = []
        for idx, eq in enumerate(eq_strings):
            models.append(
                {
                    "index": idx,
                    "equation": str(eq),
                    "equation_param": str(eq),
                    "equation_optimized": str(eq),
                    "initial_params": [],
                    "parameters": [],
                    "sse": np.nan,
                    "num_params": int(param_counts[idx]),
                    "aic": np.nan,
                }
            )

        rate_models[f"global_{spec}"] = models

    return rate_models


def compare_rate_models_all_experiments(
    experiments,
    in_silico_data,
    derivatives_dict,
    rate_models,
    optimize_parameters=True,
):
    exp_conc_data = {f"exp_{exp}": in_silico_data[f"exp_{exp}"] for exp in experiments}

    def total_sse_for_eq(eq_eval):
        total_sse = 0.0
        for exp_key, conc_data in exp_conc_data.items():
            predicted_concentrations = simulate_concentrations_from_rate(
                eq_eval, conc_data, STOICH_COEFFS
            )
            total_sse += np.sum((conc_data - predicted_concentrations) ** 2)
        return total_sse

    candidates = []
    seen_equations = set()
    for _, models in rate_models.items():
        for model in models:
            eq_key = model["equation_optimized"]
            if eq_key in seen_equations:
                continue
            seen_equations.add(eq_key)
            candidates.append(model)

    results = []
    n_points = sum(conc_data.size for conc_data in exp_conc_data.values())

    for candidate in candidates:
        eq = str(candidate["equation_optimized"])
        if optimize_parameters:
            best_params, eq_sse, param_equation, init_params = optimize_rate_equation_global(
                eq,
                exp_conc_data,
                derivatives_dict,
                STOICH_COEFFS,
            )
            num_params = len(best_params)
        else:
            best_params = np.array([])
            param_equation = eq
            init_params = np.array([])
            eq_eval = eq.replace("exp", "np.exp")
            eq_sse = total_sse_for_eq(eq_eval)
            num_params = int(candidate.get("num_params", 0))

        aic = 2 * num_params + n_points * np.log(eq_sse / n_points) if eq_sse > 0 else 1e99

        optimized_equation = param_equation
        for i, p in enumerate(best_params):
            optimized_equation = optimized_equation.replace(f"c{i}", str(p))

        results.append(
            {
                "equation": str(eq),
                "equation_param": param_equation,
                "equation_optimized": optimized_equation,
                "initial_params": init_params.tolist() if isinstance(init_params, np.ndarray) else init_params,
                "parameters": best_params.tolist() if isinstance(best_params, np.ndarray) else best_params,
                "sse": float(eq_sse),
                "num_params": int(num_params),
                "aic": float(aic),
            }
        )

    results.sort(key=lambda x: x["aic"])
    return results


def plot_final_best_rate_model(experiments, in_silico_data, best_rate_model):
    equation = str(best_rate_model["equation_optimized"])
    colors = ["salmon", "royalblue", "darkviolet", "limegreen"]

    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        if exp_key not in in_silico_data:
            continue

        observed = in_silico_data[exp_key]
        predicted = simulate_concentrations_from_rate(equation, observed, STOICH_COEFFS)

        fig, ax = plt.subplots()
        ax.set_ylabel("Concentrations $(M)$", fontsize=18)
        ax.set_xlabel("Time $(h)$", fontsize=18)
        ax.tick_params(axis="both", which="major", labelsize=18)

        for j, spec in enumerate(SPECIES):
            ax.plot(TIME, observed[j], "o", markersize=4, label=spec, color=colors[j])
            ax.plot(TIME, predicted[j], color=colors[j])

        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.grid(alpha=0.5)
        ax.legend(loc="upper right", fontsize=15)

        file_path = f"{BASE_DIR}/Experiment_{exp_num}_Final_Model_Hydro.png"
        plt.savefig(file_path, dpi=600, bbox_inches="tight")
        plt.close(fig)


"##############################################################################"
"################################## Pipeline ##################################"
"##############################################################################"


if __name__ == "__main__":
    initial_conditions = build_initial_conditions(EXPERIMENTS_TO_RUN)

    print("STEP 1: Data generation")
    in_silico_data, no_noise_data = generate_data(EXPERIMENTS_TO_RUN, initial_conditions)

    print("STEP 2: Symbolic regression for concentration profiles")
    run_concentration_sr(EXPERIMENTS_TO_RUN, in_silico_data)

    print(
        "STEP 3: Concentration-model parameter optimization "
        f"({'ON' if ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION else 'OFF'})"
    )
    optimized_concentrations, best_model_conc = build_concentration_models(
        EXPERIMENTS_TO_RUN,
        in_silico_data,
        optimize_parameters=ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION,
    )
    save_concentration_models(EXPERIMENTS_TO_RUN, optimized_concentrations)

    print("STEP 4: Model comparison per experiment/species (AIC)")
    for exp_num in EXPERIMENTS_TO_RUN:
       exp_key = f"exp_{exp_num}"
       for spec in SPECIES:
           best = best_model_conc.get(exp_key, {}).get(spec)
           if best:
               print(
                   f"  {exp_key} {spec}: AIC={best['aic']:.6f} Eq={best['equation_optimized']}"
               )

    print("STEP 5: Numerical derivatives for best concentration models")
    derivatives_dict = compute_derivatives(EXPERIMENTS_TO_RUN, best_model_conc)
    save_derivatives(EXPERIMENTS_TO_RUN, derivatives_dict)

    print("STEP 6: Symbolic regression for rates (global concatenated data)")
    run_rate_sr(EXPERIMENTS_TO_RUN, in_silico_data, derivatives_dict)

    print("STEP 7: Load SR rate models (global per species)")
    rate_models = load_rate_models_from_sr(EXPERIMENTS_TO_RUN)
    #rate_models = build_rate_models(EXPERIMENTS_TO_RUN, in_silico_data, derivatives_dict)
    print(rate_models)

    print(
        "STEP 8: Global rate-model parameter optimization + comparison "
        f"({'ON' if ENABLE_GLOBAL_RATE_PARAMETER_OPTIMIZATION else 'OFF'})"
    )
    best_rate_models = compare_rate_models_all_experiments(
        EXPERIMENTS_TO_RUN,
        in_silico_data,
        derivatives_dict,
        rate_models,
        optimize_parameters=ENABLE_GLOBAL_RATE_PARAMETER_OPTIMIZATION,
    )

    output_dir = f"{BASE_DIR}/Global"
    os.makedirs(output_dir, exist_ok=True)
    output_rate_file = f"{output_dir}/best_rate_models_all_experiments.json"
    with open(output_rate_file, "w") as f:
        json.dump(best_rate_models, f, indent=4)

    if best_rate_models:
        best = best_rate_models[0]
        print(
            "Best global rate model: "
            f"AIC={best['aic']:.6f}, SSE={best['sse']:.6f}, Eq={best['equation_optimized']}"
        )
        plot_final_best_rate_model(EXPERIMENTS_TO_RUN, in_silico_data, best)

    print("WORKFLOW COMPLETE")
