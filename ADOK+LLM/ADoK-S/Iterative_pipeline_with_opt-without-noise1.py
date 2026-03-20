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
STEP8_MAX_SOLVE_SECONDS = 5
STEP7_MAX_SOLVE_SECONDS = 1.0
STEP7_COARSE_MAX_SOLVE_SECONDS = 0.35
STEP7_COARSE_TIME_STRIDE = 3
STEP7_PRESCREEN_FACTOR = 3
ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION = False

"##############################################################################"
"###################### CONFIGURATION - SELECT EXPERIMENTS ####################"
"##############################################################################"

EXPERIMENTS_TO_RUN = [1,2,3,4,5,6]
BASE_DIR = "ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Own"

# If enabled, STEP 8 computes AIC only on this hold-out validation set.
# These ICs are intentionally different from training ICs in ALL_INITIAL_CONDITIONS.
USE_HOLDOUT_VALIDATION_FOR_AIC = True
AIC_VALIDATION_EXPERIMENTS = [1,2]
AIC_VALIDATION_INITIAL_CONDITIONS = {
    "val_ic_1": np.array([1, 3, 0, 3]),
    "val_ic_2": np.array([1, 8, 2, 0.5]),
}
INCLUDE_GROUND_TRUTH_MODEL_IN_AIC = True
GROUND_TRUTH_RATE_EQUATION = "(2 * H * T) / (1 + 9 * B + 5 * T)"
GROUND_TRUTH_NUM_PARAMS = 3

ALL_INITIAL_CONDITIONS = {

    # Original initial conditions for experiments 1-5
    "ic_1": np.array([1, 8, 2, 3]),
    "ic_2": np.array([5, 8, 0, 0.5]),
    "ic_3": np.array([5, 3, 0, 0.5]),
    #"ic_4": np.array([1, 3, 0, 3]),
    #"ic_5": np.array([1, 8, 2, 0.5]),

    # Original
    #"ic_6": np.array([1.94826324, 7.50278396, 1.23241117, 2.50459284]),
    #"ic_7": np.array([2.55993151, 5.65413, 0.34092095, 2.33720479]),

    # Experiment with parameter estimation after rate SR and before final evaluation (variance per species)
    # Noise 0.1
    "ic_4": np.array([5, 8, 2, 3]),
    "ic_5": np.array([5, 3.29601385, 0, 0.65706973]),
    "ic_6": np.array([1.45434125, 7.11287518, 0.87261436, 1.74205586]),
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


def derivative_to_rate_equation(equation_str, species_name):
    """Convert derivative equation to rate equation, handling stoichiometric coefficients.
    
    Simplifies the expression to avoid /-1 divisions (converts to proper negation).
    """
    from sympy import sympify, simplify
    
    coeff = STOICH_COEFFS[species_name]
    
    if coeff == 1:
        rate_expr = equation_str
    elif coeff == -1:
        # Instead of dividing by -1, negate the expression properly
        rate_expr = f"-({equation_str})"
    else:
        # For other coefficients, divide normally
        rate_expr = f"({equation_str})/{coeff}"
    
    # Simplify the expression to remove redundant operations
    try:
        simplified = simplify(sympify(rate_expr))
        return str(simplified)
    except Exception:
        # If simplification fails, return the original expression
        return f"({rate_expr})"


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
                        #deterministic=True,
                        #parallelism="serial",
                        #random_state=1998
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
                    niterations=1000,
                    binary_operators=["+", "*", "/", "-"],
                    model_selection="accuracy",
                    elementwise_loss="loss(x, y) = (x - y)^2",
                    maxsize=25,
                    timeout_in_seconds=300,
                    parsimony=1e-5,
                    run_id=f"rate_{spec}_global",
                    output_directory=rate_model_dir,
                    #deterministic=True,
                    #parallelism="serial",
                    #random_state=1998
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


def simulate_concentrations_from_rate(
    equation_str,
    observed_concentrations,
    stoich_coeffs,
    initial_condition=None,
):
    z0 = np.array(initial_condition, dtype=float) if initial_condition is not None else observed_concentrations[:, 0]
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






def SR_model_global(
    z0,
    equation_code,
    t_span,
    t_eval_d,
    params=None,
    timeout_seconds=STEP7_MAX_SOLVE_SECONDS,
):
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
        dTdt = (-1) * rate
        dHdt = (-1) * rate
        dBdt = rate
        dMdt = rate
        dzdt = [dTdt, dHdt, dBdt, dMdt]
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


def optimize_rate_equation_global(equation_str, exp_conc_data, exp_derivatives, stoich_coeffs, experiments, in_silico_data, initial_conditions):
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
        .replace("T", "z[0]")
        .replace("H", "z[1]")
        .replace("B", "z[2]")
        .replace("M", "z[3]")
        .replace("exp", "np.exp")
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


def parameterize_rate_equation(equation):
    """Replace numeric literals in rate equation with p[0], p[1], etc."""
    numeric_pattern = re.compile(r"([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)")
    initial_guess = []

    def replace_numeric(match):
        idx = len(initial_guess)
        initial_guess.append(float(match.group(1)))
        return f"p[{idx}]"

    parameterized = numeric_pattern.sub(replace_numeric, equation)
    return parameterized, np.array(initial_guess, dtype=float)


def refine_rate_model_parameters(rate_equation, experiments, in_silico_data, initial_conditions, stoich_coeffs):
    """Refine rate model parameters by integrating ODE and comparing vs observed concentrations."""
    parameterized_eq, initial_guess = parameterize_rate_equation(rate_equation)

    if initial_guess.size == 0:
        return rate_equation, np.array([])

    lower_bound = initial_guess * 0.1
    upper_bound = initial_guess * 10
    bounds = [(lower_bound[i], upper_bound[i]) for i in range(len(initial_guess))]

    def simulate_with_params(params):
        """Simulate ODE with current rate equation and parameters."""
        total_sse = 0.0
        penalty = 1e8

        for exp_num in experiments:
            exp_key = f"exp_{exp_num}"
            ic_key = f"ic_{exp_num}"

            if exp_key not in in_silico_data or ic_key not in initial_conditions:
                continue

            observed = in_silico_data[exp_key]
            ic = initial_conditions[ic_key]

            # Build rate function
            rate_code = parameterized_eq.replace("T", "z[0]").replace("H", "z[1]").replace("B", "z[2]").replace("M", "z[3]").replace("exp", "np.exp")

            def nest(t, z):
                try:
                    p = np.asarray(params, dtype=float)
                    rate_val = eval(rate_code, {"np": np}, {"z": z, "p": p})
                    if not np.isfinite(rate_val) or abs(rate_val) > 1e6:
                        return np.full(4, 1e99)
                    dTdt = (-1) * rate_val
                    dHdt = (-1) * rate_val
                    dBdt = rate_val
                    dMdt = rate_val
                    return [dTdt, dHdt, dBdt, dMdt]
                except Exception:
                    return np.full(4, 1e99)

            try:
                sol = solve_ivp(nest, [0, 10], ic, t_eval=TIME, method="RK45", rtol=1e-3, atol=1e-4)
                if not sol.success:
                    return penalty
                predicted = sol.y
                if not np.all(np.isfinite(predicted)):
                    return penalty
                total_sse += np.sum((observed - predicted) ** 2)
            except Exception:
                return penalty

        return total_sse if np.isfinite(total_sse) else penalty

    best_params = initial_guess.copy()
    best_sse = simulate_with_params(best_params)

    for i in range(5):
        x0 = initial_guess.copy() if i == 0 else np.random.uniform(lower_bound, upper_bound)
        try:
            res = minimize(simulate_with_params, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 30})
            if np.isfinite(res.fun) and res.fun < best_sse:
                best_sse = float(res.fun)
                best_params = res.x.copy()
        except Exception:
            pass

    # Build refined equation
    refined_eq = parameterized_eq
    for i, p in enumerate(best_params):
        refined_eq = refined_eq.replace(f"p[{i}]", str(p))

    return refined_eq, best_params


def build_rate_models(experiments, in_silico_data, derivatives_dict, optimize_parameters=True, initial_conditions=None):
    """Load SR equations and optionally optimize parameters globally.
    
    Args:
        experiments: List of experiment numbers
        in_silico_data: Dictionary of concentration data
        derivatives_dict: Dictionary of derivatives
        optimize_parameters: If True, load global SR equations and optimize parameters globally across all experiments.
                           If False, load pre-computed global equations without optimization.
        initial_conditions: Dictionary of initial conditions (required if optimize_parameters=True)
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
        from collections import Counter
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



def NLL_kinetics(experiments, predictions, number_species, number_datapoints):
    """
    Calculate NLL with variance per species (more appropriate for chemical systems).
    Each species is normalized by its own variance, preventing high-concentration 
    species from dominating the fit.
    """
    output = np.zeros(number_species)
    mse = np.zeros(number_species)
    variance = np.zeros(number_species)
    
    # Calculate variance per species
    for i in range(number_species):
        mse[i] = np.sum((experiments[i] - predictions[i]) ** 2)
        variance[i] = mse[i] / number_datapoints
    
    # Calculate NLL per species
    for i in range(number_species):
        if variance[i] > 0:
            likelihood = ((experiments[i] - predictions[i]) ** 2) / (2 * variance[i]) \
                - np.log(1 / np.sqrt(2 * np.pi * variance[i]))
            output[i] = np.sum(likelihood)
        else:
            # If variance is zero (perfect fit), assign small penalty
            output[i] = 0
    
    return np.sum(output)


def compare_rate_models_all_experiments(
    experiments,
    in_silico_data,
    no_noise_data,
    derivatives_dict,
    rate_models,
    include_ground_truth_model=False,
    ground_truth_rate_equation=None,
    ground_truth_num_params=3,
):
    exp_conc_data = {f"exp_{exp}": in_silico_data[f"exp_{exp}"] for exp in experiments}

    candidates = []
    seen_equations = set()
    for key, models in rate_models.items():
        for model in models:
            eq_key = model["equation_optimized"]
            if eq_key in seen_equations:
                continue
            seen_equations.add(eq_key)
            model["origin_species"] = key.split("_")[1]
            candidates.append(model)

    if include_ground_truth_model and ground_truth_rate_equation:
        candidates.append(
            {
                "origin_species": "ground_truth",
                "equation": "ground_truth",
                "equation_param": ground_truth_rate_equation,
                "equation_optimized": ground_truth_rate_equation,
                "initial_params": [],
                "parameters": [],
                "sse": np.nan,
                "num_params": int(ground_truth_num_params),
                "is_ground_truth": True,
            }
        )
        print("    Added ground-truth kinetic model to AIC comparison")

    print(f"    Total unique candidates: {len(candidates)}")

    def calculate_nll_for_equation(equation_str):
        """Calculate NLL with variance per species across all experiments."""
        total_nll = 0.0
        num_species = len(SPECIES)
        
        for exp_key, observed_conc in exp_conc_data.items():
            noiseless_conc = no_noise_data.get(exp_key)
            if noiseless_conc is not None:
                z0 = noiseless_conc[:, 0]
            else:
                z0 = observed_conc[:, 0]

            pred_conc = simulate_concentrations_from_rate(
                equation_str,
                observed_conc,
                STOICH_COEFFS,
                initial_condition=z0,
            )
            
            # Calculate NLL for this experiment (variance per species)
            number_datapoints = observed_conc.shape[1]  # timesteps
            nll_exp = NLL_kinetics(observed_conc, pred_conc, num_species, number_datapoints)
            total_nll += nll_exp
        
        return total_nll

    results = []

    for candidate in candidates:
        # Use pre-optimized parameters from step 7
        best_params = np.array(candidate.get("parameters", []))
        num_params = candidate.get("num_params", 0)
        param_equation = candidate.get("equation_param", candidate["equation_optimized"])
        optimized_equation = candidate["equation_optimized"]
        init_params = candidate.get("initial_params", [])

        # Calculate NLL with variance per species
        try:
            nll = calculate_nll_for_equation(optimized_equation)
        except Exception:
            nll = 1e99

        # AIC calculation: AIC = 2*NLL + 2*k (standard form)
        aic = 2 * nll + 2 * num_params

        results.append(
            {
                "origin_species": candidate.get("origin_species", "unknown"),
                "equation": candidate.get("equation", candidate["equation_optimized"]),
                "equation_param": param_equation,
                "equation_optimized": optimized_equation,
                "initial_params": init_params,
                "parameters": best_params.tolist() if isinstance(best_params, np.ndarray) else best_params,
                "nll": float(nll),
                "num_params": int(num_params),
                "aic": float(aic),
                "is_ground_truth": bool(candidate.get("is_ground_truth", False)),
            }
        )

    results.sort(key=lambda x: x["aic"])

    if results:
        best_aic = results[0]["aic"]
        for model in results:
            model["delta_aic_vs_best"] = float(model["aic"] - best_aic)

        ground_truth_model = next(
            (m for m in results if m.get("is_ground_truth", False)),
            None,
        )
        if ground_truth_model is not None:
            ground_truth_aic = ground_truth_model["aic"]
            for model in results:
                model["delta_aic_vs_ground_truth"] = float(
                    model["aic"] - ground_truth_aic
                )

            gt_rank = next(
                idx + 1
                for idx, model in enumerate(results)
                if model.get("is_ground_truth", False)
            )
            print(
                "    Ground-truth model ranking: "
                f"{gt_rank}/{len(results)} | AIC={ground_truth_model['aic']:.6f} | "
                f"ΔAIC(vs best)={ground_truth_model['delta_aic_vs_best']:.6f} | "
                f"NLL={ground_truth_model['nll']:.6f} | k={ground_truth_model['num_params']}"
            )

    return results


def plot_final_best_rate_model(
    experiments,
    in_silico_data,
    no_noise_data,
    best_rate_model,
    file_suffix="",
):
    equation = str(best_rate_model["equation_optimized"])
    colors = ["salmon", "royalblue", "darkviolet", "limegreen"]

    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        if exp_key not in in_silico_data:
            continue

        observed = in_silico_data[exp_key]
        noiseless_conc = no_noise_data.get(exp_key)
        if noiseless_conc is not None:
            z0 = noiseless_conc[:, 0]
        else:
            z0 = observed[:, 0]
        predicted = simulate_concentrations_from_rate(equation, observed, STOICH_COEFFS, initial_condition=z0)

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

        file_path = f"{BASE_DIR}/Experiment_{exp_num}_Final_Model_Hydro{file_suffix}.png"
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

    print("STEP 7: Load SR rate models (global per species) with parameter optimization")
    rate_models = build_rate_models(EXPERIMENTS_TO_RUN, in_silico_data, derivatives_dict, optimize_parameters=True, initial_conditions=initial_conditions)

    output_dir = f"{BASE_DIR}/Global"
    os.makedirs(output_dir, exist_ok=True)

    if USE_HOLDOUT_VALIDATION_FOR_AIC:
        print(
            "STEP 8: AIC calculation and model ranking on hold-out validation ICs "
            f"{AIC_VALIDATION_EXPERIMENTS}"
        )

        validation_initial_conditions = {}
        for idx, exp_num in enumerate(AIC_VALIDATION_EXPERIMENTS, start=1):
            val_key = f"val_ic_{idx}"
            if val_key not in AIC_VALIDATION_INITIAL_CONDITIONS:
                raise KeyError(
                    f"Missing {val_key} in AIC_VALIDATION_INITIAL_CONDITIONS"
                )
            ic_key = f"ic_{exp_num}"
            validation_initial_conditions[ic_key] = AIC_VALIDATION_INITIAL_CONDITIONS[val_key]

        validation_data, validation_no_noise_data = generate_data(
            AIC_VALIDATION_EXPERIMENTS,
            validation_initial_conditions,
        )

        aic_experiments = AIC_VALIDATION_EXPERIMENTS
        aic_data = validation_data
        aic_no_noise_data = validation_no_noise_data
        output_rate_file = f"{output_dir}/best_rate_models_validation_val_ic_1_val_ic_2.json"
    else:
        print(
            "STEP 8: AIC calculation and model ranking via ODE integration (variance per species)"
        )
        aic_experiments = EXPERIMENTS_TO_RUN
        aic_data = in_silico_data
        aic_no_noise_data = no_noise_data
        output_rate_file = f"{output_dir}/best_rate_models_all_experiments.json"

    best_rate_models = compare_rate_models_all_experiments(
        aic_experiments,
        aic_data,
        aic_no_noise_data,
        derivatives_dict,
        rate_models,
        include_ground_truth_model=INCLUDE_GROUND_TRUTH_MODEL_IN_AIC,
        ground_truth_rate_equation=GROUND_TRUTH_RATE_EQUATION,
        ground_truth_num_params=GROUND_TRUTH_NUM_PARAMS,
    )

    with open(output_rate_file, "w") as f:
        json.dump(best_rate_models, f, indent=4)

    if best_rate_models:
        best = best_rate_models[0]
        print(
            "Best global rate model: "
            f"AIC={best['aic']:.6f}, NLL={best['nll']:.6f}, Eq={best['equation_optimized']}"
        )
        ground_truth_best = next(
            (m for m in best_rate_models if m.get("is_ground_truth", False)),
            None,
        )
        if ground_truth_best is not None:
            delta_best_vs_ground_truth = best["aic"] - ground_truth_best["aic"]
            print(
                "Delta AIC (best - ground truth): "
                f"{delta_best_vs_ground_truth:.6f}"
            )
        plot_final_best_rate_model(
            EXPERIMENTS_TO_RUN,
            in_silico_data,
            no_noise_data,
            best,
        )
        if USE_HOLDOUT_VALIDATION_FOR_AIC:
            plot_final_best_rate_model(
                aic_experiments,
                aic_data,
                aic_no_noise_data,
                best,
                file_suffix="_Validation_AIC",
            )

    print("WORKFLOW COMPLETE")