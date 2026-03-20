# Import packages
import csv
import json
import os
import re
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

np.random.seed(1998)

"##############################################################################"
"###################### CONFIGURATION - SAME AS ITERATIVE #####################"
"##############################################################################"

EXPERIMENTS_TO_RUN = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

ALL_INITIAL_CONDITIONS = {
    "ic_1": np.array([1, 8, 2, 3]),
    "ic_2": np.array([5, 8, 0, 0.5]),
    "ic_3": np.array([5, 3, 0, 0.5]),
    "ic_4": np.array([2.00574182, 8, 0, 1.11689891]),
    "ic_5": np.array([5, 5.01177282, 0, 0.5]),
    "ic_6": np.array([1.96423758, 7.41804453, 0.06098407, 1.80105469]),
    "ic_7": np.array([1.36469103, 8, 2, 2.07447026]),
    "ic_8": np.array([5, 8, 2, 0.73735338]),
    "ic_9": np.array([5, 3, 2.77555756e-17, 3]),
    "ic_10": np.array([1.28434308, 8, 3.07392536e-05, 0.5]),
}

TIMESTEPS = 30
TIME = np.linspace(0, 10, TIMESTEPS)
T_SPAN = [0, np.max(TIME)]
T_EVAL = list(TIME)
NOISE_STD = 0.2
DEFAULT_MODEL = "(0.3183767*H*T/(1.39611670139507*B + T))"
DEFAULT_OUTPUT_DIR = "ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene/Own/Parameter Estimation"

# Simple user settings (edit these directly)
MODEL_TO_FIT = "0.42224386*H*T/(1.37398357160819*B + T + 1.5477848)"
MULTISTART = 5
OUTPUT_DIR = DEFAULT_OUTPUT_DIR

# Speed/performance settings for parameter estimation
ODE_METHOD = "RK23"
ODE_RTOL = 5e-4
ODE_ATOL = 1e-6
OPT_TOL = 1e-6
OPT_MAXITER = 80
OPT_MAXFUN = 240
OPT_FTOL = 1e-8
OPT_GTOL = 1e-6
STATE_ABS_MAX = 1e6
RATE_ABS_MAX = 1e6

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
    num_species = 4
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


"##############################################################################"
"############################## CSV output helpers #############################"
"##############################################################################"


def save_generated_data_csv(experiments, in_silico_data, no_noise_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    header = "Time,T,H,B,M"
    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        noisy = in_silico_data[exp_key]
        noiseless = no_noise_data[exp_key]

        noisy_table = np.column_stack((TIME, noisy.T))
        noiseless_table = np.column_stack((TIME, noiseless.T))

        noisy_path = os.path.join(output_dir, f"exp_{exp_num}_noisy.csv")
        noiseless_path = os.path.join(output_dir, f"exp_{exp_num}_noiseless.csv")

        np.savetxt(noisy_path, noisy_table, delimiter=",", header=header, comments="")
        np.savetxt(noiseless_path, noiseless_table, delimiter=",", header=header, comments="")


"##############################################################################"
"############################# Parameter estimation ############################"
"##############################################################################"


def prepare_equation_for_eval(equation):
    return (
        str(equation)
        .replace("T", "z[0]")
        .replace("H", "z[1]")
        .replace("B", "z[2]")
        .replace("M", "z[3]")
        .replace("exp", "np.exp")
    )


def SR_model(z0, equation_code, t_span, t_eval_d, params=None):

    if params is None:
        params = np.array([])
    else:
        params = np.asarray(params, dtype=float)

    def nest(t, z):
        p = params
        if not np.all(np.isfinite(z)) or np.max(np.abs(z)) > STATE_ABS_MAX:
            raise FloatingPointError("State exploded")
        rate = eval(equation_code, {"np": np}, {"z": z, "p": p})
        if not np.isfinite(rate) or abs(rate) > RATE_ABS_MAX:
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
        method=ODE_METHOD,
        t_eval=t_eval_d,
        rtol=ODE_RTOL,
        atol=ODE_ATOL,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y


def parameterize_equation(equation):
    numeric_pattern = re.compile(r"(\*\*|)([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)")
    initial_guess = []

    def replace_numeric(match):
        if match.group(1) == "**":
            return match.group(0)

        idx = len(initial_guess)
        initial_guess.append(float(match.group(2)))
        return f"{match.group(1)}p[{idx}]"

    parameterized_equation = numeric_pattern.sub(replace_numeric, equation)
    return parameterized_equation, np.array(initial_guess, dtype=float)


def apply_parameters_to_equation(parameterized_equation, params):
    fitted_equation = parameterized_equation
    for i, value in enumerate(np.asarray(params, dtype=float)):
        fitted_equation = fitted_equation.replace(f"p[{i}]", str(value))
    return fitted_equation


def model_sse(params, equation_code, experiments, initial_conditions, in_silico_data):
    params_arr = np.asarray(params, dtype=float)
    penalty = 1e8 + 1e3 * float(np.sum(params_arr**2))
    total_sse = 0.0

    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        ic_key = f"ic_{exp_num}"

        if exp_key not in in_silico_data or ic_key not in initial_conditions:
            continue

        observations = in_silico_data[exp_key]
        ic = initial_conditions[ic_key]

        try:
            prediction = SR_model(ic, equation_code, T_SPAN, T_EVAL, params)
        except Exception:
            return penalty

        if prediction.shape != observations.shape or not np.all(np.isfinite(prediction)):
            return penalty

        total_sse += np.sum((observations - prediction) ** 2)

    if not np.isfinite(total_sse):
        return penalty

    return total_sse


def estimate_model_parameters(sym_model, experiments, initial_conditions, in_silico_data, multistart=20):
    equation = str(sym_model[0])
    parameterized_equation, initial_guess = parameterize_equation(equation)
    equation_for_eval = prepare_equation_for_eval(parameterized_equation)
    equation_code = compile(equation_for_eval, "<parameterized_rate_model>", "eval")

    print("  Parameterized model:", parameterized_equation)
    if initial_guess.size > 0:
        print("  Initial parameter values:", initial_guess)

    if initial_guess.size == 0:
        sse = model_sse(np.array([]), equation_code, experiments, initial_conditions, in_silico_data)
        return {
            "equation_original": [equation],
            "equation_parameterized": [parameterized_equation],
            "equation_fitted": [parameterized_equation],
            "parameters": np.array([]),
            "sse": sse,
        }

    scale = np.maximum(np.abs(initial_guess), 1.0)
    lower_bound = initial_guess - 10 * scale
    upper_bound = initial_guess + 10 * scale
    bounds = [(lower_bound[i], upper_bound[i]) for i in range(initial_guess.size)]

    best_params = initial_guess.copy()
    best_sse = model_sse(best_params, equation_code, experiments, initial_conditions, in_silico_data)
    baseline_sse = float(best_sse)

    print(
        f"  Optimization settings | multistart={multistart}, method={ODE_METHOD}, "
        f"rtol={ODE_RTOL}, atol={ODE_ATOL}, maxiter={OPT_MAXITER}, maxfun={OPT_MAXFUN}"
    )
    print(f"  Baseline SSE (initial params): {baseline_sse:.6g}")

    for i in range(multistart):
        x0 = initial_guess.copy() if i == 0 else np.random.uniform(lower_bound, upper_bound)
        print(f"  Start {i + 1}/{multistart} | running L-BFGS-B...")
        res = minimize(
            model_sse,
            x0,
            args=(equation_code, experiments, initial_conditions, in_silico_data),
            method="L-BFGS-B",
            bounds=bounds,
            tol=OPT_TOL,
            options={
                "maxiter": OPT_MAXITER,
                "maxfun": OPT_MAXFUN,
                "ftol": OPT_FTOL,
                "gtol": OPT_GTOL,
            },
        )

        current_sse = float(res.fun) if np.isfinite(res.fun) else 1e99
        print(
            f"  Start {i + 1}/{multistart} | SSE={current_sse:.6g} | "
            f"nfev={res.nfev} | nit={res.nit} | success={res.success}"
        )

        if np.isfinite(res.fun) and res.fun < best_sse:
            best_sse = float(res.fun)
            best_params = res.x.copy()

    improvement = baseline_sse - best_sse
    if improvement > 0:
        print(f"  Best improvement over baseline: {improvement:.6g}")
    else:
        print("  No improvement over baseline; keeping initial parameters.")

    fitted_equation = apply_parameters_to_equation(parameterized_equation, best_params)

    return {
        "equation_original": [equation],
        "equation_parameterized": [parameterized_equation],
        "equation_fitted": [fitted_equation],
        "parameters": best_params,
        "sse": best_sse,
    }


def save_parameter_estimation_result(result, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, "parameter_estimation_result.json")
    csv_path = os.path.join(output_dir, "parameter_estimation_result.csv")

    payload = {
        "equation_original": result["equation_original"][0],
        "equation_parameterized": result["equation_parameterized"][0],
        "equation_fitted": result["equation_fitted"][0],
        "parameters": np.asarray(result["parameters"]).tolist(),
        "sse": float(result["sse"]),
    }

    with open(json_path, "w") as f:
        json.dump(payload, f, indent=4)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["equation_original", "equation_parameterized", "equation_fitted", "parameters", "sse"])
        writer.writerow(
            [
                payload["equation_original"],
                payload["equation_parameterized"],
                payload["equation_fitted"],
                "; ".join([str(p) for p in payload["parameters"]]),
                payload["sse"],
            ]
        )


def run_parameter_estimation(model_equation, multistart, output_dir):
    print("STEP 1: Regenerate the same synthetic data setup as iterative pipeline")
    initial_conditions = build_initial_conditions(EXPERIMENTS_TO_RUN)
    in_silico_data, no_noise_data = generate_data(EXPERIMENTS_TO_RUN, initial_conditions)
    save_generated_data_csv(EXPERIMENTS_TO_RUN, in_silico_data, no_noise_data, output_dir)

    print("STEP 2: Estimate parameters for the provided model")
    sym_model = [model_equation]
    estimated_model = estimate_model_parameters(
        sym_model,
        EXPERIMENTS_TO_RUN,
        initial_conditions,
        in_silico_data,
        multistart=multistart,
    )

    save_parameter_estimation_result(estimated_model, output_dir)

    print("Equation (original):", estimated_model["equation_original"][0])
    print("Equation (parameterized):", estimated_model["equation_parameterized"][0])
    print("Equation (fitted):", estimated_model["equation_fitted"][0])
    print("Estimated parameters:", estimated_model["parameters"])
    print("Fit SSE:", estimated_model["sse"])
    print("Saved outputs in:", output_dir)

    return estimated_model


if __name__ == "__main__":
    run_parameter_estimation(MODEL_TO_FIT, MULTISTART, OUTPUT_DIR)
