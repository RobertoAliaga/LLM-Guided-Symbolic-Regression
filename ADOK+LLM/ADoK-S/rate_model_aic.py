import os
import re

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sympy import simplify

np.random.seed(1998)

def top5_rate_models(experiments=(1, 2, 3, 4, 5, 6, 7)):
    base_dir = "ADOK+LLM/ADoK-S/Hydrodealkylation of Toluene"
    second_paper_dir = f"{base_dir}/Second Paper Data"
    species = ["T", "H", "B", "M"]
    stoich_coeffs = {"T": -1, "H": -1, "B": 1, "M": 1}
    timesteps = 30
    time = np.linspace(0, 10, timesteps)
    t_span = [0, np.max(time)]
    t_eval = list(time)
    noise_std = 0.2

    all_initial_conditions = {
        "ic_1": np.array([1, 8, 2, 3]),
        "ic_2": np.array([5, 8, 0, 0.5]),
        "ic_3": np.array([5, 3, 0, 0.5]),
        "ic_4": np.array([1, 3, 0, 3]),
        "ic_5": np.array([1, 8, 2, 0.5]),
        "ic_6": np.array([1.94826324, 7.50278396, 1.23241117, 2.50459284]),
        "ic_7": np.array([2.55993151, 5.65413, 0.34092095, 2.33720479]),
    }

    def kinetic_model(t, z):
        k_1, k_2, k_3 = 2, 9, 5
        rate = (k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0])
        return [-rate, -rate, rate, rate]

    def rate_n_param(equations):
        eq_strings, param_counts = [], []
        for eq in equations:
            eq_s = str(simplify(eq))
            tokens = re.findall(r"(\*{2}|\*{0})(\d+\.?\d*)", eq_s)
            count = sum(1 for op, _ in tokens if op != "**")
            eq_strings.append(eq_s)
            param_counts.append(int(count))
        return eq_strings, param_counts

    def simulate_from_rate(eq_str, observed_conc):
        z0 = observed_conc[:, 0]
        eq_eval = eq_str.replace("exp", "np.exp")

        def ode_system(t, z):
            try:
                rate_val = eval(eq_eval, {"np": np}, {"T": z[0], "H": z[1], "B": z[2], "M": z[3]})
                if not np.isfinite(rate_val):
                    raise FloatingPointError("non-finite")
            except Exception:
                rate_val = 1e99
            return [stoich_coeffs[s] * rate_val for s in species]

        try:
            sol = solve_ivp(ode_system, t_span, z0, t_eval=t_eval, method="RK45")
            if (not sol.success) or sol.y.shape != observed_conc.shape:
                return np.full_like(observed_conc, 1e99, dtype=float)
            return np.clip(sol.y, 0, 1e99)
        except Exception:
            return np.full_like(observed_conc, 1e99, dtype=float)

    rate_files = {s: f"{second_paper_dir}/hall_of_fame_rate_{s}.csv" for s in species}
    candidates, seen = [], set()

    for source_species, path in rate_files.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}")
        equations = pd.read_csv(path)["Equation"].astype(str).values.tolist()
        eq_strings, param_counts = rate_n_param(equations)
        for eq, p in zip(eq_strings, param_counts):
            if eq in seen:
                continue
            seen.add(eq)
            candidates.append((eq, int(p), source_species))

    in_silico_data = {}
    noise = [np.random.normal(0, noise_std, size=(len(species), timesteps)) for _ in experiments]
    for i, exp_num in enumerate(experiments):
        ic = all_initial_conditions[f"ic_{exp_num}"]
        sol = solve_ivp(kinetic_model, t_span, ic, t_eval=t_eval, method="RK45")
        in_silico_data[f"exp_{exp_num}"] = np.clip(sol.y + noise[i], 0, 1e99)

    n_points = sum(in_silico_data[f"exp_{exp}"].size for exp in experiments)
    results = []
    for eq, num_params, source_species in candidates:
        sse = 0.0
        for exp_num in experiments:
            obs = in_silico_data[f"exp_{exp_num}"]
            pred = simulate_from_rate(eq, obs)
            sse += float(np.sum((obs - pred) ** 2))
        aic = 2 * num_params + n_points * np.log(sse / n_points) if sse > 0 else 1e99
        results.append(
            {
                "equation": eq,
                "source_rate_file": source_species,
                "num_params": int(num_params),
                "sse": float(sse),
                "AIC": float(aic),
            }
        )

    results.sort(key=lambda x: x["aic"])
    return results[:5]
