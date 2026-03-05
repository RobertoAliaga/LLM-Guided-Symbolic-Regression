# Import required packages
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import os
import re
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sympy import simplify

np.random.seed(1998)

############################ TOP 5 RATE MODELS EXTRACTION ##################
def top5_rate_models(experiments=(1, 2, 3, 4, 5, 6, 7)):
    base_dir = "venv/auto_discov_kin_rate_models/ADoK-S/Hydrodealkylation of Toluene"
    second_paper_dir = f"{base_dir}/Rate Models"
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
        #"ic_6": np.array([1.94826324, 7.50278396, 1.23241117, 2.50459284]),
        #"ic_7": np.array([2.55993151, 5.65413, 0.34092095, 2.33720479]),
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

    rate_files = {s: f"{second_paper_dir}/rate_{s}_global/hall_of_fame.csv" for s in species}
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

    results.sort(key=lambda x: x["AIC"])
    return results[:5]


#################### LLM CALLING ####################
access_token = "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"

# Model selection and trust_remote_code 
model_name = "Qwen/Qwen3-14B"
#model_name = "Qwen/Qwen3-30B-A3B-GPTQ-Int4"
#model_name = "Qwen/Qwen3-30B-A3B-FP8"

# Model options
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype = "auto", device_map = "auto", token = access_token)

# Tokenizer selection for the model
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Configuration of the response
generation_config = GenerationConfig.from_pretrained(model_name, 
                                                     do_sample=True,
                                                     temperature=0.6,
                                                     top_k=20,
                                                     top_p=0.95,
                                                     min_p=0,
                                                     max_new_tokens=2500,
                                                     repetition_penalty=1.2,
                                                     pad_token_id=tokenizer.eos_token_id
)

# Function ANALYZE_KINETIC_MODEL
# Goal: to analyze the best kinetic equations proposed by Symbolic Regression.
def analyze_kinetic_model(info, generation_config):
    prompt = f""" You are an expert in chemical reaction kinetics. Your job is to analyze kinetic equations for a given global reaction.

    * INSTRUCTIONS:

    - You will receive the following inputs: 
        1) The global reaction.
        2) Products and reactants names (if known).
        3) The current 5 best candidate rate laws found by Symbolic Regression, with their AIC value.

    * TASK:
    - Explain why these kinetic equations could be plausible for their global reaction.
    - Your answer should also include the kinetic equations and their AIC value.
    - Consider the experimental conditions and the chemical nature of the reactants and products in your analysis.

    * INPUTS:
    1) Global reaction: {info["balanced_reaction"]}.
    2) Products names: ({info["products"]}). Reactants names: ({info["reactants"]}).
    3) Current best candidate rate laws: {info["best_candidates"]}.
    4) Additional information: {info["additional_info"]}.

    * EXAMPLE:
    BEGINNING OF EXAMPLE
    1) Global reaction: CO + 1/2 O2 → CO2.

    2) Products names: ("Carbon dioxide (CO2): CO2").
       Reactants names: ("Carbon monoxide (CO): CO", "Oxygen (O2): O2").

    3) Current best candidate rate laws (AIC in parentheses):
    - (k1 * KCO * CO * KO2 * O2) / (1 + KCO * CO + KO2 * O2)^2          (AIC = 95.2)
    - (k2 * CO * O2) / (1 + KCO * CO)                                   (AIC = 101.8)
    - k3 * CO * O2                                                      (AIC = 128.4)
    - (k4 * CO) / (1 + KCO * CO)                                        (AIC = 110.6)
    - k5 * CO^2 * O2                                                    (AIC = 140.3)

    4) Additional information: Reaction carried out over a solid metal catalyst at constant temperature.

    Answer:

    The rate law r = (k1 * KCO * CO * KO2 * O2) / (1 + KCO * CO + KO2 * O2)^2 (AIC = 95.2) is highly plausible. This expression is characteristic of a Langmuir–Hinshelwood mechanism in which both CO and O2 adsorb onto the catalyst surface before reacting. The denominator accounts for competitive adsorption and site saturation effects. The squared term suggests that two surface sites are involved in the rate-determining step. Its lowest AIC value strongly supports this model statistically and mechanistically.
    The expression r = (k2 * CO * O2) / (1 + KCO * CO) (AIC = 101.8) is also mechanistically reasonable. It implies that CO adsorption significantly affects surface coverage, while oxygen adsorption may be less limiting. This could correspond to a scenario where O2 dissociation is rapid and surface coverage by CO controls the rate.
    The simple power-law model r = k3 * CO * O2 (AIC = 128.4) assumes elementary bimolecular kinetics without adsorption limitations. While this form may approximate behavior at low surface coverage, it neglects catalytic surface saturation effects and is therefore less physically representative of heterogeneous catalysis.
    The rate law r = (k4 * CO) / (1 + KCO * CO) (AIC = 110.6) suggests that oxygen is present in excess and that CO adsorption limits the rate. This could be plausible under oxygen-rich conditions, but it does not explicitly account for oxygen participation in the surface reaction step.
    Finally, r = k5 * CO^2 * O2 (AIC = 140.3) is the least plausible both statistically and mechanistically. A second-order dependence on CO would imply simultaneous interaction of two CO molecules in the rate-determining step, which is unlikely for this catalytic oxidation mechanism.
    Overall, the Langmuir-Hinshelwood-type expression provides the best balance between statistical support (lowest AIC) and mechanistic consistency with surface-mediated catalysis.
    END OF EXAMPLE

    * NOW, ANALYZE THE KINETIC EQUATIONS:
    """

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    model.generation_config = generation_config
    outputs = model.generate(**inputs, generation_config=generation_config)
    # Only decode the new tokens (response without prompt)
    new_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
    analysis_kinetic_model = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return analysis_kinetic_model

# Parameters for the analysis
best_candidates = top5_rate_models(experiments=(1,2,3,4,5))
print("\n")
print(best_candidates)
print("\n")
info = {"balanced_reaction": "C6H5CH3 + H2 ↔ C6H6 + CH4", 
        "products": ["Benzene (B): C6H6", "Methane (M): CH4"],
        "reactants": ["Toluene (T): C6H5CH3", "Hydrogen (H): H2"],
        "best_candidates": best_candidates,
        "additional_info": "Remember that the kinetic law of each species is related by this equation: r = -dT/dt = -dH/dt = dB/dt = dM/dt. Data is noisy and the reaction is reversible." 
 }

# Test kinetic law analysis
answer = analyze_kinetic_model(info, generation_config)
print(answer)
print('\n')

# Build your output file path
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"Analysis_results.txt")
with open(output_file, "w") as f:
    f.write(answer)


# Function GENERATE_KINETIC_MODEL
# Goal: to propose a global kinetic equation given a global reaction and the current best candidates proposed by Symbolic Regression, along with an explanation of why they could be plausible.
def generate_kinetic_model(info, generation_config):
    prompt = f""" You are an expert in chemical reaction kinetics. Your job is to propose plausible kinetic equations for a given global reaction.

    * INSTRUCTIONS:

    - You will receive the following inputs: 
        1) The global reaction.
        2) Products and reactants names (if known).
        3) The current 5 best candidate rate laws found by Symbolic Regression, with their AIC value and an explanation of why they could be plausible for the global reaction.

    * TASK:
    - Propose one or two kinetic equation for the following global reaction, considering the available experimental data, the current best candidates, and your chemical knowledge.
    - The proposed equations CANNOT be the same as any of the current best candidates. Consider you can include new terms, remove existing terms, or change the exponent of the existing terms.
    - Give a brief explanation of the proposed kinetic equation.
    - It is not necessary to provide numbers for the parameters, but the structure of the equation must be clear (e.g., if you propose a term with a parameter, write it as k1, k2, etc.).

    * INPUTS:
    1) Global reaction: {info["balanced_reaction"]}.
    2) Products names: ({info["products"]}). Reactants names: ({info["reactants"]}).
    3) Analysis of current best candidate rate laws: {info["best_candidates_analysis"]}.

    * EXAMPLE:
    BEGINNING OF EXAMPLE
    1) Global reaction: CO + 1/2 O2 → CO2.

    2) Products names: ("Carbon dioxide (CO2): CO2").
       Reactants names: ("Carbon monoxide (CO): CO", "Oxygen (O2): O2").

    3) Analysis of current best candidate rate laws:
    - (k1 * KCO * CO * KO2 * O2) / (1 + KCO * CO + KO2 * O2)^2  (AIC = 95.2)  → Plausible Langmuir–Hinshelwood mechanism with competitive adsorption.

    - (k2 * CO * O2) / (1 + KCO * CO)  (AIC = 101.8)  → CO adsorption controls surface coverage.

    - k3 * CO * O2  (AIC = 128.4)  → Simple bimolecular power-law behavior.

    - (k4 * CO) / (1 + KCO * CO)  (AIC = 110.6)  → Oxygen in excess, CO adsorption limiting.

    - k5 * CO^2 * O2  (AIC = 140.3)  → Second-order in CO, less mechanistically justified.

    Answer:

    A plausible new kinetic equation is r = (k6 * KCO * CO * (KO2 * O2)^(1/2)) / (1 + KCO * CO + KO2 * O2)

    This expression differs from all previous candidates because:
    - The denominator is first order (not squared).
    - Oxygen appears with a fractional exponent (1/2).
    - Both adsorption terms are retained but modified.

    Mechanistically, this rate law could correspond to a scenario in which oxygen dissociatively adsorbs on the catalyst surface, generating two adsorbed oxygen atoms per O2 molecule. The square-root dependence on O2 reflects equilibrium dissociation before the rate-determining surface reaction. 
    The single-power denominator suggests moderate surface coverage where saturation effects exist but do not require a squared site balance term. This could represent a regime where only one surface site is involved in the rate-determining step, while competitive adsorption still influences the kinetics.
    Thus, this new equation integrates features of Langmuir-Hinshelwood behavior while introducing dissociative oxygen adsorption, making it mechanistically distinct from the previous candidates.
    END OF EXAMPLE

    * NOW, GENERATE THE NEW KINETIC EQUATION:
    """

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    model.generation_config = generation_config
    outputs = model.generate(**inputs, generation_config=generation_config)
    # Only decode the new tokens (response without prompt)
    new_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
    proposed_kinetic_model = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return proposed_kinetic_model

# Read the analysis results from the previous step
with open(os.path.join(os.environ.get("TMPDIR", "."), f"Analysis_results.txt"), "r") as f:
    analysis = f.read()

# Parameters for the generation
info = {"balanced_reaction": "C6H5CH3 + H2 ↔ C6H6 + CH4", 
        "products": ["Benzene (B): C6H6", "Methane (M): CH4"],
        "reactants": ["Toluene (T): C6H5CH3", "Hydrogen (H): H2"],
        "best_candidates_analysis": analysis
 }

# Test of kinetic law generation
answer = generate_kinetic_model(info, generation_config)
print(answer)
print('\n')

# Build your output file path
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"Kinetic_law_results.txt")
with open(output_file, "w") as f:
    f.write(answer)