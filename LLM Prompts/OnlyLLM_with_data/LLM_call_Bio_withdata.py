# Import required packages
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import os
import re
import numpy as np
import pandas as pd
import json

np.random.seed(1998)

############################ TOP 5 RATE MODELS EXTRACTION ##################
def top5_rate_models(json_path):
    """
    Load the top 5 rate models from a JSON file containing pre-computed SSE, AIC, and parameters data.
    
    Args:
        json_path: Path to the JSON file with rate model results
        
    Returns:
        List of top 5 rate models (first five entries in JSON order)
    """
    keys = ["equation", "optimized_equation", "nll", "num_params", "aic"]
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        results = data
    elif isinstance(data, dict):
        results = data["results"]
    else:
        raise TypeError(f"Unexpected JSON format: {type(data)}")

    # JSON is already sorted; keep original order and return first five
    top5 = results[:5]

    return [{k: model.get(k) for k in keys} for model in top5]

# Load experimental data
def load_experimental_data(json_path: str):
    """Load the experimental JSON generated from Shared."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_llm_input_text(json_path: str, experiment_ids=None):
    """Build a compact text block for selected experiments."""
    data = load_experimental_data(json_path)
    experiments = data.get("experiments", {})

    if experiment_ids is None:
        experiment_ids = sorted([int(k.split("_")[1]) for k in experiments.keys() if k.startswith("exp_")])

    lines = []
    for exp_id in experiment_ids:
        exp_key = f"exp_{exp_id}"
        if exp_key not in experiments:
            continue

        lines.append(f"Experiment {exp_id}:")
        concentrations = experiments[exp_key].get("observed_concentrations", {})
        for variable in ["B", "Sub", "P"]:
            values = concentrations.get(variable, [])
            lines.append(f"  {variable}: {values}")
        lines.append("")

    return "\n".join(lines).strip()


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
                                                     max_new_tokens=4000,
                                                     repetition_penalty=1.2,
                                                     pad_token_id=tokenizer.eos_token_id
)

# Function ANALYZE_KINETIC_MODEL
# Goal: to analyze the best kinetic equations proposed by Symbolic Regression.
def analyze_kinetic_model(info, generation_config):
    prompt = f""" You are an expert in (bio)chemical reaction kinetics. Your job is to analyze kinetic equations for a given global reaction.

    * INSTRUCTIONS:

    - You will receive the following inputs: 
        1) The global reaction.
        2) Products and reactants names (if known).
        3) The current 5 best candidate rate laws found by Symbolic Regression, with their AIC value.

    * TASK:
    - Explain why these kinetic equations could be plausible for their global reaction.
    - Your answer should also include the kinetic equations and their AIC value.
    - Consider the roles of reactants and products in the kinetic model and whether the functional dependencies are (bio)chemically reasonable.
    - Consider also the magnitude of the parameters (e.g., if a term has a very little influence on the rate, it could be negligible and the equation could be simplified by removing it).
    - Base your analysis on shared structural patterns, dominant dependencies on reactants and products, possible missing effects, negligible terms, missing terms, potential mathematical limitations, possible structural biases, and conditions under which the current models may fail.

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
best_candidates = top5_rate_models("venv/auto_discov_kin_rate_models/ADoK-S/Bioprocess/best_rate_models_all_experiments.json")
print("\n")
print(best_candidates)
print("\n")
info = {"balanced_reaction": "Biomass + Substrate → Product", 
        "products": ["P: product (protein)"],
        "reactants": ["B: biomass (bacteria), Sub: substrate (e.g. glucose)"],
        "best_candidates": best_candidates,
        "additional_info": "The system describes bacterial biomass (B) growth coupled with substrate (Sub) consumption and product (P) formation in a bioprocess. We aim to identify a kinetic expression for biomass growth (dB/dt) consistent with the coupled dynamics. Remember that the kinetic law of each species is related by this equation: r = dB/dt = -Y_(B,S)*dS/dt =  Y_(B,S)/Y_(P,S)*dP/dt." 
 }

# Test kinetic law analysis
answer = analyze_kinetic_model(info, generation_config)
print(answer)
print('\n')

# Build your output file path
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"Analysis_results_Bio1_withdata.txt")
with open(output_file, "w") as f:
    f.write(answer)


# Function GENERATE_KINETIC_MODEL
# Goal: to propose a global kinetic equation given a global reaction and the current best candidates proposed by Symbolic Regression, along with an explanation of why they could be plausible.
def generate_kinetic_model(info, generation_config, data):
    prompt = f""" You are an expert in (bio)chemical reaction kinetics. Your job is to propose plausible kinetic equations for a given global reaction.

    * INSTRUCTIONS:

    - You will receive the following inputs: 
        1) The global reaction.
        2) Products and reactants names (if known).
        3) Experimental data.
        4) The current 5 best candidate rate laws found by Symbolic Regression, with their AIC value and an explanation of why they could be plausible for the global reaction.

    * TASK:
    - Propose three kinetic equations for the following global reaction, considering the available experimental data, the current best candidates, and your (bio)chemical & mathematical knowledge.
    - The current candidates have valuable information about the reaction mechanism and the influence of each species on the rate, but they are not perfect. 
    - Modifications are allowed if they improve mechanistic consistency or reveal new dynamical behavior; avoid purely algebraic or equivalent reformulations.
    - Ensure all equations are (bio)chemically plausible and structurally consistent with known kinetic modeling forms.
    - Briefly justify each proposed equation.
    - Do not provide numerical parameter values; use symbolic parameters (k1, k2, etc.).
    - Consider the provided experimental data and assess whether the proposed equations are consistent with the observed trends and system behavior.
    - Consider whether the current candidate equations may be missing key structural effects that improve physical consistency, interpretability, or correct limiting behavior.
    - Prefer algebraic (power-law or rational) functional forms; avoid logarithmic or exponential expressions unless strongly justified.
    - Consider whether additive or baseline terms may be required to capture limiting behavior or low-concentration regimes.

    * INPUTS:
    1) Global reaction: {info["balanced_reaction"]}.
    2) Products names: ({info["products"]}). Reactants names: ({info["reactants"]}).
    3) Experimental data: {data}.
    4) Analysis of current best candidate rate laws: {info["best_candidates_analysis"]}.

    * EXAMPLE:
    The following example illustrates the expected output structure and level of detail. It is NOT intended to define the type of mechanism or domain-specific chemistry to be used in the actual problem.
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

    In the actual task, mechanisms and functional forms must be consistent with (bio)chemical and bioprocess kinetics.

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
with open(os.path.join(os.environ.get("TMPDIR", "."), f"Analysis_results_Bio1_withdata.txt"), "r") as f:
    analysis = f.read()

# Parameters for the generation
info = {"balanced_reaction": "Biomass + Substrate → Product", 
        "products": ["P: product (protein)"],
        "reactants": ["B: biomass (bacteria), Sub: substrate (e.g. glucose)"],
        "best_candidates_analysis": analysis
 }

json_path = "venv/auto_discov_kin_rate_models/ADoK-S/Bioprocess/synthetic_data_step1.json"
data = build_llm_input_text(json_path, experiment_ids=[1, 2, 3, 4, 5, 6, 7])

# Test of kinetic law generation
answer = generate_kinetic_model(info, generation_config, data)
print(answer)
print('\n')

# Build your output file path
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"Kinetic_law_results_Bio1_withdata.txt")
with open(output_file, "w") as f:
    f.write(answer)