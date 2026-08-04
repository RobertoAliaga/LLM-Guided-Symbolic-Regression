# Import required packages
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import os
import re
import numpy as np
import pandas as pd
import json
from typing import Dict, Any

np.random.seed(1998)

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

# Load experimental data
def load_experimental_data(json_path: str) -> Dict[str, Any]:
    """Load the experimental JSON generated from Shared."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_llm_input_text(json_path: str, experiment_ids=None) -> str:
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

# Function GENERATE_KINETIC_MODEL
# Goal: to propose a global kinetic equation given a global reaction and the current best candidates proposed by Symbolic Regression, along with an explanation of why they could be plausible.
def generate_kinetic_model(info, generation_config, data):
    prompt = f""" You are an expert in (bio)chemical reaction kinetics. Your job is to propose plausible kinetic equations for a given global reaction.

    * INSTRUCTIONS:
    - You will receive the following inputs: 
        1) The global reaction.
        2) Products and reactants names (if known).
        3) Experimental data.
        4) Additional information.

    * TASK:
    - Propose five kinetic equations for the biomass change in time following global reaction, considering your (bio)chemical & mathematical knowledge.
    - Ensure all equations are (bio)chemically plausible and structurally consistent with known kinetic modeling forms.
    - Briefly justify each proposed equation.
    - Do not provide numerical parameter values; use symbolic parameters (k1, k2, etc.).
    - Prefer algebraic (power-law or rational) functional forms; avoid logarithmic or exponential expressions unless strongly justified.
    - Consider the provided experimental data and assess whether the proposed equations are consistent with the observed trends and system behavior.
    - Consider whether additive or baseline terms may be required to capture limiting behavior or low-concentration regimes.

    * INPUTS:
    1) Global reaction: {info["balanced_reaction"]}.
    2) Products names: ({info["products"]}). Reactants names: ({info["reactants"]}).
    3) Experimental data: {data}.
    4) Additional information: {info["additional_info"]}.
    
    * EXAMPLE:
    The following example illustrates the expected output structure and level of detail. It is NOT intended to define the type of mechanism or domain-specific chemistry to be used in the actual problem.
    BEGINNING OF EXAMPLE
    1) Global reaction: CO + 1/2 O2 → CO2.

    2) Products names: ("Carbon dioxide (CO2): CO2").
       Reactants names: ("Carbon monoxide (CO): CO", "Oxygen (O2): O2").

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

    * In the actual task, mechanisms and functional forms must be consistent with (bio)chemical and (bio)process kinetics.

    * NOW, GENERATE THE NEW 5 KINETIC EQUATIONS:
    """

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    model.generation_config = generation_config
    outputs = model.generate(**inputs, generation_config=generation_config)
    # Only decode the new tokens (response without prompt)
    new_tokens = outputs[0][inputs['input_ids'].shape[-1]:]
    proposed_kinetic_model = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return proposed_kinetic_model

# Parameters for the generation
info = {"balanced_reaction": "Biomass + Substrate → Product", 
        "products": ["P: product (protein)"],
        "reactants": ["B: biomass (bacteria), Sub: substrate (e.g. glucose)"],
        "additional_info": "The system describes bacterial biomass (B) growth coupled with substrate (Sub) consumption and product (P) formation in a bioprocess. We aim to identify a kinetic expression for biomass growth (dB/dt) consistent with the coupled dynamics. Remember that the kinetic law of each species is related by this equation: r = dB/dt = -Y_(B,S)*dS/dt =  Y_(B,S)/Y_(P,S)*dP/dt." 
 }

json_path = "venv/auto_discov_kin_rate_models/ADoK-S/Bioprocess/synthetic_data_step1.json"
data = build_llm_input_text(json_path, experiment_ids=[1, 2])

# Test of kinetic law generation
answer = generate_kinetic_model(info, generation_config, data)
print(answer)
print('\n')

# Build your output file path
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"Kinetic_law_results_Bio_LLM_withdata.txt")
with open(output_file, "w") as f:
    f.write(answer)