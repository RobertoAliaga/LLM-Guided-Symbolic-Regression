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
    keys = ["equation", "equation_param", "nll", "num_params", "aic"]
    
    with open(json_path, 'r') as f:
        results = json.load(f)
    
    # JSON is already sorted; keep original order and return first five
    top5 = results[:5]

    return [{k: model.get(k) for k in keys} for model in top5]


#################### LLM CALLING ####################
access_token = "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"

# Model selection and trust_remote_code 
model_name = "Qwen/Qwen3-14B"
#model_name = "Qwen/Qwen3-8B"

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

    * OUTPUT FORMAT:
    - Analyze each of the 5 candidate rate laws separately, including its equation, AIC value, and a brief explanation.
    - End with an overall assessment of the candidates.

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
best_candidates = top5_rate_models("venv/auto_discov_kin_rate_models/ADoK-S/Bioprocess/best_rate_models_all_experiments1.json")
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
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"Analysis_results_Bio_LI1_1.txt")
with open(output_file, "w") as f:
    f.write(answer)


# Function GENERATE_KINETIC_MODEL
# Goal: to propose a global kinetic equation given a global reaction and the current best candidates proposed by Symbolic Regression, along with an explanation of why they could be plausible.
def generate_kinetic_model(info, generation_config):
    prompt = f""" You are an expert in (bio)chemical reaction kinetics. Your job is to propose plausible kinetic equations for a given global reaction.

    * INSTRUCTIONS:

    - You will receive the following inputs: 
        1) The global reaction.
        2) Products and reactants names (if known).
        3) The current 5 best candidate rate laws found by Symbolic Regression, with their AIC value and an explanation of why they could be plausible for the global reaction.

    * TASK:
    - Propose three kinetic equations for the following global reaction, considering the available experimental data, the current best candidates, and your (bio)chemical & mathematical knowledge.
    - The current candidates have valuable information about the reaction mechanism and the influence of each species on the rate, but they are not perfect. 
    - Modifications are allowed if they improve mechanistic consistency or reveal new dynamical behavior; avoid purely algebraic or equivalent reformulations.
    - Ensure all equations are (bio)chemically plausible and structurally consistent with known kinetic modeling forms.
    - Briefly justify each proposed equation.
    - Do not provide numerical parameter values; use symbolic parameters (k1, k2, etc.).
    - Consider whether the current candidate equations may be missing key structural effects that improve physical consistency, interpretability, or correct limiting behavior.
    - Prefer algebraic (power-law or rational) functional forms; avoid logarithmic or exponential expressions unless strongly justified.
    - Consider whether additive or baseline terms may be required to capture limiting behavior or low-concentration regimes.
    - Mechanisms and functional forms must be consistent with (bio)chemical and bioprocess kinetics.

    * INPUTS:
    1) Global reaction: {info["balanced_reaction"]}.
    2) Products names: ({info["products"]}). Reactants names: ({info["reactants"]}).
    3) Analysis of current best candidate rate laws: {info["best_candidates_analysis"]}.

    * FORMAT:
    - Present the 3 proposed kinetic equations separately, each followed by a brief explanation.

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
with open(os.path.join(os.environ.get("TMPDIR", "."), f"Analysis_results_Bio_LI1_1.txt"), "r") as f:
    analysis = f.read()

# Parameters for the generation
info = {"balanced_reaction": "Biomass + Substrate → Product", 
        "products": ["P: product (protein)"],
        "reactants": ["B: biomass (bacteria), Sub: substrate (e.g. glucose)"],
        "best_candidates_analysis": analysis
 }

# Test of kinetic law generation
answer = generate_kinetic_model(info, generation_config)
print(answer)
print('\n')

# Build your output file path
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"Kinetic_law_results_Bio_LI1_1.txt")
with open(output_file, "w") as f:
    f.write(answer)