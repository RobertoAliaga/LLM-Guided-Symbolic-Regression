# Import required packages
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
access_token = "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"

# Model selection and trust_remote_code 
model_name = "Qwen/Qwen3-14B"

# Model options
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype = "auto", device_map = "auto")

# Tokenizer selection for the model
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Configuration of the response
generation_config = GenerationConfig.from_pretrained(model_name, 
                                                     do_sample=True,
                                                     temperature=0.6,
                                                     top_k=20,
                                                     top_p=0.95,
                                                     min_p=0,
                                                     max_new_tokens=2000,
                                                     repetition_penalty=1.2,
                                                     pad_token_id=tokenizer.eos_token_id
)

# Function GENERATE_KINETIC_MODEL
# Goal: to propose a global kinetic equation given a global reaction.
def generate_kinetic_model(info, generation_config):
    prompt = f""" You are an expert in chemical reaction kinetics. Your job is to propose plausible kinetic equations for a given global reaction.

    * INSTRUCTIONS:

    - You will receive the following inputs: 
        1) The global reaction.
        2) Products and reactants names (if known).
        3) The available experimental (concentration vs time) data. 
        4) The current 2 best candidate rate laws found by Symbolic Regression, with their AIC value.

    * TASK:
    - Propose a NEW kinetic equation for the following GLOBAL reaction, considering the available experimental data and the current best candidates.
    - The proposed equation CANNOT be the same as any of the current best candidates. Consider you can include new terms, remove existing terms, or change the exponent of the existing terms.
    - You can use all the products and reactants names in the proposed kinetic equation, but you are not obligated to use all of them. You can also include new terms that are not present in the current best candidates.
    - Give a brief explanation of the proposed kinetic equation.

    * INPUTS:
    1) Global reaction: {info["balanced_reaction"]}.
    2) Products names: ({info["products"]}). Reactants names: ({info["reactants"]}).
    3) Available experimental data: {info["available_data"]}.
    4) Current best candidate rate laws: {info["best_candidates"]}.
    5) Additional information: {info["additional_info"]}.

    * EXAMPLE:
    BEGINNING OF EXAMPLE
    1) Global reaction: CH3CH2OH + O2 → CH3COOH + H2O.
    2) Products names: ("Acetic Acid (A): CH3COOH", "Water (W): H2O"). Reactants names: ("Ethanol (E): CH3CH2OH", "Oxygen (O2): O2").
    3) Available experimental data: -
    4) Current best candidate rate law: -

    Answer: r = k1 * [E] * [O2]^(1/2) considering the first step of the mechanism is the determinant step.
    END OF EXAMPLE

    * NOW, GENERATE THE KINETIC EQUATIONS:
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Ensure inputs are on the same device as the model (GPU/CPU/offload)
    #device = next(model.parameters()).device
    #inputs = {k: v.to(device) for k, v in inputs.items()}

    model.generation_config = generation_config
    outputs = model.generate(**inputs, generation_config=generation_config)
    proposed_kinetic_model = tokenizer.decode(outputs[0].cpu(), skip_special_tokens=True)

    return proposed_kinetic_model

# Test for Experiment 1
info = {"balanced_reaction": "C6H5CH3 + H2 ↔ C6H6 + CH4", 
        "products": ["Benzene (B): C6H6", "Methane (M): CH4"],
        "reactants": ["Toluene (T): C6H5CH3", "Hydrogen (H): H2"],
        "available_data": {"Time [h]": [ 0, 0.345, 0.69, 1.034, 1.379, 1.724, 2.069, 2.414, 2.759, 3.103, 3.448, 3.793, 4.138, 4.483, 4.828, 5.172, 5.517, 5.862, 6.207, 6.552, 6.897, 7.241, 7.586, 7.931, 8.276, 8.621, 8.966, 9.31, 9.655, 10],
                           "Toluene concentration [mol/L]": [1.308, 0.87, 0.805, 0.38, 0.665, 0.244, 0.151, 0.0, 0.098, 0.0, 0.002, 0.143, 0.376, 0.0, 0.307, 0.0, 0.176, 0.0, 0.183, 0.161, 0.136, 0.399, 0.03, 0.134, 0.0, 0.0, 0.234, 0.227, 0.053, 0.0],
                           "Hydrogen concentration [mol/L]": [8.182, 7.676, 8.015, 7.659, 7.343, 7.446, 7.28, 7.466, 7.186, 7.104, 6.85, 7.388, 7.329, 6.986, 7.434, 6.965, 6.745, 6.808, 7.091, 6.835, 7.071, 6.888, 7.017, 7.019, 7.294, 6.916, 6.921, 6.911, 7.047, 7.246],
                           "Benzene concentration [mol/L]": [1.701, 2.735, 2.474, 2.618, 2.347, 2.676, 2.926, 3.034, 2.934, 2.582, 2.959, 2.869, 2.85, 2.893, 3.134, 2.992, 2.752, 2.852, 2.632, 3.132, 3.242, 2.913, 2.777, 2.776, 2.933, 2.922, 3.233, 2.799, 3.199, 3.241],
                           "Methane concentration [mol/L]": [3.12, 3.043, 3.036, 3.5, 3.39, 3.622, 4.023, 3.52, 3.873, 3.676, 3.484, 3.885, 3.616, 3.898, 3.847, 4.071, 4.017, 3.611, 3.747, 3.943, 3.908, 3.991, 4.052, 3.835, 3.83, 4.182, 4.114, 3.861, 3.77, 3.891]},
        "best_candidates": [['-0.07106305*H*T', "AIC: -65.23", "Loss: 0.036861278"], ['T*(0.0187647558216013*B - 0.07587517*H)', "AIC: -63.39", "Loss: 0.035013568"]],
        "additional_info": "Remember that the kinetic law of each species is related by this equation: r = -dT/dt = -dH/dt = dB/dt = dM/dt. Data is noisy and the reaction is reversible." 
 }

# Test kinetic law generation
answer = generate_kinetic_model(info, generation_config)
print(answer)
print('\n')

import os

# Safe filename
safe_model_name = model_name.replace("/", "_")

# Build your output file path
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"{safe_model_name}_kinetic_law_results.txt")


with open(output_file, "w") as f:
    f.write("=== Kinetic Equations ===\n")
    f.write(answer + "\n")