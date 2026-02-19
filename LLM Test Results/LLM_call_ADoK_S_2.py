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
        3) The current 5 best candidate rate laws found by Symbolic Regression, with their AIC value.
        4) An explanation of why they could be plausible for the global reaction.

    * TASK:
    - Propose a NEW kinetic equation for the following GLOBAL reaction, considering the available experimental data and the current best candidates.
    - The proposed equation CANNOT be the same as any of the current best candidates. Consider you can include new terms, remove existing terms, or change the exponent of the existing terms.
    - You can use all the products and reactants names in the proposed kinetic equation, but you are not obligated to use all of them. You can also include new terms that are not present in the current best candidates.
    - Give a brief explanation of the proposed kinetic equation.

    * INPUTS:
    1) Global reaction: {info["balanced_reaction"]}.
    2) Products names: ({info["products"]}). Reactants names: ({info["reactants"]}).
    3) Current best candidate rate laws: {info["best_candidates"]}.
    4) Explanation of candidates: {info["explanation"]}.

    * EXAMPLE:
    BEGINNING OF EXAMPLE
    1) Global reaction: CH3CH2OH + O2 → CH3COOH + H2O.
    2) Products names: ("Acetic Acid (A): CH3COOH", "Water (W): H2O"). Reactants names: ("Ethanol (E): CH3CH2OH", "Oxygen (O2): O2").
    3) Current best candidate rate law: -
    4) Explanation of candidates: -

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
        "best_candidates": [['-0.07106305*H*T', "AIC: -65.23", "Loss: 0.036861278"], ['T*(0.0187647558216013*B - 0.07587517*H)', "AIC: -63.39", "Loss: 0.035013568"]],
        "exaplanation": " " 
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