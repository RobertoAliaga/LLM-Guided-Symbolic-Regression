# Import required packages
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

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
        4) The current best candidate rate laws found by Symbolic Regression, with their complexity and parameters number.

    - Your task:    
    - You must propose at most three physically and chemically plausible candidates.
    - Give a short explanation for each proposal, in ENGLISH.

    * EXAMPLE:
    BEGINNING OF EXAMPLE
    - Global reaction: CH3CH2OH + O2 → CH3COOH + H2O
    - Answer: r = k1 * [CH3CH2OH] * [O2]^(1/2) if the first step of the mechanism is the determinant step.
    END OF EXAMPLE

    * TASK:
    - Propose a kinetic equation for the following GLOBAL reaction, considering the available experimental data and the current best candidates.

    * INPUTS:
    1) Global reaction: {info["balanced_reaction"]}
    2) Products names: {info["products"]}. Reactants names: {info["reactants"]}
    3) Available experimental data: {info["available data"]}
    4) Current best candidate rate laws: {info["best_candidates"]}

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

# Data for tests
info = {"balanced_reaction": "C6H5CH3 + H2 ↔ C6H6 + CH4", 
        "products": ["Benzene (B): C6H6", "Methane (M): CH4"],
        "reactants": ["Toluene (T): C6H5CH3", "Hydrogen (H): H2"],
        "available_data": [],
        "best_candidates": ["""Complexity,Loss,Equation
                            1,0.15388551,"-0.2056295"
                            3,0.095884696,"(-0.18332136 * T)"
                            5,0.016883017,"((-0.064595506 * H) * T)"
                            7,0.016544057,"((-0.066248365 * (T + -0.062446766)) * H)"
                            9,0.01563056,"(-0.068028964 * (T * (H + (-0.19443408 * B))))"
                            11,0.0129779475,"((-0.06685225 * H) * (T + (-0.068028964 / (B + -1.8936863))))"
                            13,0.0117370235,"(-0.06705347 * ((T - (0.055491243 / ((-1.3703171 + B) - T))) * H))"
                            15,0.011572072,"(-0.06705347 * ((T - (0.055491243 / ((-1.3703171 + B) - T))) * (H + -0.06705347)))"
                            17,0.010870828,"(-0.06705347 * ((T - (0.055491243 / ((-1.3703171 + B) - T))) * (H + (B * -0.19443408))))"
                            19,0.010429137,"(-0.06705347 * (((T - (0.055491243 / ((-1.3703171 + B) - T))) * (H + (B * -0.19443408))) + 0.2671275))"
                            21,0.010345725,"(-0.06705347 * (((T - (0.055491243 / (((-1.3126397 + B) + -0.06685225) - T))) * (H + (B * -0.19443408))) - -0.2721573))"
                            23,0.010091627,"(-0.06705347 * (((T - (0.055491243 / (((-1.3126397 + B) + -0.06705347) - T))) * (H + ((B * -0.06705347) * B))) + 0.35970107))"
                            25,0.009873001,"(-0.06705347 * (((T - (0.055491243 / (((-1.3126397 + B) + -0.06705347) - T))) * (H + ((B * (-0.06705347 * 1.4773937)) * B))) + 0.44794884))"
                            """],
        "additional_info": "" 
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