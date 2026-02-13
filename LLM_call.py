# Necessary for gpt-oss-20b
#import os
#os.environ["TRITON_JIT"] = "1"         #GPU kernel compiler: speeds up response generation
#os.environ["TRITON_VERBOSE"] = "1"

# Import required packages
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

# Model selection and trust_remote_code 
model_name = "Qwen/Qwen3-14B"
T_RC = True

# Model options
model = AutoModelForCausalLM.from_pretrained(model_name, 
                                             torch_dtype = "auto", # torch.float16
                                             #attn_implementation="eager",
                                             device_map = "auto", # None, cuda
                                             #offload_folder="~/offload",
                                             #trust_remote_code = T_RC
                                            )

# Tokenizer selection for the model
tokenizer = AutoTokenizer.from_pretrained(model_name, 
                                          #trust_remote_code = T_RC
                                          )

# Configuration of the response
generation_config = GenerationConfig.from_pretrained(model_name, do_sample=True,
                                     temperature=0.6,
                                     top_k=20,
                                     top_p=0.95,
                                     min_p=0,
                                     max_new_tokens=2000,
                                     repetition_penalty=1.2,
                                     pad_token_id=tokenizer.eos_token_id
)

# Function GENERATE_MATRIX
# Goal: to propose a reaction mechanism (in a matrix representation) given a global reaction.
def generate_matrix(info, generation_config):
    prompt = f""" You are an expert in chemical reaction mechanisms and stoichiometry. Your job is to propose a new mechanism for a given set of reactants and products using a matrix representation.

    * INSTRUCTIONS:
    - Each step must be stoichiometrically balanced.
    - The mechanism must start ONLY with the global reactants and end ONLY with the global products. 
    - You can create and include intermediate species, as long as they are chemically and physically plausible.
    - Respect the max number of intermediate steps.
    - You can use fractional coefficients to balance intermediate steps if needed.
    - The stoichiometric matrix MUST be returned as a pure Python-style 2D list of numbers.
    - The matrix shape MUST be (number of elementary steps x number of species).
    - Species order MUST be explicitly listed once and must match all rows.
    - Output order: 1) Balanced global reaction. 2) Elementary steps (reactions only). 3) Stoichiometric matrix. 4) Brief general explanation in ENGLISH.

    * EXAMPLE:
    BEGIN OF EXAMPLE
    - Global reaction: CH3CH2OH + O2 → CH3COOH + H2O
    - Known intermediate species: CH3CHO
    - Answer: Balanced global reaction:
              CH3CH2OH + O2 → CH3COOH + H2O

              Elementary steps:
              CH3CH2OH + 1/2 O2 → CH3CHO + H2O
              CH3CHO + 1/2 O2 → CH3COOH

              Stoichiometric matrix:
              [[-1, -1/2,  1,  0,  1],
              [ 0, -1/2, -1,  1,  0]] 

              Explanation: The species order in the matrix is [CH3CH2OH, O2, CH3CHO, CH3COOH, H2O].
    END OF EXAMPLE

    * TASK:
    - Propose a reaction mechanism for the following GLOBAL reaction: {info["balanced_reaction"]}
    - In the matrix representation, each row corresponds to an elementary step, while each column represents a chemical species. 
    - Each element of the matrix represents the number of moles of a species that are consumed (negative) or generated (positive).

    * INFORMATION:
    - Global reactants: {info["reactants"]}
    - Global products: {info["products"]}
    - Known intermediate species: {info["known_intermediates"]}
    - The mechanism has at most {info["complexity"]} elementary steps.
    - Additional information: {info["additional_info"]}

    * NOW, GENERATE THE MATRIX:
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Ensure inputs are on the same device as the model (GPU/CPU/offload)
    #device = next(model.parameters()).device
    #inputs = {k: v.to(device) for k, v in inputs.items()}

    model.generation_config = generation_config
    outputs = model.generate(**inputs, generation_config=generation_config)
    matrix = tokenizer.decode(outputs[0].cpu(), skip_special_tokens=True)

    return matrix


# Function GENERATE_MECHANISM
# Goal: to propose a reaction mechanism given a global reaction.
def generate_mechanism(info, generation_config):
    prompt = f""" You are an expert in chemical reaction mechanisms and stoichiometry. Your job is to propose a new mechanism for a given set of reactants and products.

    * INSTRUCTIONS:
    - Each step must be stoichiometrically balanced.
    - The mechanism must start ONLY with the global reactants and end ONLY with the global products. 
    - You can create and include intermediate species, as long as they are chemically and physically plausible.
    - You MUST compute and write the correctly balanced global reaction.
    - Output order: 1. Balanced global reaction 2. Elementary steps (reactions only) 3. Brief general explanation (1-2 sentences) in ENGLISH.

    * EXAMPLE:
    BEGINNING OF EXAMPLE
    - Global reaction: CH3CH2OH + O2 → CH3COOH + H2O
    - Known intermediate species: CH3CHO
    - Answer: Balanced global reaction:
              CH3CH2OH + O2 → CH3COOH + H2O

              Elementary steps:
              CH3CH2OH + 1/2 O2 → CH3CHO + H2O
              CH3CHO + 1/2 O2 → CH3COOH

              Explanation: Ethanol (CH3CH2OH) is first oxidized to acetaldehyde (CH3CHO), producing water, and then acetaldehyde is further oxidized to acetic acid (CH3COOH) by oxygen. The reaction proceeds stepwise through this intermediate.  
    END OF EXAMPLE

    * TASK:
    - Propose a reaction mechanism for the following GLOBAL reaction: {info["balanced_reaction"]}

    * INFORMATION:
    - Global reactants: {info["reactants"]}
    - Global products: {info["products"]}
    - Known intermediate species: {info["known_intermediates"]}
    - The mechanism has at most {info["complexity"]} elementary steps.
    - Additional information: {info["additional_info"]}

    * NOW, PROPOSE A MECHANISM:
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Ensure inputs are on the same device as the model (GPU/CPU/offload)
    #device = next(model.parameters()).device
    #inputs = {k: v.to(device) for k, v in inputs.items()}

    model.generation_config = generation_config
    outputs = model.generate(**inputs, generation_config=generation_config)
    proposed_mechanism = tokenizer.decode(outputs[0].cpu(), skip_special_tokens=True)

    return proposed_mechanism

# Function GENERATE_KINETIC_MODEL
# Goal: to propose a global kinetic equation given a global reaction.
def generate_kinetic_model(info, generation_config):
    prompt = f""" You are an expert in chemical reaction kinetics. Your job is to propose plausible kinetic equations for a given global reaction.

    * INSTRUCTIONS:
    - You can propose at most three candidates.
    - Give a short explanation for each proposal, in ENGLISH.

    * EXAMPLE:
    BEGINNING OF EXAMPLE
    - Global reaction: CH3CH2OH + O2 → CH3COOH + H2O
    - Known intermediate species: CH3CHO
    - Answer: r = k1 * [CH3CH2OH] * [O2]^(1/2) if the first step of the mechanism is the determinant step.
    END OF EXAMPLE

    * TASK:
    - Propose a kinetic equation for the following GLOBAL reaction: {info["balanced_reaction"]}

    * ADDITIONAL INFORMATION:
    - Known intermediate species: {info["known_intermediates"]}
    - The mechanism has at most {info["complexity"]} elementary steps.
    - Additional information: {info["additional_info"]}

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
info = {"reaction": "C2H6 + O2 → CO2 + H2O",
        "balanced_reaction": "C2H6 + 7/2 O2 → 2 CO2 + 3 H2O", 
        "known_intermediates": ["C2H5OH"],
        "products": ["CO2", "H2O"],
        "reactants": ["C2H6", "O2"],
        "complexity": 2,
        "additional_info": "gas phase, elevated temperature (~400°C), 1 atm" 
 }

# First Test: matrix
matrix = generate_matrix(info, generation_config)
print(matrix)
print('\n')

# Second Test: mechanism
mechanism = generate_mechanism(info, generation_config)
print(mechanism)
print('\n')

# Third Test: equation
equation = generate_kinetic_model(info, generation_config)
print(equation)

import os

# Safe filename
safe_model_name = model_name.replace("/", "_")

# Build your output file path
output_file = os.path.join(os.environ.get("TMPDIR", "."), f"{safe_model_name}_reaction_results.txt")


with open(output_file, "w") as f:
    f.write("=== Stoichiometric Matrix ===\n")
    f.write(matrix + "\n\n")
    f.write("=== Proposed Mechanism ===\n")
    f.write(mechanism + "\n\n")
    f.write("=== Kinetic Equations ===\n")
    f.write(equation + "\n")