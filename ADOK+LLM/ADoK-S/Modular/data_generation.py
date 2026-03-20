"""
Data generation module.
Handles synthetic data generation and initial condition setup.
"""

import numpy as np
from scipy.integrate import solve_ivp

from config import (
    ALL_INITIAL_CONDITIONS,
    NOISE_STD,
    T_SPAN,
    T_EVAL,
    TIME,
    TIMESTEPS,
)
from kinetic_model import kinetic_model


def build_initial_conditions(experiments):
    """
    Build a dictionary of initial conditions for specified experiments.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    
    Returns:
    --------
    dict
        Dictionary mapping ic keys to initial condition arrays
    """
    initial_conditions = {}
    for exp_num in experiments:
        ic_key = f"ic_{exp_num}"
        if ic_key in ALL_INITIAL_CONDITIONS:
            initial_conditions[ic_key] = ALL_INITIAL_CONDITIONS[ic_key]
        else:
            print(f"Warning: Experiment {exp_num} (ic_{exp_num}) not found")
    return initial_conditions


def generate_data(experiments, initial_conditions):
    """
    Generate synthetic in-silico data with and without noise.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    initial_conditions : dict
        Dictionary of initial conditions
    
    Returns:
    --------
    tuple
        (in_silico_data_with_noise, in_silico_data_no_noise)
        Each is a dictionary with experiment data
    """
    num_species = 4  # T, H, B, M
    noise = [
        np.random.normal(0, NOISE_STD, size=(num_species, TIMESTEPS)) 
        for _ in experiments
    ]
    in_silico_data = {}
    no_noise_data = {}

    for i, exp_num in enumerate(experiments):
        ic_key = f"ic_{exp_num}"
        ic = initial_conditions[ic_key]
        solution = solve_ivp(kinetic_model, T_SPAN, ic, t_eval=T_EVAL, method="RK45")
        in_silico_data[f"exp_{exp_num}"] = np.clip(solution.y + noise[i], 0, 1e99)
        no_noise_data[f"exp_{exp_num}"] = solution.y

    return in_silico_data, no_noise_data
