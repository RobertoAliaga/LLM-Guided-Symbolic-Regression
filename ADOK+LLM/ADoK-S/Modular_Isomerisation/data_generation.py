"""
Data generation module.
Handles synthetic data generation and initial condition setup.
"""

import os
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


def load_synthetic_data(data_file):
    """Load synthetic data from npz file if present."""
    if not os.path.exists(data_file):
        return {}, {}

    data = np.load(data_file, allow_pickle=True)
    in_silico_data = {}
    no_noise_data = {}

    for key in data.files:
        if key.startswith("no_noise_"):
            name = key.replace("no_noise_", "")
            no_noise_data[name] = data[key]
        else:
            in_silico_data[key] = data[key]

    return in_silico_data, no_noise_data


def save_synthetic_data(data_file, in_silico_data, no_noise_data):
    """Save synthetic in-silico data and no-noise data to an npz file."""
    os.makedirs(os.path.dirname(data_file), exist_ok=True)
    np.savez(
        data_file,
        **{k: np.array(v) for k, v in in_silico_data.items()},
        **{f"no_noise_{k}": np.array(v) for k, v in no_noise_data.items()},
    )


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
        Dictionary of initial conditions. Can be:
        - {ic_key: ic_values} where ic_key matches experiments (e.g., "ic_1", "ic_2")
        - {exp_key: ic_values} where exp_key is "exp_{num}" (e.g., "exp_1", "exp_2")
        - Any mapping where keys correspond to experiment identifiers
    
    Returns:
    --------
    tuple
        (in_silico_data_with_noise, in_silico_data_no_noise)
        Each is a dictionary with experiment data
    """
    num_species = 2  # A, B
    noise = [
        np.random.normal(0, NOISE_STD, size=(num_species, TIMESTEPS)) 
        for _ in experiments
    ]
    in_silico_data = {}
    no_noise_data = {}

    for i, exp_num in enumerate(experiments):
        # Try different key formats to find the initial condition
        possible_keys = [
            f"ic_{exp_num}",      # Standard format: ic_1, ic_2, etc.
            f"exp_{exp_num}",     # Alternative: exp_1, exp_2, etc.
            f"val_ic_{i+1}",      # Validation format: val_ic_1, val_ic_2, etc.
        ]
        
        ic = None
        for key in possible_keys:
            if key in initial_conditions:
                ic = initial_conditions[key]
                break
        
        if ic is None:
            raise KeyError(f"No initial condition found for experiment {exp_num}. "
                          f"Tried keys: {possible_keys}. "
                          f"Available keys: {list(initial_conditions.keys())}")
        
        solution = solve_ivp(kinetic_model, T_SPAN, ic, t_eval=T_EVAL, method="RK45")
        in_silico_data[f"exp_{exp_num}"] = np.clip(solution.y + noise[i], 0, 1e99)
        no_noise_data[f"exp_{exp_num}"] = solution.y

    return in_silico_data, no_noise_data
