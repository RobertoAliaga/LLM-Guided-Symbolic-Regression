"""
Plotting module.
Handles visualization of results and model predictions.
"""

import matplotlib.pyplot as plt
import numpy as np

from config import BASE_DIR, SPECIES, STOICH_COEFFS, TIME
from rate_models import simulate_concentrations_from_rate


def plot_final_best_rate_model(experiments, in_silico_data, no_noise_data, best_rate_model, file_suffix=""):
    """
    Plot the best rate model predictions against observed data for all experiments.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    in_silico_data : dict
        Dictionary of concentration data (with noise)
    no_noise_data : dict
        Dictionary of concentration data (without noise)
    best_rate_model : dict
        Best rate model with optimized equation
    file_suffix : str
        Optional suffix to append to output file names
    """
    equation = str(best_rate_model["equation_optimized"])
    colors = ["salmon", "royalblue", "darkviolet", "limegreen"]

    for exp_num in experiments:
        exp_key = f"exp_{exp_num}"
        if exp_key not in in_silico_data:
            continue

        observed = in_silico_data[exp_key]
        noiseless_conc = no_noise_data.get(exp_key)
        if noiseless_conc is not None:
            z0 = noiseless_conc[:, 0]
        else:
            z0 = observed[:, 0]
        predicted = simulate_concentrations_from_rate(equation, observed, STOICH_COEFFS, initial_condition=z0)

        fig, ax = plt.subplots()
        ax.set_ylabel("Concentrations $(M)$", fontsize=18)
        ax.set_xlabel("Time $(h)$", fontsize=18)
        ax.tick_params(axis="both", which="major", labelsize=18)

        for j, spec in enumerate(SPECIES):
            ax.plot(TIME, observed[j], "o", markersize=4, label=spec, color=colors[j])
            ax.plot(TIME, predicted[j], color=colors[j])

        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.grid(alpha=0.5)
        ax.legend(loc="upper right", fontsize=15)

        file_path = f"{BASE_DIR}/Experiment_{exp_num}_Final_Model_Isomerisation{file_suffix}.png"
        plt.savefig(file_path, dpi=600, bbox_inches="tight")
        plt.close(fig)
