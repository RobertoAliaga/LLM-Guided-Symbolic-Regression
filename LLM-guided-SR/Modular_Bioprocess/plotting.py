"""
Plotting module.
Handles visualization of results and model predictions.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from confidence_intervals import ConfidenceIntervalCalculator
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
    calculator = ConfidenceIntervalCalculator(confidence_level=0.95)

    def _prepare_equation_for_simulation(equation_str, param_values=None):
        """Convert the stored model expression into a simulation-safe equation."""
        if param_values is None:
            param_values = []

        prepared = str(equation_str)
        prepared = prepared.replace("exp", "np.exp")

        for idx, value in enumerate(param_values):
            prepared = prepared.replace(f"p[{idx}]", str(value))
            prepared = prepared.replace(f"k{idx + 1}", str(value))

        return prepared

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
        prepared_equation = _prepare_equation_for_simulation(equation, param_values=best_rate_model.get("parameters", []))
        predicted = simulate_concentrations_from_rate(prepared_equation, observed, STOICH_COEFFS, initial_condition=z0)

        parameter_values = best_rate_model.get("parameters", best_rate_model.get("initial_params", []))
        parameterized_equation = best_rate_model.get("equation_param", equation)
        param_names = [f"p[{i}]" for i in range(len(parameter_values))]

        confidence_band = None
        prediction_interval = None
        if parameter_values and param_names and np.all(np.isfinite(predicted)):
            def objective_function(param_dict):
                opt_equation = _prepare_equation_for_simulation(parameterized_equation, param_values=[param_dict.get(f"p[{i}]", param_dict.get(f"k{i+1}", 0.0)) for i in range(len(param_dict))])
                simulated = simulate_concentrations_from_rate(
                    opt_equation,
                    observed,
                    STOICH_COEFFS,
                    initial_condition=z0,
                )
                if not np.all(np.isfinite(simulated)):
                    return np.full(observed.shape, np.nan, dtype=float).reshape(-1)
                return simulated.reshape(-1)

            theta_opt = np.asarray(parameter_values, dtype=float)
            jacobian = calculator.calculate_jacobian(
                theta_opt=theta_opt,
                param_names=param_names,
                objective_function=objective_function,
                epsilon_fraction=1e-4,
            )
            observations_measured = observed.reshape(-1)
            observations_predicted = predicted.reshape(-1)
            residuals = observations_predicted - observations_measured
            try:
                ci_results = calculator.calculate_from_jacobian_direct(
                    theta_opt=theta_opt,
                    param_names=param_names,
                    jacobian_matrix=jacobian,
                    residuals=residuals,
                )
                prediction_results = calculator.compute_prediction_intervals_from_sensitivity(
                    mean_predictions=observations_predicted,
                    sensitivity_matrix=jacobian,
                    covariance_matrix=ci_results.covariance_matrix,
                    residual_std=ci_results.residual_std,
                    confidence_level=ci_results.confidence_level,
                )
                confidence_band = (
                    prediction_results.lower_confidence_band.reshape(predicted.shape),
                    prediction_results.upper_confidence_band.reshape(predicted.shape),
                )
                prediction_interval = (
                    prediction_results.lower_prediction_interval.reshape(predicted.shape),
                    prediction_results.upper_prediction_interval.reshape(predicted.shape),
                )
            except Exception:
                confidence_band = None
                prediction_interval = None

        original_fig, original_ax = plt.subplots(figsize=(8, 5))
        original_ax.set_ylabel("Concentrations $(M)$", fontsize=16)
        original_ax.set_xlabel("Time $(h)$", fontsize=16)
        original_ax.tick_params(axis="both", which="major", labelsize=14)
        original_ax.spines["right"].set_visible(False)
        original_ax.spines["top"].set_visible(False)
        original_ax.grid(alpha=0.5)
        original_ax.set_title(f"Experiment {exp_num} - Original fit", fontsize=15)

        for j, spec in enumerate(SPECIES):
            original_ax.plot(TIME, observed[j], "o", markersize=4, label=spec, color=colors[j])
            original_ax.plot(TIME, predicted[j], color=colors[j], linewidth=2)

        original_ax.legend(loc="upper right", fontsize=13)
        original_path = f"{BASE_DIR}/Experiment_{exp_num}_Original_Fit{file_suffix}.png"
        os.makedirs(os.path.dirname(original_path), exist_ok=True)
        original_fig.savefig(original_path, dpi=600, bbox_inches="tight")
        plt.close(original_fig)

        if confidence_band is not None and prediction_interval is not None:
            uncertainty_fig, uncertainty_ax = plt.subplots(figsize=(8, 5))
            uncertainty_ax.set_ylabel("Concentrations $(M)$", fontsize=16)
            uncertainty_ax.set_xlabel("Time $(h)$", fontsize=16)
            uncertainty_ax.tick_params(axis="both", which="major", labelsize=14)
            uncertainty_ax.spines["right"].set_visible(False)
            uncertainty_ax.spines["top"].set_visible(False)
            uncertainty_ax.grid(alpha=0.5)
            uncertainty_ax.set_title(f"Experiment {exp_num} - With confidence bands", fontsize=15)

            for j, spec in enumerate(SPECIES):
                uncertainty_ax.plot(TIME, observed[j], "o", markersize=4, label=spec, color=colors[j])
                uncertainty_ax.plot(TIME, predicted[j], color=colors[j], linewidth=2)
                lower_ci, upper_ci = confidence_band
                lower_pi, upper_pi = prediction_interval
                uncertainty_ax.fill_between(
                    TIME,
                    np.clip(lower_pi[j], 0, None),
                    np.clip(upper_pi[j], 0, None),
                    color=colors[j],
                    alpha=0.08,
                    linewidth=0,
                )
                uncertainty_ax.fill_between(
                    TIME,
                    np.clip(lower_ci[j], 0, None),
                    np.clip(upper_ci[j], 0, None),
                    color=colors[j],
                    alpha=0.2,
                    linewidth=0,
                )

            uncertainty_ax.legend(loc="upper right", fontsize=13)
            uncertainty_path = f"{BASE_DIR}/Experiment_{exp_num}_With_Uncertainty{file_suffix}.png"
            os.makedirs(os.path.dirname(uncertainty_path), exist_ok=True)
            uncertainty_fig.savefig(uncertainty_path, dpi=600, bbox_inches="tight")
            plt.close(uncertainty_fig)
