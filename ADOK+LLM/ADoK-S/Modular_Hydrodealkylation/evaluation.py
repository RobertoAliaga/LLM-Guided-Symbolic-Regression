"""
Evaluation module.
Handles model comparison, NLL/AIC calculations, and model selection.
"""

import json
import os

import numpy as np

from config import BASE_DIR, SPECIES, STOICH_COEFFS, TIME, TIMESTEPS
from rate_models import simulate_concentrations_from_rate


def NLL_kinetics(experiments, predictions, number_species, number_datapoints):
    """
    Calculate NLL with variance per species (more appropriate for chemical systems).
    Each species is normalized by its own variance, preventing high-concentration 
    species from dominating the fit.
    
    Parameters:
    -----------
    experiments : array-like
        Experimental data [number_species, number_datapoints]
    predictions : array-like
        Predicted data [number_species, number_datapoints]
    number_species : int
        Number of species
    number_datapoints : int
        Number of data points
    
    Returns:
    --------
    float
        Negative log-likelihood value
    """
    output = np.zeros(number_species)
    mse = np.zeros(number_species)
    variance = np.zeros(number_species)
    
    # Calculate variance per species
    for i in range(number_species):
        mse[i] = np.sum((experiments[i] - predictions[i]) ** 2)
        variance[i] = mse[i] / number_datapoints
    
    # Calculate NLL per species
    for i in range(number_species):
        if variance[i] > 0:
            likelihood = ((experiments[i] - predictions[i]) ** 2) / (2 * variance[i]) \
                - np.log(1 / np.sqrt(2 * np.pi * variance[i]))
            output[i] = np.sum(likelihood)
        else:
            # If variance is zero (perfect fit), assign small penalty
            output[i] = 0
    
    return np.sum(output)


def compare_rate_models_all_experiments(
    experiments,
    in_silico_data,
    no_noise_data,
    derivatives_dict,
    rate_models,
    include_ground_truth_model=False,
    ground_truth_rate_equation=None,
    ground_truth_num_params=3,
):
    """
    Compare rate models across all experiments using AIC with variance per species.
    
    Parameters:
    -----------
    experiments : list
        List of experiment numbers
    in_silico_data : dict
        Dictionary of concentration data (with noise)
    no_noise_data : dict
        Dictionary of concentration data (without noise)
    derivatives_dict : dict
        Dictionary of derivatives
    rate_models : dict
        Dictionary of rate models
    include_ground_truth_model : bool
        Whether to include ground truth model in comparison
    ground_truth_rate_equation : str
        Ground truth rate equation
    ground_truth_num_params : int
        Number of parameters in ground truth model
    
    Returns:
    --------
    list
        List of models sorted by AIC
    """
    exp_conc_data = {f"exp_{exp}": in_silico_data[f"exp_{exp}"] for exp in experiments}

    candidates = []
    seen_equations = set()
    for key, models in rate_models.items():
        for model in models:
            eq_key = model["equation_optimized"]
            if eq_key in seen_equations:
                continue
            seen_equations.add(eq_key)
            model["origin_species"] = key.split("_")[1]
            candidates.append(model)

    if include_ground_truth_model and ground_truth_rate_equation:
        candidates.append(
            {
                "origin_species": "ground_truth",
                "equation": "ground_truth",
                "equation_param": ground_truth_rate_equation,
                "equation_optimized": ground_truth_rate_equation,
                "initial_params": [],
                "parameters": [],
                "sse": np.nan,
                "num_params": int(ground_truth_num_params),
                "is_ground_truth": True,
            }
        )
        print("    Added ground-truth kinetic model to AIC comparison")
    
    print(f"    Total unique candidates: {len(candidates)}")

    def calculate_nll_for_equation(equation_str):
        """Calculate NLL with variance per species across all experiments."""
        total_nll = 0.0
        num_species = len(SPECIES)
        
        for exp_key, observed_conc in exp_conc_data.items():
            noiseless_conc = no_noise_data.get(exp_key)
            if noiseless_conc is not None:
                z0 = noiseless_conc[:, 0]
            else:
                z0 = observed_conc[:, 0]

            pred_conc = simulate_concentrations_from_rate(
                equation_str,
                observed_conc,
                STOICH_COEFFS,
                initial_condition=z0,
            )
            
            # Calculate NLL for this experiment (variance per species)
            number_datapoints = observed_conc.shape[1]  # timesteps
            nll_exp = NLL_kinetics(observed_conc, pred_conc, num_species, number_datapoints)
            total_nll += nll_exp
        
        return total_nll

    results = []

    for candidate in candidates:
        # Use pre-optimized parameters from step 7
        best_params = np.array(candidate.get("parameters", []))
        num_params = candidate.get("num_params", 0)
        param_equation = candidate.get("equation_param", candidate["equation_optimized"])
        optimized_equation = candidate["equation_optimized"]
        init_params = candidate.get("initial_params", [])

        # Calculate NLL with variance per species
        try:
            nll = calculate_nll_for_equation(optimized_equation)
        except Exception:
            nll = 1e99

        # AIC calculation: AIC = 2*NLL + 2*k (standard form)
        aic = 2 * nll + 2 * num_params

        results.append(
            {
                "origin_species": candidate.get("origin_species", "unknown"),
                "equation": candidate.get("equation", candidate["equation_optimized"]),
                "equation_param": param_equation,
                "equation_optimized": optimized_equation,
                "initial_params": init_params,
                "parameters": best_params.tolist() if isinstance(best_params, np.ndarray) else best_params,
                "nll": float(nll),
                "num_params": int(num_params),
                "aic": float(aic),
                "is_ground_truth": bool(candidate.get("is_ground_truth", False)),
            }
        )

    results.sort(key=lambda x: x["aic"])

    # Add delta_aic_vs_best for all models
    if results:
        best_aic = results[0]["aic"]
        for model in results:
            model["delta_aic_vs_best"] = float(model["aic"] - best_aic)

        # Add delta_aic_vs_ground_truth if ground truth model exists
        ground_truth_model = next(
            (m for m in results if m.get("is_ground_truth", False)),
            None,
        )
        if ground_truth_model is not None:
            ground_truth_aic = ground_truth_model["aic"]
            for model in results:
                model["delta_aic_vs_ground_truth"] = float(
                    model["aic"] - ground_truth_aic
                )

    return results


def save_best_rate_models(best_rate_models, experiments):
    """
    Save best rate models to JSON file.
    
    Parameters:
    -----------
    best_rate_models : list
        List of best rate models
    experiments : list
        List of experiment numbers
    """
    output_dir = f"{BASE_DIR}/Global"
    os.makedirs(output_dir, exist_ok=True)
    output_rate_file = f"{output_dir}/best_rate_models_all_experiments.json"
    with open(output_rate_file, "w") as f:
        json.dump(best_rate_models, f, indent=4)
