"""
Confidence Interval Calculation Module

This module provides utilities for calculating parameter confidence intervals
based on the Jacobian matrix and Fisher Information Matrix approach.

The module supports models defined in JSON format and calculates:
- Jacobian matrix via finite differences
- Confidence intervals (CI) using t-student distribution
- Parameter uncertainty percentages
"""

import numpy as np
import json
import pandas as pd
import os
import warnings
from scipy.stats import t
from typing import Dict, List, Tuple, Callable, Optional, Any
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ConfidenceIntervalResults:
    """Data class for confidence interval results."""
    parameters: List[str]
    values: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    uncertainty_percent: np.ndarray
    jacobian_matrix: np.ndarray
    fisher_matrix: np.ndarray
    covariance_matrix: np.ndarray
    residual_std: float
    confidence_level: float
    p_values: Optional[np.ndarray] = None
    n_obs: Optional[int] = None
    n_params: Optional[int] = None
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to pandas DataFrame."""
        df = pd.DataFrame({
            "Parameter": self.parameters,
            "Value": self.values,
            "Lower CI": self.lower_bounds,
            "Upper CI": self.upper_bounds,
            "Uncertainty (%)": self.uncertainty_percent
        })
        if self.p_values is not None:
            df["p-value"] = self.p_values
        return df
    
    def print_summary(self) -> None:
        """Print formatted summary with confidence intervals and significance tests."""
        alpha = 1 - self.confidence_level
        
        print("\nConfidence Interval & Statistical Significance Summary")
        print("=" * 110)
        
        if self.p_values is not None:
            print(f"{'Parameter':<12} {'Value':>12} {'IC (%)':>10} {'p-value':>12} {'Significance':>60}")
            print("-" * 110)
            
            for param, val, icp, pval in zip(
                self.parameters, self.values, self.uncertainty_percent, self.p_values
            ):
                significance = (
                    "Statistically significant at 95% confidence"
                    if pval <= alpha else "NOT statistically significant at 95% confidence"
                )
                print(
                    f"{param:<12}"
                    f"{val:12.6e} "
                    f"{icp:10.2f} "
                    f"{pval:12.4e}   "
                    f"{significance}"
                )
        else:
            print(f"{'Parameter':<15} {'Value':>20} {'CI [Lower, Upper]':>35} {'±CI (%)':>15}")
            print("-" * 95)
            
            for param, val, ll, ul, icp in zip(
                self.parameters, self.values, self.lower_bounds, 
                self.upper_bounds, self.uncertainty_percent
            ):
                print(
                    f"{param:<15}"
                    f"{val:20.6e} "
                    f"[{ll:12.6e}, {ul:12.6e}] "
                    f"{icp:12.2f}%"
                )
        
        print("=" * 110)


@dataclass
class PredictionIntervalResults:
    """Prediction intervals and confidence bands for model outputs."""
    mean_predictions: np.ndarray
    lower_confidence_band: np.ndarray
    upper_confidence_band: np.ndarray
    lower_prediction_interval: np.ndarray
    upper_prediction_interval: np.ndarray
    confidence_level: float
    residual_std: float


class ConfidenceIntervalCalculator:
    """
    Calculator for parameter confidence intervals using Jacobian-based approach.
    
    This class implements the methodology for computing confidence intervals
    based on the Fisher Information Matrix and t-student distribution.
    """
    
    def __init__(self, confidence_level: float = 0.95):
        """
        Initialize the calculator.
        
        Parameters
        ----------
        confidence_level : float, default=0.95
            Confidence level (0.95 = 95% CI)
        """
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
    
    @staticmethod
    def load_models_from_json(json_path: str) -> Dict[str, Dict[str, Any]]:
        """
        Load model definitions from JSON file.
        
        Parameters
        ----------
        json_path : str
            Path to JSON file containing model definitions
            
        Returns
        -------
        dict
            Dictionary with model names as keys and model info as values.
            Expected structure:
            {
                "model_name": {
                    "equation": "expression",
                    "initial_params": [p1, p2, ...],
                    "param_names": ["param1", "param2", ...]  # optional
                }
            }
        """
        with open(json_path, 'r') as f:
            models = json.load(f)
        return models
    
    @staticmethod
    def extract_model_parameters(
        model_dict: Dict[str, Any],
        model_name: str
    ) -> Tuple[List[str], np.ndarray]:
        """
        Extract parameter names and values from a model dictionary.
        
        Handles variable numbers of parameters across different models.
        
        Parameters
        ----------
        model_dict : Dict[str, Any]
            Dictionary containing all model definitions
        model_name : str
            Name of the specific model to extract parameters from
            
        Returns
        -------
        tuple
            (param_names, param_values) where:
            - param_names: List of parameter names
            - param_values: np.ndarray of parameter values
            
        Raises
        ------
        KeyError
            If model not found in dictionary
        ValueError
            If required fields missing from model definition
        """
        if model_name not in model_dict:
            raise KeyError(
                f"Model '{model_name}' not found. Available models: "
                f"{list(model_dict.keys())}"
            )
        
        model = model_dict[model_name]
        
        # Get value of each parameter
        if 'param_values' not in model:
            raise ValueError(
                f"Model '{model_name}' missing 'param_values' field"
            )
        
        param_values = np.array(model['param_values'])
        n_params = len(param_values)
        
        # Get parameter names (auto-generate if not provided)
        if 'param_names' in model:
            param_names = model['param_names']
            if len(param_names) != n_params:
                raise ValueError(
                    f"param_names length ({len(param_names)}) does not match "
                    f"initial_params length ({n_params})"
                )
        else:
            # Auto-generate parameter names as param_0, param_1, etc.
            param_names = [f"param_{i}" for i in range(n_params)]
        
        return param_names, param_values
    
    def calculate_jacobian(
        self,
        theta_opt: np.ndarray,
        param_names: List[str],
        objective_function: Callable,
        epsilon_fraction: float = 1e-6,
        **obj_func_kwargs
    ) -> np.ndarray:
        """
        Calculate Jacobian matrix using finite differences (central difference).
        
        This method automatically handles models with different numbers of parameters.
        
        Parameters
        ----------
        theta_opt : np.ndarray
            Optimal parameter values (can be any length)
        param_names : List[str]
            Names of parameters (length must match theta_opt)
        objective_function : Callable
            Function that returns observations vector for given parameters.
            Signature: objective_function(param_dict, **kwargs) -> np.ndarray
        epsilon_fraction : float, default=1e-4
            Fraction of parameter value for finite difference step
        **obj_func_kwargs
            Additional keyword arguments passed to objective_function
            
        Returns
        -------
        np.ndarray
            Jacobian matrix of shape (n_observations, n_parameters)
            
        Raises
        ------
        ValueError
            If theta_opt and param_names have different lengths
        """
        # Validate inputs
        if len(theta_opt) != len(param_names):
            raise ValueError(
                f"theta_opt length ({len(theta_opt)}) must match "
                f"param_names length ({len(param_names)})"
            )
        
        # Calculate epsilon for each parameter (avoid division by zero)
        epsilon = np.abs(theta_opt) * epsilon_fraction
        epsilon[epsilon == 0] = epsilon_fraction  # For zero-valued parameters
        
        # Get baseline observation
        params_dict = {name: val for name, val in zip(param_names, theta_opt)}
        obs_baseline = objective_function(params_dict, **obj_func_kwargs)
        n_obs = len(obs_baseline)
        n_params = len(theta_opt)
        
        # Initialize Jacobian matrix
        J = np.zeros((n_obs, n_params))
        
        # Calculate derivative for each parameter
        for i in range(n_params):
            # Positive perturbation
            params_dict_plus = params_dict.copy()
            params_dict_plus[param_names[i]] = theta_opt[i] + epsilon[i]
            obs_plus = objective_function(params_dict_plus, **obj_func_kwargs)
            
            # Negative perturbation
            params_dict_minus = params_dict.copy()
            params_dict_minus[param_names[i]] = theta_opt[i] - epsilon[i]
            obs_minus = objective_function(params_dict_minus, **obj_func_kwargs)
            
            # Central difference formula
            J[:, i] = (obs_plus - obs_minus) / (2 * epsilon[i])
        
        return J
    
    def compute_prediction_intervals_from_sensitivity(
        self,
        mean_predictions: np.ndarray,
        sensitivity_matrix: np.ndarray,
        covariance_matrix: np.ndarray,
        residual_std: float,
        confidence_level: Optional[float] = None,
    ) -> PredictionIntervalResults:
        """
        Compute confidence bands and prediction intervals from parameter covariance.

        The confidence band reflects uncertainty in the mean prediction, while the
        prediction interval additionally accounts for residual variance.
        """
        mean_predictions = np.asarray(mean_predictions, dtype=float).reshape(-1)
        sensitivity_matrix = np.asarray(sensitivity_matrix, dtype=float)
        covariance_matrix = np.asarray(covariance_matrix, dtype=float)

        if sensitivity_matrix.ndim != 2:
            raise ValueError("sensitivity_matrix must be a 2D array")
        if covariance_matrix.ndim != 2:
            raise ValueError("covariance_matrix must be a 2D array")
        if sensitivity_matrix.shape[0] != mean_predictions.shape[0]:
            raise ValueError(
                "sensitivity_matrix rows must match the number of predictions"
            )
        if covariance_matrix.shape[0] != covariance_matrix.shape[1]:
            raise ValueError("covariance_matrix must be square")
        if sensitivity_matrix.shape[1] != covariance_matrix.shape[0]:
            raise ValueError(
                "sensitivity_matrix columns must match covariance_matrix dimensions"
            )

        confidence_level = self.confidence_level if confidence_level is None else confidence_level
        alpha = 1 - confidence_level
        n_obs = mean_predictions.size
        n_params = covariance_matrix.shape[0]
        df = max(1, n_obs - n_params)
        t_student = t.ppf(1 - alpha / 2, df)

        parameter_variance = np.einsum(
            "ij,jk,ik->i",
            sensitivity_matrix,
            covariance_matrix,
            sensitivity_matrix,
        )
        parameter_variance = np.maximum(parameter_variance, 0.0)

        std_mean_prediction = np.sqrt(parameter_variance)
        margin_confidence = t_student * std_mean_prediction
        lower_confidence_band = mean_predictions - margin_confidence
        upper_confidence_band = mean_predictions + margin_confidence

        total_variance = parameter_variance + max(float(residual_std), 0.0) ** 2
        std_prediction = np.sqrt(np.maximum(total_variance, 0.0))
        margin_prediction = t_student * std_prediction
        lower_prediction_interval = mean_predictions - margin_prediction
        upper_prediction_interval = mean_predictions + margin_prediction

        return PredictionIntervalResults(
            mean_predictions=mean_predictions,
            lower_confidence_band=lower_confidence_band,
            upper_confidence_band=upper_confidence_band,
            lower_prediction_interval=lower_prediction_interval,
            upper_prediction_interval=upper_prediction_interval,
            confidence_level=confidence_level,
            residual_std=float(residual_std),
        )

    def _compute_covariance_matrix(self, fisher_matrix: np.ndarray) -> np.ndarray:
        """Compute the covariance matrix from the Fisher information matrix.

        When the Fisher matrix is rank-deficient, the covariance of the parameter
        estimates is not obtained by a plain inverse. The correct generalized
        inverse is the Moore-Penrose pseudoinverse, which gives the minimum-norm
        covariance on the estimable subspace.
        """
        fisher_matrix = np.asarray(fisher_matrix, dtype=float)
        if fisher_matrix.shape[0] != fisher_matrix.shape[1]:
            raise ValueError("Fisher matrix must be square")

        if np.linalg.matrix_rank(fisher_matrix) < fisher_matrix.shape[0]:
            return np.linalg.pinv(fisher_matrix, rcond=1e-8)

        return np.linalg.inv(fisher_matrix)

    def calculate_confidence_intervals(
        self,
        theta_opt: np.ndarray,
        param_names: List[str],
        observations_measured: np.ndarray,
        observations_predicted: np.ndarray,
        jacobian_matrix: np.ndarray,
        weights: Optional[np.ndarray] = None
    ) -> ConfidenceIntervalResults:
        """
        Calculate confidence intervals for parameters.
        
        Includes statistical significance testing via t-test.
        
        Parameters
        ----------
        theta_opt : np.ndarray
            Optimal parameter values
        param_names : List[str]
            Names of parameters
        observations_measured : np.ndarray
            Measured observations
        observations_predicted : np.ndarray
            Predicted observations from model
        jacobian_matrix : np.ndarray
            Jacobian matrix (n_obs x n_params)
        weights : np.ndarray, optional
            Weights for each observation. If None, uniform weights used.
            
        Returns
        -------
        ConfidenceIntervalResults
            Object containing confidence interval results with p-values
        """
        residuals = observations_predicted - observations_measured
        
        return self.calculate_from_jacobian_direct(
            theta_opt=theta_opt,
            param_names=param_names,
            jacobian_matrix=jacobian_matrix,
            residuals=residuals,
            weights=weights,
            observations_measured=observations_measured,
            observations_predicted=observations_predicted
        )
    
    def calculate_from_jacobian_direct(
        self,
        theta_opt: np.ndarray,
        param_names: List[str],
        jacobian_matrix: np.ndarray,
        residuals: np.ndarray,
        weights: Optional[np.ndarray] = None,
        observations_measured: Optional[np.ndarray] = None,
        observations_predicted: Optional[np.ndarray] = None
    ) -> ConfidenceIntervalResults:
        """
        Calculate confidence intervals from pre-calculated Jacobian matrix.
        
        Handles models with any number of parameters and includes statistical significance tests.
        
        Parameters
        ----------
        theta_opt : np.ndarray
            Optimal parameter values (any length)
        param_names : List[str]
            Names of parameters (length must match theta_opt)
        jacobian_matrix : np.ndarray
            Pre-calculated Jacobian matrix (n_obs x n_params)
        residuals : np.ndarray
            Model residuals (observed - predicted)
        weights : np.ndarray, optional
            Weights for observations. If None, uniform weights used.
        observations_measured : np.ndarray, optional
            Measured observations for correlation calculation
        observations_predicted : np.ndarray, optional
            Predicted observations for correlation calculation
            
        Returns
        -------
        ConfidenceIntervalResults
            Object containing confidence interval results with p-values
            
        Raises
        ------
        ValueError
            If dimensions don't match
        """
        # Validate dimensions
        if len(theta_opt) != len(param_names):
            raise ValueError(
                f"theta_opt length ({len(theta_opt)}) must match "
                f"param_names length ({len(param_names)})"
            )
        
        if jacobian_matrix.shape[1] != len(theta_opt):
            raise ValueError(
                f"Jacobian columns ({jacobian_matrix.shape[1]}) must match "
                f"parameter count ({len(theta_opt)})"
            )
        
        if jacobian_matrix.shape[0] != len(residuals):
            raise ValueError(
                f"Jacobian rows ({jacobian_matrix.shape[0]}) must match "
                f"residuals length ({len(residuals)})"
            )
        
        n_obs = len(residuals)
        n_params = len(theta_opt)
        
        # Create weight matrix
        if weights is None:
            weights = np.ones(n_obs)
        W = np.diag(weights)
        
        # Residual standard deviation
        weighted_sum_sq = residuals.T @ W @ residuals
        residual_std = np.sqrt(weighted_sum_sq / (n_obs - n_params))
        
        # Fisher Information Matrix
        J = jacobian_matrix
        fisher_matrix = J.T @ W @ J

        # Covariance matrix (stable even if Fisher is singular/nearly singular)
        covariance_matrix = self._compute_covariance_matrix(fisher_matrix)
        covariance_diag = np.diag(covariance_matrix)
        covariance_diag = np.maximum(covariance_diag, 0.0)

        # t-student value
        t_student = t.ppf(1 - self.alpha / 2, n_obs - n_params)

        # Standard errors
        std_errors = residual_std * np.sqrt(covariance_diag)

        # Confidence intervals
        margin = t_student * std_errors
        lower_bounds = theta_opt - margin
        upper_bounds = theta_opt + margin

        # Uncertainty percentage
        uncertainty_percent = np.full_like(theta_opt, np.nan, dtype=float)
        nonzero = np.abs(theta_opt) > 1e-12
        uncertainty_percent[nonzero] = (margin[nonzero] / np.abs(theta_opt[nonzero])) * 100

        # Statistical significance test (t-test)
        std_for_t = np.sqrt(np.maximum(covariance_diag, 1e-30))
        t_values = theta_opt / (residual_std * std_for_t)
        p_values = 2 * (1 - t.cdf(np.abs(t_values), n_obs - n_params))
        
        return ConfidenceIntervalResults(
            parameters=param_names,
            values=theta_opt,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            uncertainty_percent=uncertainty_percent,
            jacobian_matrix=J,
            fisher_matrix=fisher_matrix,
            covariance_matrix=covariance_matrix,
            residual_std=residual_std,
            confidence_level=self.confidence_level,
            p_values=p_values,
            n_obs=n_obs,
            n_params=n_params
        )
    
    def compute_ci_for_model(
        self,
        model_dict: Dict[str, Any],
        model_name: str,
        objective_function: Callable,
        observations_measured: np.ndarray,
        observations_predicted: np.ndarray,
        weights: Optional[np.ndarray] = None,
        epsilon_fraction: float = 1e-4,
        **obj_func_kwargs
    ) -> ConfidenceIntervalResults:
        """
        Complete workflow: Calculate CI for a model from JSON definition.
        
        This method automatically handles models with different parameter counts.
        
        Parameters
        ----------
        model_dict : Dict[str, Any]
            Dictionary of models (from JSON file)
        model_name : str
            Name of model to analyze
        objective_function : Callable
            Function computing observations: f(param_dict, **kwargs) -> np.ndarray
        observations_measured : np.ndarray
            Measured observations
        observations_predicted : np.ndarray
            Model predictions
        weights : np.ndarray, optional
            Observation weights
        epsilon_fraction : float, default=1e-4
            Finite difference step size fraction
        **obj_func_kwargs
            Additional arguments for objective_function
            
        Returns
        -------
        ConfidenceIntervalResults
            Complete confidence interval results for the model
        """
        # Extract parameters from model definition
        param_names, theta_opt = self.extract_model_parameters(
            model_dict, model_name
        )
        
        # Calculate Jacobian
        jacobian = self.calculate_jacobian(
            theta_opt=theta_opt,
            param_names=param_names,
            objective_function=objective_function,
            epsilon_fraction=epsilon_fraction,
            **obj_func_kwargs
        )
        
        # Calculate confidence intervals
        residuals = observations_predicted - observations_measured
        
        results = self.calculate_from_jacobian_direct(
            theta_opt=theta_opt,
            param_names=param_names,
            jacobian_matrix=jacobian,
            residuals=residuals,
            weights=weights
        )
        
        return results


def calculate_weighted_metrics(
    observations_measured: np.ndarray,
    observations_predicted: np.ndarray,
    weights: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculate weighted error metrics.
    
    Parameters
    ----------
    observations_measured : np.ndarray
        Measured observations
    observations_predicted : np.ndarray
        Predicted observations
    weights : np.ndarray, optional
        Observation weights
        
    Returns
    -------
    dict
        Dictionary with metric names and values
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    if weights is None:
        weights = np.ones_like(observations_measured)
    
    mae = mean_absolute_error(observations_measured, observations_predicted, sample_weight=weights)
    mse = mean_squared_error(observations_measured, observations_predicted, sample_weight=weights)
    rmse = np.sqrt(mse)
    r2 = r2_score(observations_measured, observations_predicted, sample_weight=weights)
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2
    }


def calculate_correlation_coefficient(
    observations_measured: np.ndarray,
    observations_predicted: np.ndarray
) -> float:
    """
    Calculate Pearson correlation coefficient between observed and predicted.
    
    Parameters
    ----------
    observations_measured : np.ndarray
        Measured observations
    observations_predicted : np.ndarray
        Predicted observations
        
    Returns
    -------
    float
        Pearson correlation coefficient (rho)
    """
    correlation_matrix = np.corrcoef(observations_measured, observations_predicted)
    rho = correlation_matrix[0, 1]
    return rho


def load_shared_data(shared_data_dir: str, experiments: List[int]) -> Tuple[Dict, Dict]:
    """
    Load synthetic data from shared directory.
    
    Parameters
    ----------
    shared_data_dir : str
        Path to shared data directory
    experiments : List[int]
        List of experiment numbers to load
        
    Returns
    -------
    tuple
        (in_silico_data, no_noise_data) dictionaries
    """
    data_file = os.path.join(shared_data_dir, "synthetic_data_step1.npz")
    
    if not os.path.exists(data_file):
        raise FileNotFoundError(
            f"Data file not found: {data_file}\n"
            f"Run create_shared_data.py first to generate shared synthetic data."
        )
    
    data = np.load(data_file, allow_pickle=True)
    
    in_silico_data = {}
    no_noise_data = {}
    
    for key in data.files:
        if key.startswith("no_noise_"):
            name = key.replace("no_noise_", "")
            no_noise_data[name] = data[key]
        else:
            in_silico_data[key] = data[key]
    
    # Filter to requested experiments
    filtered_in_silico = {k: v for k, v in in_silico_data.items() 
                          if any(f"exp_{e}" == k for e in experiments)}
    filtered_no_noise = {k: v for k, v in no_noise_data.items() 
                         if any(f"exp_{e}" == k for e in experiments)}
    
    if not filtered_in_silico:
        raise ValueError(
            f"No data found for experiments {experiments}. "
            f"Available: {[k.replace('exp_', '') for k in in_silico_data.keys()]}"
        )
    
    return filtered_in_silico, filtered_no_noise


def calculate_ci_for_all_models(
    models_json_path: str,
    shared_data_dir: str,
    experiments: List[int] = [1, 2],
    output_dir: Optional[str] = None,
    confidence_level: float = 0.95,
    epsilon_fraction: float = 1e-6,
) -> Dict[str, ConfidenceIntervalResults]:
    """
    Calculate confidence intervals for all models in JSON file.
    
    This is the main workflow for CI calculation using shared data.
    
    Parameters
    ----------
    models_json_path : str
        Path to JSON file with model definitions
    shared_data_dir : str
        Path to shared data directory
    experiments : List[int], default=[1, 2]
        List of experiment numbers to evaluate
    output_dir : str, optional
        Directory to save results. If None, uses current directory
    confidence_level : float, default=0.95
        Confidence level for CI
    epsilon_fraction : float, default=1e-4
        Finite difference step size
        
    Returns
    -------
    dict
        Dictionary mapping model names to ConfidenceIntervalResults
    """
    # Import here to avoid circular imports and maintain independence
    from config import SPECIES, STOICH_COEFFS
    from rate_models import simulate_concentrations_from_rate
    from evaluation import NLL_kinetics
    
    # Create output directory
    if output_dir is None:
        output_dir = "."
    os.makedirs(output_dir, exist_ok=True)
    
    # Load models
    if not os.path.exists(models_json_path):
        raise FileNotFoundError(f"Models file not found: {models_json_path}")
    
    print(f"\n{'='*80}")
    print(f"Confidence Interval Calculation for Parametric Models")
    print(f"{'='*80}")
    print(f"Models file: {models_json_path}")
    print(f"Data dir: {shared_data_dir}")
    print(f"Experiments: {experiments}")
    print(f"Confidence level: {confidence_level*100:.1f}%")
    
    with open(models_json_path, 'r') as f:
        models = json.load(f)
    
    print(f"Loaded {len(models)} models: {list(models.keys())}\n")
    
    # Load shared data
    in_silico_data, no_noise_data = load_shared_data(shared_data_dir, experiments)
    print(f"Loaded data for {len(in_silico_data)} experiments\n")
    
    # Initialize calculator
    calculator = ConfidenceIntervalCalculator(confidence_level=confidence_level)
    
    results_dict = {}
    
    # Process each model
    for model_name, model_info in models.items():
        print(f"Processing model: {model_name}")
        print(f"  Equation: {model_info.get('equation', 'N/A')}")
        
        try:
            # Extract parameters
            param_names, theta_opt = calculator.extract_model_parameters(models, model_name)
            print(f"  Parameters: {param_names} (count: {len(param_names)})")
            
            # Define objective function using rate model
            def objective_function(param_dict, **kwargs):
                """Simulate and return predictions for all experiments."""
                equation = model_info['equation']
                
                # Replace parameter names with values in equation
                opt_equation = equation
                for pname, pval in param_dict.items():
                    opt_equation = opt_equation.replace(pname, str(pval))
                
                # Concatenate predictions from all experiments
                all_predictions = []
                
                for exp_key in sorted(in_silico_data.keys()):
                    exp_num = int(exp_key.split('_')[1])
                    
                    observed_conc = in_silico_data[exp_key]
                    z0 = no_noise_data[exp_key][:, 0]
                    
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            pred_conc = simulate_concentrations_from_rate(
                                opt_equation, observed_conc, STOICH_COEFFS, 
                                initial_condition=z0
                            )
                        
                        if not np.all(np.isfinite(pred_conc)) or np.any(pred_conc < 0):
                            return np.full_like(observed_conc, np.nan)
                        
                        all_predictions.append(pred_conc)
                    
                    except Exception as e:
                        return np.full_like(observed_conc, np.nan)
                
                # Stack all predictions
                if all_predictions:
                    return np.concatenate([p.flatten() for p in all_predictions])
                else:
                    return np.array([])
            
            # Concatenate all observed data
            observed_all = np.concatenate(
                [in_silico_data[k].flatten() for k in sorted(in_silico_data.keys())]
            )
            
            # Get predictions with optimal parameters
            predicted_all = objective_function(
                {name: val for name, val in zip(param_names, theta_opt)}
            )
            
            if not np.all(np.isfinite(predicted_all)):
                print(f"  ⚠ Warning: Invalid predictions for {model_name}")
                print(f"  Skipping confidence interval calculation\n")
                continue
            
            # Calculate Jacobian
            print(f"  Calculating Jacobian matrix...")
            try:
                jacobian = calculator.calculate_jacobian(
                    theta_opt=theta_opt,
                    param_names=param_names,
                    objective_function=objective_function,
                    epsilon_fraction=epsilon_fraction
                )
                print(f"  Jacobian shape: {jacobian.shape}")
            except Exception as e:
                print(f"  ⚠ Error calculating Jacobian: {e}")
                continue
            
            # Calculate confidence intervals
            print(f"  Calculating confidence intervals...")
            residuals = predicted_all - observed_all
            
            try:
                results = calculator.calculate_from_jacobian_direct(
                    theta_opt=theta_opt,
                    param_names=param_names,
                    jacobian_matrix=jacobian,
                    residuals=residuals,
                    weights=None
                )
                
                results_dict[model_name] = results
                
                # Print summary
                results.print_summary()
                
                # Save to CSV
                csv_path = os.path.join(output_dir, f"CI_{model_name}.csv")
                df = results.to_dataframe()
                df.to_csv(csv_path, index=False)
                print(f"  ✓ Saved results to: {csv_path}\n")
            
            except Exception as e:
                print(f"  ⚠ Error calculating confidence intervals: {e}\n")
                continue
        
        except Exception as e:
            print(f"  ✗ Error processing model {model_name}: {e}\n")
            continue
    
    # Summary
    print(f"{'='*80}")
    print(f"Confidence Interval Calculation Complete")
    print(f"Processed {len(results_dict)} models successfully")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*80}\n")
    
    return results_dict


if __name__ == "__main__":
    import sys
    from pathlib import Path

    print("\n" + "="*80)
    print("CONFIDENCE INTERVAL CALCULATION - PARAMETRIC MODELS")
    print("="*80 + "\n")

    current_dir = Path(__file__).parent
    models_file = current_dir / "model_CI.json"
    shared_data_dir = current_dir / "../Results/Bio/NewRun4WithLLM/Shared"
    output_dir = current_dir / "CI_Results"
    experiments = [1,2,3]

    shared_data_dir = shared_data_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not shared_data_dir.exists():
        print(f"❌ Error: Could not find shared data directory: {shared_data_dir}")
        sys.exit(1)

    if not models_file.exists():
        print(f"❌ Error: Models file not found at {models_file}")
        sys.exit(1)

    print(f"📁 Models: {models_file}")
    print(f"📁 Data: {shared_data_dir}")
    print(f"📊 Experiments: {experiments}")
    print(f"💾 Output: {output_dir}\n")

    try:
        results = calculate_ci_for_all_models(
            models_json_path=str(models_file),
            shared_data_dir=str(shared_data_dir),
            experiments=experiments,
            output_dir=str(output_dir),
            confidence_level=0.95,
            epsilon_fraction=1e-4,
        )

        if results:
            print("\n📈 Generating plots for the best model...")
            from plotting import plot_final_best_rate_model
            import numpy as np

            best_model_name = next(iter(results.keys()))
            best_model = {
                "equation_optimized": str(
                    ConfidenceIntervalCalculator.load_models_from_json(str(models_file))[best_model_name].get("equation", "")
                ),
                "equation_param": str(
                    ConfidenceIntervalCalculator.load_models_from_json(str(models_file))[best_model_name].get("equation", "")
                ),
                "parameters": np.array(
                    ConfidenceIntervalCalculator.load_models_from_json(str(models_file))[best_model_name].get("param_values", [])
                ).tolist(),
            }

            from data_generation import load_synthetic_data
            in_silico_data, no_noise_data = load_synthetic_data(str(shared_data_dir / "synthetic_data_step1.npz"))
            plot_final_best_rate_model(experiments, in_silico_data, no_noise_data, best_model)

            print("\n✅ Analysis and plots completed successfully!")
            csv_files = list(output_dir.glob("CI_*.csv"))
            if csv_files:
                print("\n📄 Results saved:")
                for csv_file in sorted(csv_files):
                    print(f"   {csv_file.name}")
            sys.exit(0)
        else:
            print("\n⚠️  No results generated")
            sys.exit(1)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
