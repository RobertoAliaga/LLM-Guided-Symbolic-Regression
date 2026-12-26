"""
Model evaluation with parameter optimization.
Loads data from Step 1, optimizes parametric models, and compares with SR models via AIC.
"""

import json
import os
import sys
import warnings
import numpy as np
from scipy.optimize import minimize

from config import SPECIES, STOICH_COEFFS, BASE_DIR, SHARED_DATA_DIR
from evaluation import NLL_kinetics
from rate_models import simulate_concentrations_from_rate
from result_saver import save_model_evaluation_snapshot


def load_synthetic_data(data_file):
    """Load synthetic data from npz file."""
    data = np.load(data_file, allow_pickle=True)
    
    # Separate with-noise and no-noise data
    in_silico_data = {}
    no_noise_data = {}
    
    for key in data.files:
        if key.startswith("no_noise_"):
            name = key.replace("no_noise_", "")
            no_noise_data[name] = data[key]
        elif not key.startswith("no_noise_"):
            in_silico_data[key] = data[key]
    
    return in_silico_data, no_noise_data


def load_sr_models(sr_file):
    """Load best SR models from JSON."""
    try:
        with open(sr_file) as f:
            sr_models = json.load(f)
        return sr_models
    except FileNotFoundError:
        print(f"⚠ SR models file not found: {sr_file}")
        return []


def optimize_model_parameters(
    equation,
    initial_params,
    in_silico_data,
    no_noise_data,
    experiments,
    n_starts=3,
    init_range=(0.0, 10.0),
    random_seed=None,
):
    """Optimize model parameters using L-BFGS-B on all experiments with multistart.

    n_starts: number of random starts (first start will use provided initial_params).
    init_range: tuple (low, high) for sampling random initial parameter values.
    random_seed: optional int for reproducibility.
    """
    num_species = len(SPECIES)
    rng = np.random.default_rng(random_seed)

    def objective(params):
        """Objective: minimize NLL across all experiments."""
        # Replace ? with optimized parameters in equation
        opt_equation = equation
        for i, p in enumerate(params):
            opt_equation = opt_equation.replace(f"k{i+1}", str(p), 1)
        
        total_nll = 0.0
        for exp in experiments:
            exp_key = f"exp_{exp}"
            if exp_key not in in_silico_data:
                continue
            
            observed_conc = in_silico_data[exp_key]
            z0 = no_noise_data[exp_key][:, 0]
            
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    pred_conc = simulate_concentrations_from_rate(
                        opt_equation, observed_conc, STOICH_COEFFS, initial_condition=z0
                    )
                if np.iscomplexobj(pred_conc) or not np.all(np.isfinite(pred_conc)) or np.any(pred_conc < 0):
                    return 1e20  # Large penalty for invalid concentrations
                nll_exp = NLL_kinetics(observed_conc, pred_conc, num_species, observed_conc.shape[1])
                total_nll += nll_exp
            except Exception:
                return 1e20  # Large penalty if simulation fails or invalid arithmetic occurs
        
        return total_nll
    
    best_result = None
    best_fun = np.inf
    num_params = len(initial_params)
    bounds = [(-10, 10) for _ in range(num_params)]

    # Prepare starting points: use provided initial_params first, then random samples
    starts = []
    if num_params > 0:
        starts.append(np.array(initial_params, dtype=float))
        for _ in range(max(0, n_starts - 1)):
            starts.append(rng.uniform(init_range[0], init_range[1], size=num_params))
    else:
        starts = [np.array([])]

    for idx, x0 in enumerate(starts):
        try:
            res = minimize(
                objective,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxfun": 1000}
            )
        except Exception:
            # If optimizer crashes, skip this start
            continue

        fun = res.fun if (hasattr(res, "fun") and np.isfinite(res.fun)) else objective(x0)

        if res.success and fun < best_fun:
            best_fun = fun
            best_result = res
        elif not res.success and fun < best_fun:
            # keep non-successful result if it's the best so far
            best_fun = fun
            best_result = res

    if best_result is None:
        # fallback to evaluating provided initial params
        final_nll = objective(initial_params)
        return np.array(initial_params, dtype=float), final_nll

    optimized_params = best_result.x
    final_nll = best_result.fun
    return optimized_params, final_nll


def evaluate_models(
    models_dict,
    in_silico_data,
    no_noise_data,
    experiments,
    n_starts=3,
    init_range=(0.0, 10.0),
):
    """Evaluate parametric models with optimized parameters.

    n_starts and init_range are forwarded to the optimizer for multistart.
    """
    results = []
    num_species = len(SPECIES)
    
    for model_name, model_info in models_dict.items():
        equation = model_info["equation"]
        initial_params = np.array(model_info.get("initial_params", []))
        num_params = len(initial_params)
        
        if num_params == 0:
            print(f"  ✗ {model_name}: No parameters to optimize")
            continue
        
        try:
            print(f"  Optimizing: {model_name}...", end=" ")
            
            # Optimize parameters (multistart)
            opt_params, nll = optimize_model_parameters(
                equation,
                initial_params,
                in_silico_data,
                no_noise_data,
                experiments,
                n_starts=n_starts,
                init_range=init_range,
            )
            
            # Calculate AIC
            aic = 2 * nll + 2 * num_params
            
            # Build optimized equation
            opt_equation = equation
            for i, p in enumerate(opt_params):
                opt_equation = opt_equation.replace(f"k{i+1}", f"{p:.6f}", 1)
            
            results.append({
                "model_name": model_name,
                "equation": equation,
                "optimized_equation": opt_equation,
                "optimized_params": opt_params.tolist(),
                "num_params": int(num_params),
                "nll": float(nll),
                "aic": float(aic),
                "type": "parametric",
            })
            print(f"✓ AIC={aic:.2f}")
        
        except Exception as e:
            print(f"✗ Failed: {str(e)}")
    
    return results

import json
import sys
import numpy as np
from scipy.optimize import minimize

from config import SPECIES, STOICH_COEFFS, BASE_DIR, SHARED_DATA_DIR
from evaluation import NLL_kinetics
from rate_models import simulate_concentrations_from_rate


def load_synthetic_data(data_file):
    """Load synthetic data from npz file."""
    data = np.load(data_file, allow_pickle=True)
    
    # Separate with-noise and no-noise data
    in_silico_data = {}
    no_noise_data = {}
    
    for key in data.files:
        if key.startswith("no_noise_"):
            name = key.replace("no_noise_", "")
            no_noise_data[name] = data[key]
        elif not key.startswith("no_noise_"):
            in_silico_data[key] = data[key]
    
    return in_silico_data, no_noise_data


def load_sr_models(sr_file):
    """Load best SR models from JSON."""
    try:
        with open(sr_file) as f:
            sr_models = json.load(f)
        return sr_models
    except FileNotFoundError:
        print(f"⚠ SR models file not found: {sr_file}")
        return []


def optimize_model_parameters(
    equation,
    initial_params,
    in_silico_data,
    no_noise_data,
    experiments,
    n_starts=3,
    init_range=(0.0, 10.0),
    random_seed=None,
):
    """Optimize model parameters using L-BFGS-B on all experiments with multistart.

    n_starts: number of random starts (first start will use provided initial_params).
    init_range: tuple (low, high) for sampling random initial parameter values.
    random_seed: optional int for reproducibility.
    """
    num_species = len(SPECIES)
    rng = np.random.default_rng(random_seed)

    def objective(params):
        """Objective: minimize NLL across all experiments."""
        # Replace ? with optimized parameters in equation
        opt_equation = equation
        for i, p in enumerate(params):
            opt_equation = opt_equation.replace(f"k{i+1}", str(p), 1)
        
        total_nll = 0.0
        for exp in experiments:
            exp_key = f"exp_{exp}"
            if exp_key not in in_silico_data:
                continue
            
            observed_conc = in_silico_data[exp_key]
            z0 = no_noise_data[exp_key][:, 0]
            
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    pred_conc = simulate_concentrations_from_rate(
                        opt_equation, observed_conc, STOICH_COEFFS, initial_condition=z0
                    )
                if np.iscomplexobj(pred_conc) or not np.all(np.isfinite(pred_conc)) or np.any(pred_conc < 0):
                    return 1e20  # Large penalty for invalid concentrations
                nll_exp = NLL_kinetics(observed_conc, pred_conc, num_species, observed_conc.shape[1])
                total_nll += nll_exp
            except Exception:
                return 1e20  # Large penalty if simulation fails or invalid arithmetic occurs
        
        return total_nll
    
    best_result = None
    best_fun = np.inf
    num_params = len(initial_params)
    bounds = [(-10, 10) for _ in range(num_params)]

    # Prepare starting points: use provided initial_params first, then random samples
    starts = []
    if num_params > 0:
        starts.append(np.array(initial_params, dtype=float))
        for _ in range(max(0, n_starts - 1)):
            starts.append(rng.uniform(init_range[0], init_range[1], size=num_params))
    else:
        starts = [np.array([])]

    for idx, x0 in enumerate(starts):
        try:
            res = minimize(
                objective,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxfun": 1000}
            )
        except Exception:
            # If optimizer crashes, skip this start
            continue

        fun = res.fun if (hasattr(res, "fun") and np.isfinite(res.fun)) else objective(x0)

        if res.success and fun < best_fun:
            best_fun = fun
            best_result = res
        elif not res.success and fun < best_fun:
            # keep non-successful result if it's the best so far
            best_fun = fun
            best_result = res

    if best_result is None:
        # fallback to evaluating provided initial params
        final_nll = objective(initial_params)
        return np.array(initial_params, dtype=float), final_nll

    optimized_params = best_result.x
    final_nll = best_result.fun
    return optimized_params, final_nll


def evaluate_models(
    models_dict,
    in_silico_data,
    no_noise_data,
    experiments,
    n_starts=3,
    init_range=(0.0, 10.0),
):
    """Evaluate parametric models with optimized parameters.

    n_starts and init_range are forwarded to the optimizer for multistart.
    """
    results = []
    num_species = len(SPECIES)
    
    for model_name, model_info in models_dict.items():
        equation = model_info["equation"]
        initial_params = np.array(model_info.get("initial_params", []))
        num_params = len(initial_params)
        
        if num_params == 0:
            print(f"  ✗ {model_name}: No parameters to optimize")
            continue
        
        try:
            print(f"  Optimizing: {model_name}...", end=" ")
            
            # Optimize parameters (multistart)
            opt_params, nll = optimize_model_parameters(
                equation,
                initial_params,
                in_silico_data,
                no_noise_data,
                experiments,
                n_starts=n_starts,
                init_range=init_range,
            )
            
            # Calculate AIC
            aic = 2 * nll + 2 * num_params
            
            # Build optimized equation
            opt_equation = equation
            for i, p in enumerate(opt_params):
                opt_equation = opt_equation.replace(f"k{i+1}", f"{p:.6f}", 1)
            
            results.append({
                "model_name": model_name,
                "equation": equation,
                "optimized_equation": opt_equation,
                "optimized_params": opt_params.tolist(),
                "num_params": int(num_params),
                "nll": float(nll),
                "aic": float(aic),
                "type": "parametric",
            })
            print(f"✓ AIC={aic:.2f}")
        
        except Exception as e:
            print(f"✗ Failed: {str(e)}")
    
    return results


def evaluate_sr_models(sr_models, in_silico_data, no_noise_data, experiments):
    """
    Evaluate SR models by recalculating NLL and AIC on specified experiments.
    Instead of using pre-computed values from JSON, compute them dynamically.
    """
    results = []
    num_species = len(SPECIES)
    
    for sr_model in sr_models:
        equation = sr_model.get("equation_optimized", "")
        model_name = f"SR_{sr_model.get('origin_species', 'unknown')}"
        num_params = int(sr_model.get("num_params", 0))
        
        if not equation:
            print(f"  ✗ {model_name}: No equation found")
            continue
        
        try:
            # Recalculate NLL on specified experiments
            total_nll = 0.0
            for exp in experiments:
                exp_key = f"exp_{exp}"
                if exp_key not in in_silico_data:
                    continue
                
                observed_conc = in_silico_data[exp_key]
                z0 = no_noise_data[exp_key][:, 0]
                
                try:
                    pred_conc = simulate_concentrations_from_rate(
                        equation, observed_conc, STOICH_COEFFS, initial_condition=z0
                    )
                    nll_exp = NLL_kinetics(observed_conc, pred_conc, num_species, observed_conc.shape[1])
                    total_nll += nll_exp
                except:
                    total_nll = 1e20
                    break
            
            # Calculate AIC
            nll = total_nll
            aic = 2 * nll + 2 * num_params
            
            results.append({
                "model_name": model_name,
                "equation": equation,
                "optimized_equation": equation,
                "optimized_params": sr_model.get("parameters", []),
                "num_params": num_params,
                "nll": float(nll),
                "aic": float(aic),
                "type": "SR",
            })
        except Exception as e:
            print(f"  ✗ {model_name}: Error evaluating: {e}")
            continue
    
    return results


def add_sr_models(results, sr_models):
    """Add SR models to results for comparison (deprecated - use evaluate_sr_models instead)."""
    for sr_model in sr_models:
        # Extract info from SR model (already has AIC, NLL calculated)
        results.append({
            "model_name": f"SR_{sr_model.get('origin_species', 'unknown')}",
            "equation": sr_model.get("equation_optimized", ""),
            "optimized_equation": sr_model.get("equation_optimized", ""),
            "optimized_params": sr_model.get("parameters", []),
            "num_params": int(sr_model.get("num_params", 0)),
            "nll": float(sr_model.get("nll", 1e20)),
            "aic": float(sr_model.get("aic", 1e20)),
            "type": "SR",
        })


def run_model_evaluation(
    models_file=None,
    models_dict=None,
    experiments=None,
    data_file=None,
    sr_file=None,
    include_ground_truth=None,
    verbose=True,
    n_starts=3,
    init_range=(0.0, 10.0),
    output_json=None,
):
    """
    Run model evaluation with parameter optimization and comparison with SR models.
    
    This function loads synthetic data from Step 1, optimizes parameters of parametric models,
    and compares them with SR models using AIC ranking.
    
    Parameters:
    -----------
    models_file : str, optional
        Path to JSON file containing parametric models with format:
        {
            "model_name": {
                "equation": "k1*C_B/(1+k2*C_B)",
                "initial_params": [1.0, 0.1]
            }
        }
    models_dict : dict, optional
        Dictionary of parametric models (alternative to models_file)
    experiments : list, optional
        List of experiment numbers to evaluate on (default: [1, 2, 3, 4, 5])
    data_file : str, optional
        Path to synthetic data file (default: BASE_DIR/Global/synthetic_data_step1.npz)
    sr_file : str, optional
        Path to SR models file (default: auto-detect based on validation setting)
    verbose : bool
        Print progress messages and results (default: True)
    
    Returns:
    --------
    list
        List of evaluation results sorted by AIC, each containing:
        - model_name: str
        - equation: str (original equation)
        - optimized_equation: str (with optimized parameters)
        - optimized_params: list
        - num_params: int
        - nll: float
        - aic: float
        - rank: int
        - delta_aic: float
        - type: "parametric" or "SR"
    
    Examples:
    ---------
    # Usar archivo JSON
    results = run_model_evaluation(models_file="my_models.json")
    
    # Usar diccionario directamente
    models = {"model1": {"equation": "k1*C_B", "initial_params": [1.0]}}
    results = run_model_evaluation(models_dict=models)
    
    # Especificar experimentos
    results = run_model_evaluation(models_file="my_models.json", experiments=[1,2,3])
    
    # Sin output verbose
    results = run_model_evaluation(models_file="my_models.json", verbose=False)
    """
    if experiments is None:
        experiments = [1, 2, 3, 4, 5]
    
    if data_file is None:
        data_file = f"{SHARED_DATA_DIR}/synthetic_data_step1.npz"
    
    if verbose:
        print("\n" + "="*70)
        print("PARAMETRIC vs SR MODEL COMPARISON")
        print("="*70)
    
    # Load synthetic data from Step 1
    try:
        in_silico_data, no_noise_data = load_synthetic_data(data_file)
        if verbose:
            print(f"\n✓ Loaded synthetic data from {data_file}")
            print(f"  Experiments available: {[int(k.split('_')[1]) for k in in_silico_data.keys()]}")
    except FileNotFoundError:
        raise FileNotFoundError(f"Data file not found: {data_file}. Run main.py first to generate synthetic data")
    
    # Load parametric models
    if models_file is not None:
        with open(models_file) as f:
            models = json.load(f)
    elif models_dict is not None:
        models = models_dict
    else:
        raise ValueError("Must provide either models_file or models_dict")
    
    if verbose:
        print(f"✓ Loaded {len(models)} parametric models")
        print(f"✓ Evaluating on experiments: {experiments}\n")
    
    # Evaluate parametric models
    if verbose:
        print("Optimizing parametric models:")
    results = evaluate_models(models, in_silico_data, no_noise_data, experiments, n_starts=n_starts, init_range=init_range)
    
    # Add SR models
    if sr_file is None:
        # Auto-detect SR file
        from config import USE_HOLDOUT_VALIDATION_FOR_AIC
        if USE_HOLDOUT_VALIDATION_FOR_AIC:
            sr_file = f"{BASE_DIR}/Global/best_rate_models_validation.json"
        else:
            sr_file = f"{BASE_DIR}/Global/best_rate_models_all_experiments.json"
    
    if verbose:
        print("\nEvaluating SR models on selected experiments...")
    sr_models = load_sr_models(sr_file)
    if sr_models:
        if verbose:
            print(f"✓ Loaded {len(sr_models)} SR models")
        sr_results = evaluate_sr_models(sr_models, in_silico_data, no_noise_data, experiments)
        results.extend(sr_results)
    elif verbose:
        print("⚠ No SR models found")
    
    # Sort by AIC
    results.sort(key=lambda x: x["aic"])
    best_aic = results[0]["aic"] if results else 1e20
    
    for i, r in enumerate(results):
        r["rank"] = i + 1
        r["delta_aic"] = float(r["aic"] - best_aic)
    
    # Display results
    if verbose:
        print("\n" + "="*70)
        print("COMPARISON RESULTS (sorted by AIC)")
        print("="*70)
        for r in results[:10]:
            model_type = "SR" if r["type"] == "SR" else "Parametric"
            print(f"\nRank {r['rank']}: {r['model_name']} [{model_type}]")
            print(f"  Equation:  {r['equation']}")
            if r["optimized_params"]:
                print(f"  Params:    {r['optimized_params']}")
            print(f"  Num Params: {r['num_params']}")
            print(f"  AIC:       {r['aic']:.2f}")
            print(f"  NLL:       {r['nll']:.6e}")
            print(f"  Delta AIC: {r['delta_aic']:.2f}")
        
        print("\n" + "="*70)

    if output_json is None:
        output_json = os.path.join(os.path.dirname(__file__), "model_evaluation_results.json")

    save_model_evaluation_snapshot(
        results=results,
        output_path=output_json,
        experiments=experiments,
        metadata={
            "source": "model_evaluation",
            "n_starts": n_starts,
            "init_range": list(init_range),
        },
    )
    if verbose:
        print(f"✓ Saved JSON results to {output_json}")
    
    return results


if __name__ == "__main__":
    import os
    import time

    # Default models file - change this line to use a different JSON file
    default_models_file = os.path.join(os.path.dirname(__file__), "example_parametric_models.json")

    if len(sys.argv) < 2:
        models_file = default_models_file
    else:
        models_file = sys.argv[1]

    # Get experiments (default: 1-5)
    if len(sys.argv) > 2:
        experiments = [int(x.strip()) for x in sys.argv[2].split(",")]
    else:
        experiments = None

    output_json = sys.argv[3] if len(sys.argv) > 3 else None

    start_time = time.perf_counter()

    # Run evaluation
    run_model_evaluation(
        models_file=models_file,
        experiments=experiments or [1, 2, 3, 4],
        output_json=output_json,
    )

    elapsed_time = time.perf_counter() - start_time
    print(f"\nElapsed time: {elapsed_time:.2f} s")
