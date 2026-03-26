"""
Model evaluation with parameter optimization.
Loads data from Step 1, optimizes parametric models, and compares with SR models via AIC.
"""

import json
import sys
import numpy as np
from scipy.optimize import minimize

from config import SPECIES, STOICH_COEFFS, BASE_DIR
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


def optimize_model_parameters(equation, initial_params, in_silico_data, no_noise_data, experiments):
    """Optimize model parameters using L-BFGS-B on all experiments."""
    num_species = len(SPECIES)
    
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
                pred_conc = simulate_concentrations_from_rate(
                    opt_equation, observed_conc, STOICH_COEFFS, initial_condition=z0
                )
                nll_exp = NLL_kinetics(observed_conc, pred_conc, num_species, observed_conc.shape[1])
                total_nll += nll_exp
            except:
                return 1e99  # Large penalty if simulation fails
        
        return total_nll
    
    # Optimize parameters
    result = minimize(
        objective,
        initial_params,
        method="L-BFGS-B",
        bounds=[(-10, 10) for _ in initial_params],
        options={"maxfun": 1000}
    )
    
    optimized_params = result.x if result.success else initial_params
    final_nll = result.fun if result.success else objective(initial_params)
    
    return optimized_params, final_nll


def evaluate_models(models_dict, in_silico_data, no_noise_data, experiments):
    """Evaluate parametric models with optimized parameters."""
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
            
            # Optimize parameters
            opt_params, nll = optimize_model_parameters(
                equation, initial_params, in_silico_data, no_noise_data, experiments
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


def add_sr_models(results, sr_models):
    """Add SR models to results for comparison."""
    for sr_model in sr_models:
        # Extract info from SR model (already has AIC, NLL calculated)
        results.append({
            "model_name": f"SR_{sr_model.get('origin_species', 'unknown')}",
            "equation": sr_model.get("equation_optimized", ""),
            "optimized_equation": sr_model.get("equation_optimized", ""),
            "optimized_params": sr_model.get("parameters", []),
            "num_params": int(sr_model.get("num_params", 0)),
            "nll": float(sr_model.get("nll", 1e99)),
            "aic": float(sr_model.get("aic", 1e99)),
            "type": "SR",
        })


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python model_evaluation.py <models.json> [experiments]")
        print("Example: python model_evaluation.py example_parametric_models.json 1,2,3,4,5")
        sys.exit(1)
    
    models_file = sys.argv[1]
    
    # Get experiments (default: 1-5)
    if len(sys.argv) > 2:
        experiments = [int(x.strip()) for x in sys.argv[2].split(",")]
    else:
        experiments = [1, 2, 3, 4, 5]
    
    print("\n" + "="*70)
    print("PARAMETRIC vs SR MODEL COMPARISON")
    print("="*70)
    
    # Load synthetic data from Step 1
    data_file = f"{BASE_DIR}/Global/synthetic_data_step1.npz"
    try:
        in_silico_data, no_noise_data = load_synthetic_data(data_file)
        print(f"\n✓ Loaded synthetic data from {data_file}")
        print(f"  Experiments available: {[int(k.split('_')[1]) for k in in_silico_data.keys()]}")
    except FileNotFoundError:
        print(f"✗ Data file not found: {data_file}")
        print("  Run main.py first to generate and save synthetic data")
        sys.exit(1)
    
    # Evaluate parametric models
    with open(models_file) as f:
        models = json.load(f)
    print(f"✓ Loaded {len(models)} parametric models")
    print(f"✓ Evaluating on experiments: {experiments}\n")
    
    print("Optimizing parametric models:")
    results = evaluate_models(models, in_silico_data, no_noise_data, experiments)
    
    # Add SR models
    print("\nLoading SR models...")
    sr_file = f"{BASE_DIR}/Global/best_rate_models_all_experiments.json"
    sr_models = load_sr_models(sr_file)
    if sr_models:
        print(f"✓ Loaded {len(sr_models)} SR models")
        add_sr_models(results, sr_models)
    
    # Sort by AIC
    results.sort(key=lambda x: x["aic"])
    best_aic = results[0]["aic"] if results else 1e99
    
    for i, r in enumerate(results):
        r["rank"] = i + 1
        r["delta_aic"] = float(r["aic"] - best_aic)
    
    # Display results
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
