"""
Main module for the iterative pipeline.
Orchestrates all steps of the workflow: data generation, symbolic regression,
model building, parameter optimization, and evaluation.
"""

import json
import os
import numpy as np

from config import (
    ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION,
    EXPERIMENTS_TO_RUN,
    BASE_DIR,
    SPECIES,
    USE_HOLDOUT_VALIDATION_FOR_AIC,
    AIC_VALIDATION_EXPERIMENTS,
    AIC_VALIDATION_INITIAL_CONDITIONS,
    INCLUDE_GROUND_TRUTH_MODEL_IN_AIC,
    GROUND_TRUTH_RATE_EQUATION,
    GROUND_TRUTH_NUM_PARAMS,
)
from data_generation import build_initial_conditions, generate_data
from concentration_models import (
    build_concentration_models,
    compute_derivatives,
    run_concentration_sr,
    save_concentration_models,
    save_derivatives,
)
from rate_models import build_rate_models, run_rate_sr
from evaluation import compare_rate_models_all_experiments, save_best_rate_models
from plotting import plot_final_best_rate_model


def main():
    """
    Run the complete iterative pipeline workflow.
    
    Steps:
    1. Data generation from kinetic model
    2. Symbolic regression for concentration profiles
    3. Concentration model parameter optimization (optional)
    4. AIC-based model comparison per experiment/species
    5. Numerical derivative computation
    6. Symbolic regression for rate equations
    7. Global rate model building with parameter optimization
    8. Rate model AIC calculation and ranking
    """
    
    # STEP 1: Data generation
    print("STEP 1: Data generation")
    initial_conditions = build_initial_conditions(EXPERIMENTS_TO_RUN)
    in_silico_data, no_noise_data = generate_data(EXPERIMENTS_TO_RUN, initial_conditions)
    
    # Save generated data for later model comparison
    os.makedirs(f"{BASE_DIR}/Global", exist_ok=True)
    data_file = f"{BASE_DIR}/Global/synthetic_data_step1.npz"
    np.savez(
        data_file,
        **{k: np.array(v) for k, v in in_silico_data.items()},
        **{f"no_noise_{k}": np.array(v) for k, v in no_noise_data.items()}
    )
    print(f"  ✓ Synthetic data generated and saved to {data_file}\n")

    # STEP 2: Symbolic regression for concentration profiles
    print("STEP 2: Symbolic regression for concentration profiles")
    run_concentration_sr(EXPERIMENTS_TO_RUN, in_silico_data)
    print("  ✓ Concentration SR complete\n")

    # STEP 3: Concentration-model parameter optimization
    print(
        "STEP 3: Concentration-model parameter optimization "
        f"({'ON' if ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION else 'OFF'})"
    )
    optimized_concentrations, best_model_conc = build_concentration_models(
        EXPERIMENTS_TO_RUN,
        in_silico_data,
        optimize_parameters=ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION,
    )
    save_concentration_models(EXPERIMENTS_TO_RUN, optimized_concentrations)
    print("  ✓ Concentration models built and saved\n")

    # STEP 4: Model comparison per experiment/species (AIC)
    print("STEP 4: Model comparison per experiment/species (AIC)")
    for exp_num in EXPERIMENTS_TO_RUN:
        exp_key = f"exp_{exp_num}"
        for spec in SPECIES:
            best = best_model_conc.get(exp_key, {}).get(spec)
            if best:
                print(
                    f"  {exp_key} {spec}: AIC={best['aic']:.6f} Eq={best['equation_optimized']}"
                )
    print()

    # STEP 5: Numerical derivatives for best concentration models
    print("STEP 5: Numerical derivatives for best concentration models")
    derivatives_dict = compute_derivatives(EXPERIMENTS_TO_RUN, best_model_conc)
    save_derivatives(EXPERIMENTS_TO_RUN, derivatives_dict)
    print("  ✓ Derivatives computed and saved\n")

    # STEP 6: Symbolic regression for rates (global concatenated data)
    print("STEP 6: Symbolic regression for rates (global concatenated data)")
    run_rate_sr(EXPERIMENTS_TO_RUN, in_silico_data, derivatives_dict)
    print("  ✓ Rate SR complete\n")

    # STEP 7: Load SR rate models (global per species) with parameter optimization
    print("STEP 7: Load SR rate models (global per species) with parameter optimization")
    rate_models = build_rate_models(
        EXPERIMENTS_TO_RUN,
        in_silico_data,
        derivatives_dict,
        optimize_parameters=True,
        initial_conditions=initial_conditions,
    )
    print("  ✓ Rate models built with optimized parameters\n")

    # STEP 8: AIC calculation and model ranking via ODE integration (variance per species)
    if USE_HOLDOUT_VALIDATION_FOR_AIC:
        print(
            "STEP 8: AIC calculation and model ranking on hold-out validation ICs "
            f"{AIC_VALIDATION_EXPERIMENTS}"
        )

        validation_initial_conditions = {}
        for idx, exp_num in enumerate(AIC_VALIDATION_EXPERIMENTS, start=1):
            val_key = f"val_ic_{idx}"
            if val_key not in AIC_VALIDATION_INITIAL_CONDITIONS:
                raise KeyError(
    os.makedirs(f"{BASE_DIR}/Global", exist_ok=True)
    print("Saving results...")
    with open(output_rate_file, "w") as f:
        json.dump(best_rate_models, f, indent=4)
    print(f"  ✓ Results saved to {output_rate_file}xp_num}"
            validation_initial_conditions[ic_key] = AIC_VALIDATION_INITIAL_CONDITIONS[val_key]

        validation_data, validation_no_noise_data = generate_data(
            AIC_VALIDATION_EXPERIMENTS,
            validation_initial_conditions,
        )

        aic_experiments = AIC_VALIDATION_EXPERIMENTS
        aic_data = validation_data
        aic_no_noise_data = validation_no_noise_data
        output_rate_file = f"{BASE_DIR}/Global/best_rate_models_validation_val_ic_1_val_ic_2.json"
    else:
        print("STEP 8: AIC calculation and model ranking via ODE integration (variance per species)")
        aic_experiments = EXPERIMENTS_TO_RUN
        aic_data = in_silico_data
        aic_no_noise_data = no_noise_data
        output_rate_file = f"{BASE_DIR}/Global/best_rate_models_all_experiments.json"

    best_rate_models = compare_rate_models_all_experiments(
        aic_experiments,
        aic_data,
        aic_no_noise_data,
        derivatives_dict,
        rate_models,
        include_ground_truth_model=INCLUDE_GROUND_TRUTH_MODEL_IN_AIC,
        ground_truth_rate_equation=GROUND_TRUTH_RATE_EQUATION,
        ground_truth_num_params=GROUND_TRUTH_NUM_PARAMS,
    )
    print("  ✓ Models ranked by AIC\n")

    # Save results
    print("Saving results...")
    save_best_rate_models(best_rate_models, EXPERIMENTS_TO_RUN)
    print("  ✓ Results saved\n")

    # Summary and visualization
    if best_rate_models:
        best = best_rate_models[0]
        print("="*70)
        print("BEST GLOBAL RATE MODEL")
        print("="*70)
        print(f"AIC:      {best['aic']:.6f}")
        print(f"NLL:      {best['nll']:.6f}")
        print(f"Params:   {best['num_params']}")
        print(f"Equation: {best['equation_optimized']}")
        print("="*70)
        # Check for ground truth ranking
        ground_truth_model = next(
            (m for m in best_rate_models if m.get("is_ground_truth", False)),
            None,
        )
        if ground_truth_model is not None:
            gt_rank = next(
                idx + 1
                for idx, model in enumerate(best_rate_models)
                if model.get("is_ground_truth", False)
            )
            print(
                "Ground-truth model ranking: "
                f"{gt_rank}/{len(best_rate_models)} | AIC={ground_truth_model['aic']:.6f} | "
                f"ΔAIC(vs best)={ground_truth_model['delta_aic_vs_best']:.6f} | "
                f"NLL={ground_truth_model['nll']:.6f} | k={ground_truth_model['num_params']}"
            )
            delta_best_vs_ground_truth = best["aic"] - ground_truth_model["aic"]
            print(
                f"Delta AIC (best - ground truth): {delta_best_vs_ground_truth:.6f}"
            )
            print()
        
        print("Plotting final predictions...")
        plot_final_best_rate_model(EXPERIMENTS_TO_RUN, in_silico_data, no_noise_data, best)
        if USE_HOLDOUT_VALIDATION_FOR_AIC:
            plot_final_best_rate_model(
                aic_experiments,
                aic_data,
                aic_no_noise_data,
                best,
                file_suffix="_Validation_AIC",
            
        print("Plotting final predictions...")
        plot_final_best_rate_model(EXPERIMENTS_TO_RUN, in_silico_data, no_noise_data, best)
        print("  ✓ Plots saved\n")

    print("="*70)
    print("WORKFLOW COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
