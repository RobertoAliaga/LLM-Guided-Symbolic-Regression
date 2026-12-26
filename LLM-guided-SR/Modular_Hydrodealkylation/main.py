"""
Main module for the iterative pipeline.
Orchestrates all steps of the workflow: data generation, symbolic regression,
model building, parameter optimization, and evaluati on.
"""

import json
import os
import time
import numpy as np

from config import (
    ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION,
    EXPERIMENTS_TO_RUN,
    BASE_DIR,
    SHARED_DATA_DIR,
    SPECIES,
    USE_HOLDOUT_VALIDATION_FOR_AIC,
    AIC_VALIDATION_EXPERIMENTS,
    AIC_VALIDATION_INITIAL_CONDITIONS,
    INCLUDE_GROUND_TRUTH_MODEL_IN_AIC,
    GROUND_TRUTH_RATE_EQUATION,
    GROUND_TRUTH_NUM_PARAMS,
)
from data_generation import (
    build_initial_conditions,
    generate_data,
    load_synthetic_data,
    save_synthetic_data,
)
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
from result_saver import (
    save_experiment_data_json,
    save_model_evaluation_snapshot,
)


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
    
    # Start overall timer
    overall_start = time.perf_counter()
    
    # STEP 1: Data generation
    step1_start = time.perf_counter()
    print("STEP 1: Data generation")
    initial_conditions = build_initial_conditions(EXPERIMENTS_TO_RUN)

    os.makedirs(SHARED_DATA_DIR, exist_ok=True)
    data_file = f"{SHARED_DATA_DIR}/synthetic_data_step1.npz"

    existing_in_silico_data, existing_no_noise_data = load_synthetic_data(data_file)
    if existing_in_silico_data:
        print(f"  ✓ Loaded existing synthetic data from {data_file}")
    else:
        print(f"  ✓ No existing synthetic data file found at {data_file}")

    missing_experiments = [
        exp for exp in EXPERIMENTS_TO_RUN if f"exp_{exp}" not in existing_in_silico_data
    ]
    if missing_experiments:
        print(f"  ✓ Generating data for missing experiments: {missing_experiments}")
        new_in_silico_data, new_no_noise_data = generate_data(
            missing_experiments, initial_conditions
        )
        existing_in_silico_data.update(new_in_silico_data)
        existing_no_noise_data.update(new_no_noise_data)
        in_silico_data = existing_in_silico_data
        no_noise_data = existing_no_noise_data
        save_synthetic_data(data_file, in_silico_data, no_noise_data)
        print(f"  ✓ Synthetic data updated and saved to {data_file}\n")
    else:
        in_silico_data = existing_in_silico_data
        no_noise_data = existing_no_noise_data
        print(f"  ✓ All requested experiments already present in {data_file}\n")

    save_experiment_data_json(
        output_path=os.path.join(SHARED_DATA_DIR, "synthetic_data_step1.json"),
        in_silico_data=in_silico_data,
        no_noise_data=no_noise_data,
        initial_conditions=initial_conditions,
        experiments=EXPERIMENTS_TO_RUN,
        metadata={
            "pipeline_step": "main",
            "use_holdout_validation": USE_HOLDOUT_VALIDATION_FOR_AIC,
            "experiments": EXPERIMENTS_TO_RUN,
        },
    )

    step1_elapsed = time.perf_counter() - step1_start
    print(f"  ⏱ STEP 1 took {step1_elapsed:.2f}s\n")

    # STEP 2: Symbolic regression for concentration profiles
    step2_start = time.perf_counter()
    print("STEP 2: Symbolic regression for concentration profiles")
    run_concentration_sr(EXPERIMENTS_TO_RUN, in_silico_data)
    print("  ✓ Concentration SR complete\n")

    step2_elapsed = time.perf_counter() - step2_start
    print(f"  ⏱ STEP 2 took {step2_elapsed:.2f}s\n")

    # STEP 3: Concentration-model parameter optimization
    step3_start = time.perf_counter()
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

    step3_elapsed = time.perf_counter() - step3_start
    print(f"  ⏱ STEP 3 took {step3_elapsed:.2f}s\n")

    # STEP 4: Model comparison per experiment/species (AIC)
    step4_start = time.perf_counter()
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

    step4_elapsed = time.perf_counter() - step4_start
    print(f"  ⏱ STEP 4 took {step4_elapsed:.2f}s\n")

    # STEP 5: Numerical derivatives for best concentration models
    step5_start = time.perf_counter()
    print("STEP 5: Numerical derivatives for best concentration models")
    derivatives_dict = compute_derivatives(EXPERIMENTS_TO_RUN, best_model_conc)
    save_derivatives(EXPERIMENTS_TO_RUN, derivatives_dict)
    print("  ✓ Derivatives computed and saved\n")

    step5_elapsed = time.perf_counter() - step5_start
    print(f"  ⏱ STEP 5 took {step5_elapsed:.2f}s\n")

    # STEP 6: Symbolic regression for rates (global concatenated data)
    step6_start = time.perf_counter()
    print("STEP 6: Symbolic regression for rates (global concatenated data)")
    run_rate_sr(EXPERIMENTS_TO_RUN, in_silico_data, derivatives_dict)
    print("  ✓ Rate SR complete\n")

    step6_elapsed = time.perf_counter() - step6_start
    print(f"  ⏱ STEP 6 took {step6_elapsed:.2f}s\n")

    # STEP 7: Load SR rate models (global per species) with parameter optimization
    step7_start = time.perf_counter()
    print("STEP 7: Load SR rate models (global per species) with parameter optimization")
    rate_models = build_rate_models(
        EXPERIMENTS_TO_RUN,
        in_silico_data,
        derivatives_dict,
        optimize_parameters=True,
        initial_conditions=initial_conditions,
    )
    print("  ✓ Rate models built with optimized parameters\n")

    step7_elapsed = time.perf_counter() - step7_start
    print(f"  ⏱ STEP 7 took {step7_elapsed:.2f}s\n")

    # STEP 8: AIC calculation and model ranking via ODE integration (variance per species)
    step8_start = time.perf_counter()
    if USE_HOLDOUT_VALIDATION_FOR_AIC:
        print(
            "STEP 8: AIC calculation and model ranking on hold-out validation ICs "
            f"{AIC_VALIDATION_EXPERIMENTS}"
        )

        validation_initial_conditions = {}
        for idx, exp_num in enumerate(AIC_VALIDATION_EXPERIMENTS, start=1):
            val_key = f"val_ic_{idx}"
            if val_key not in AIC_VALIDATION_INITIAL_CONDITIONS:
                raise KeyError(f"Missing {val_key} in AIC_VALIDATION_INITIAL_CONDITIONS")
            validation_initial_conditions[val_key] = AIC_VALIDATION_INITIAL_CONDITIONS[val_key]

        validation_data, validation_no_noise_data = generate_data(
            AIC_VALIDATION_EXPERIMENTS,
            validation_initial_conditions,
        )

        aic_experiments = AIC_VALIDATION_EXPERIMENTS
        aic_data = validation_data
        aic_no_noise_data = validation_no_noise_data
        output_rate_file = f"{BASE_DIR}/Global/best_rate_models_validation.json"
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

    step8_elapsed = time.perf_counter() - step8_start
    print(f"  ⏱ STEP 8 took {step8_elapsed:.2f}s\n")

    # Save results
    print("Saving results...")
    os.makedirs(f"{BASE_DIR}/Global", exist_ok=True)
    with open(output_rate_file, "w") as f:
        json.dump(best_rate_models, f, indent=4)
    print(f"  ✓ Results saved to {output_rate_file}\n")

    save_experiment_data_json(
        output_path=os.path.join(SHARED_DATA_DIR, "synthetic_data_step1.json"),
        in_silico_data=in_silico_data,
        no_noise_data=no_noise_data,
        initial_conditions=initial_conditions,
        experiments=EXPERIMENTS_TO_RUN,
        metadata={
            "pipeline_step": "main",
            "use_holdout_validation": USE_HOLDOUT_VALIDATION_FOR_AIC,
            "experiments": EXPERIMENTS_TO_RUN,
        },
    )
    save_model_evaluation_snapshot(
        results=best_rate_models,
        output_path=f"{BASE_DIR}/Global/model_evaluation_results.json",
        experiments=EXPERIMENTS_TO_RUN,
        metadata={
            "pipeline_step": "main",
            "use_holdout_validation": USE_HOLDOUT_VALIDATION_FOR_AIC,
            "experiments": EXPERIMENTS_TO_RUN,
            "include_ground_truth_model": INCLUDE_GROUND_TRUTH_MODEL_IN_AIC,
            "ground_truth_rate_equation": GROUND_TRUTH_RATE_EQUATION,
            "ground_truth_num_params": GROUND_TRUTH_NUM_PARAMS,
        },
    )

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
        
        print("\nPlotting final predictions...")
        plot_final_best_rate_model(EXPERIMENTS_TO_RUN, in_silico_data, no_noise_data, best)
        if USE_HOLDOUT_VALIDATION_FOR_AIC:
            plot_final_best_rate_model(
                aic_experiments,
                aic_data,
                aic_no_noise_data,
                best,
                file_suffix="_Validation",
            )
        print("  ✓ Plots saved\n")

    print("="*70)
    print("WORKFLOW COMPLETE")
    print("="*70)
    
    # Print and save timing summary
    overall_elapsed = time.perf_counter() - overall_start
    
    timing_lines = [
        "\n⏱ TIMING SUMMARY",
        "="*70,
        f"  STEP 1 (Data generation):                    {step1_elapsed:7.2f}s",
        f"  STEP 2 (Concentration SR):                   {step2_elapsed:7.2f}s",
        f"  STEP 3 (Concentration optimization):          {step3_elapsed:7.2f}s",
        f"  STEP 4 (Model comparison):                   {step4_elapsed:7.2f}s",
        f"  STEP 5 (Numerical derivatives):              {step5_elapsed:7.2f}s",
        f"  STEP 6 (Rate SR):                            {step6_elapsed:7.2f}s",
        f"  STEP 7 (Rate model optimization):            {step7_elapsed:7.2f}s",
        f"  STEP 8 (AIC calculation):                    {step8_elapsed:7.2f}s",
        "-"*70,
        f"  TOTAL:                                       {overall_elapsed:7.2f}s",
        "="*70 + "\n"
    ]
    
    # Print to console
    for line in timing_lines:
        print(line)
    
    # Save to file
    timing_log_path = f"{BASE_DIR}/Global/timing_log.txt"
    try:
        with open(timing_log_path, "w") as f:
            f.write("\n".join(timing_lines))
        print(f"✓ Timing summary saved to: {timing_log_path}")
    except Exception as e:
        print(f"⚠ Warning: Could not save timing log: {e}")


if __name__ == "__main__":
    main()
