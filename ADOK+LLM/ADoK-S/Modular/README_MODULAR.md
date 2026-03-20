"""
README - Modular Iterative Pipeline Structure

This is a refactored version of Iterative_pipeline_with_opt-without-noise1.py
organized into separate, well-structured modules.

The original file (Iterative_pipeline_with_opt-without-noise1.py) remains unchanged,
providing an alternative view of the complete pipeline.
"""

# ============================================================================
# MODULE ORGANIZATION
# ============================================================================

The codebase is now organized as follows:

1. config.py
   - All global constants and configuration parameters
   - Random seed, optimization bounds, experiment setup
   - Chemical system configuration (species, stoichiometry, time)
   - Easy single place to modify experimental parameters

2. kinetic_model.py
   - Contains the actual kinetic model for Hydrodealkylation of Toluene
   - Pure chemical model definition
   - Serves as the ground truth for synthetic data generation

3. helpers.py
   - Utility functions for working with equations (parsing, evaluation)
   - Likelihood calculations (NLL, NLL_models)
   - Parameter extraction from equations
   - Equation transformations (derivatives -> rates)
   - Functions adapted from sym_reg_models.py

4. data_generation.py
   - Initial condition setup
   - Synthetic data generation with/without noise
   - ODE integration for ground truth trajectories

5. concentration_models.py
   - Symbolic regression for concentration profiles
   - Parameter optimization for concentration equations
   - Model comparison via AIC
   - Numerical derivative computation
   - Results saving (JSON, CSV)

6. rate_models.py
   - Symbolic regression for rate equations (global)
   - Rate equation parameter optimization via ODE integration
   - Model building and comparison framework
   - Equation transformation from derivatives to rates
   - Advanced multistart optimization with adaptive strategies

7. evaluation.py
   - Final model comparison and ranking
   - AIC calculation with variance per species
   - NLL calculations
   - Results aggregation and sorting

8. plotting.py
   - Visualization functions
   - Final model prediction plots against observed data

9. main.py
   - Orchestrates the complete workflow
   - Runs Steps 1-8 of the iterative pipeline
   - Imports from all modules
   - Can be executed as entry point: python main.py

# ============================================================================
# WORKFLOW STEPS
# ============================================================================

Step 1: Data Generation
  - Builds initial conditions from configuration
  - Generates synthetic in-silico data
  - Handles noise addition

Step 2: Concentration Symbolic Regression
  - Runs PySR on each species for each experiment
  - Generates hall_of_fame equations

Step 3: Concentration Parameter Optimization
  - Fits parameters in concentration equations
  - Saves optimized models to JSON

Step 4: Model Comparison (AIC)
  - Compares concentration models per experiment/species
  - Selects best model for each

Step 5: Derivative Computation
  - Computes numerical derivatives using best concentration models
  - Saves derivatives for rate SR

Step 6: Rate Symbolic Regression
  - Runs PySR on global concatenated rate data
  - All experiments combined for robust rate inference

Step 7: Rate Model Building
  - Loads global rate equations
  - Optimizes parameters globally via ODE integration
  - Uses adaptive multistart optimization

Step 8: Final Model Ranking
  - Compares all rate models using AIC
  - Variance per species normalization
  - Sorts by AIC and saves results

# ============================================================================
# HOW TO USE
# ============================================================================

Run the complete pipeline:
  python main.py

Run individual pipeline steps (for development/debugging):
  from data_generation import build_initial_conditions, generate_data
  from concentration_models import build_concentration_models
  from rate_models import build_rate_models
  ... etc

Modify parameters:
  Edit config.py to change:
  - EXPERIMENTS_TO_RUN
  - BASE_DIR
  - TIMESTEPS, NOISE_STD
  - ENABLE_CONCENTRATION_PARAMETER_OPTIMIZATION
  - Optimization bounds and timeouts

# ============================================================================
# KEY IMPROVEMENTS OVER MONOLITHIC VERSION
# ============================================================================

✓ Clear separation of concerns - each module has one responsibility
✓ Easy to test - functions can be tested independently
✓ Maintainability - changes to one area don't affect others
✓ Reusability - functions can be imported and used separately
✓ Readability - smaller files are easier to understand
✓ Configuration centralized - all parameters in one place
✓ Documentation - docstrings for all functions
✓ Debugging - easier to identify issues in specific modules
✓ Workflow clarity - main.py shows the complete 8-step process

# ============================================================================
# DEPENDENCIES
# ============================================================================

Core:
  - numpy
  - pandas
  - scipy
  - sympy
  - matplotlib

Machine Learning / SR:
  - pysr
  - numdifftools

# ============================================================================
# OUTPUT STRUCTURE
# ============================================================================

Results are organized in: {BASE_DIR}/
  Exp{N}/
    SR/
      {Species}_{N}/
        hall_of_fame.csv
    optimized_concentration_models_Exp{N}.json
    estimated_derivatives_Exp{N}.csv
    estimated_derivatives_Exp{N}.json
  
  Global/
    Rate Models/
      rate_{Species}_global/
        hall_of_fame.csv
    best_rate_models_all_experiments.json
    Experiment_{N}_Final_Model_Hydro.png
"""
