"""
Helper functions module.
Contains utility functions for equation parsing, likelihood calculations, and parameter extraction.
Adapted from sym_reg_models.py.
"""

import re
import numpy as np
import pandas as pd
from sympy import Float, simplify, sympify

from config import STOICH_COEFFS


def read_equation_strings(path):
    """
    Read equation strings from a CSV file (hall_of_fame.csv from PySR).
    
    Parameters:
    -----------
    path : str
        Path to the CSV file containing equations
    
    Returns:
    --------
    numpy.ndarray
        Array of equation strings
    """
    data = pd.read_csv(path)
    return data["Equation"].values


def make_equation_func(eq, var_name="t"):
    """
    Create a callable function from an equation string.
    
    Parameters:
    -----------
    eq : str
        Equation string (e.g., from symbolic regression output)
    var_name : str
        Name of the variable to substitute
    
    Returns:
    --------
    callable
        Function that evaluates the equation
    """
    def f(x):
        equation = eq.replace("x0", var_name)
        equation = equation.replace("exp", "np.exp")
        return eval(equation.replace(var_name, str(x)))

    return f


def NLL(C, y_C, number_datapoints):
    """
    Calculate negative log-likelihood (NLL) for concentration data.
    
    Parameters:
    -----------
    C : array-like
        Predicted concentrations
    y_C : array-like
        Observed concentrations
    number_datapoints : int
        Number of data points
    
    Returns:
    --------
    float
        Negative log-likelihood value
    """
    likelihood = np.empty(number_datapoints)
    mse = np.empty(number_datapoints)

    for i in range(number_datapoints):
        mse[i] = (C[i] - y_C[i]) ** 2

    variance = np.sum(mse) / number_datapoints

    for i in range(number_datapoints):
        likelihood[i] = ((C[i] - y_C[i]) ** 2) / (2 * (variance)) - np.log(
            1 / (np.sqrt(2 * np.pi * (variance)))
        )

    return np.sum(likelihood)


def NLL_models(eq_list, t, data, NLL_species, number_datapoints):
    """
    Calculate NLL for a list of equations.
    
    Parameters:
    -----------
    eq_list : list
        List of equation functions
    t : array-like
        Time points
    data : array-like
        Observed concentration data
    NLL_species : callable
        Function to calculate NLL for a single species
    number_datapoints : int
        Number of data points
    
    Returns:
    --------
    list
        NLL values for each equation
    """
    values = []

    for f in eq_list:
        y_T = []
        for a in t:
            y_T.append(f(a))
        values.append(NLL_species(data, y_T, number_datapoints))

    return values


def number_param_from_equations(equations):
    """
    Extract the number of parameters (numeric literals) from equations.
    
    Parameters:
    -----------
    equations : list
        List of equation strings
    
    Returns:
    --------
    list
        Number of parameters in each equation
    """
    param = []
    for eq in equations:
        func = simplify(eq)
        things = list(func.atoms(Float))
        param.append(len(things))
    return param


def rate_n_param(equations):
    """
    Extract simplified trajectory and parameter count from rate equations.
    
    Parameters:
    -----------
    equations : list
        List of equation strings
    
    Returns:
    --------
    tuple
        (simplified_equations, parameter_counts)
    """
    simple_traj = []
    param = []

    for eq in equations:
        func = simplify(eq)
        func = str(func)
        j = 0
        things = re.findall(r"(\*{2}|\*{0})(\d+\.?\d*)", func)

        for i in range(len(things)):
            if things[i][0] != "**":
                j += 1

        simple_traj.append(func)
        param.append(int(j))

    return simple_traj, param


def derivative_to_rate_equation(equation_str, species_name):
    """
    Convert derivative equation to rate equation, handling stoichiometric coefficients.
    
    Simplifies the expression to avoid /-1 divisions (converts to proper negation).
    
    Parameters:
    -----------
    equation_str : str
        Derivative equation string
    species_name : str
        Name of the species
    
    Returns:
    --------
    str
        Rate equation string
    """
    coeff = STOICH_COEFFS[species_name]
    
    if coeff == 1:
        rate_expr = equation_str
    elif coeff == -1:
        # Instead of dividing by -1, negate the expression properly
        rate_expr = f"-({equation_str})"
    else:
        # For other coefficients, divide normally
        rate_expr = f"({equation_str})/{coeff}"
    
    # Simplify the expression to remove redundant operations
    try:
        simplified = simplify(sympify(rate_expr))
        return str(simplified)
    except Exception:
        # If simplification fails, return the original expression
        return f"({rate_expr})"
