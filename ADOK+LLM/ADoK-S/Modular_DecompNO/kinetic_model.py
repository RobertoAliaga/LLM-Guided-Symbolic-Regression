"""
Kinetic model module.
Contains the actual kinetic model function for the Hydrodealkylation of Toluene system.
"""

from config import SPECIES


def kinetic_model(t, z):
    """
    Kinetic model for Hydrodealkylation of Toluene system.
    
    Parameters:
    -----------
    t : float
        Time
    z : array-like
        Concentration state [NO, Ni, Ox]
    
    Returns:
    --------
    list
        Derivatives d[T]/dt, d[H]/dt, d[B]/dt, d[M]/dt
    """
    k_1 = 2 
    k_2 = 5

    dNOdt = (-1) * ((k_1 * z[0]**2) / (1 + k_2 * z[0]))
    dNdt = ((k_1 * z[0]**2) / (1 + k_2 * z[0]))
    dOdt = (1/2) * ((k_1 * z[0]**2) / (1 + k_2 * z[0]))

    dzdt = [dNOdt, dNdt, dOdt]
    return dzdt
