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
    k_f = 7
    k_r = 3 
    k_A = 4 
    k_B = 2 
    k_C = 6 

    dAdt = (-k_f * z[0] + k_r * z[1]) / (k_A * z[0] + k_B * z[1] + k_C)
    dBdt = (-1) * (-k_f * z[0] + k_r * z[1]) / (k_A * z[0] + k_B * z[1] + k_C)

    dzdt = [dAdt, dBdt]
    return dzdt
