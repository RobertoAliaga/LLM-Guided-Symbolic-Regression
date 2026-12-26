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
        Concentration state [A, B, C, D]
    
    Returns:
    --------
    list
        Derivatives d[A]/dt, d[B]/dt, d[C]/dt, d[D]/dt
    """
    k_1 = 0.5
    k_2 = 7
    k_3 = 3
    
    dAdt = (-1) * ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dBdt = (-1) * ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dCdt = ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dDdt = ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    
    dzdt = [dAdt, dBdt, dCdt, dDdt]
    return dzdt
