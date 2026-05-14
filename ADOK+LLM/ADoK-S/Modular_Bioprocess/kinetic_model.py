"""
Kinetic model module.
Contains the actual kinetic model function for the bioprocess system.
"""

from config import SPECIES


def kinetic_model(t, z):
    """
    Kinetic model for bioprocess.
    
    Parameters:
    -----------
    t : float
        Time
    z : array-like
        Concentration state [B, S, P]
    
    Returns:
    --------
    list
        Derivatives d[B]/dt, d[S]/dt, d[P]/dt
    """
    k_1 = 2
    k_2 = 9
    k_3 = 5
    
    dBdt = (-1) * ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dSdt = (-1) * ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dBdt = ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dMdt = ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    
    dzdt = [dTdt, dHdt, dBdt, dMdt]
    return dzdt
