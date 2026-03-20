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
        Concentration state [T, H, B, M]
    
    Returns:
    --------
    list
        Derivatives d[T]/dt, d[H]/dt, d[B]/dt, d[M]/dt
    """
    k_1 = 2
    k_2 = 9
    k_3 = 5
    
    dTdt = (-1) * ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dHdt = (-1) * ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dBdt = ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    dMdt = ((k_1 * z[1] * z[0]) / (1 + k_2 * z[2] + k_3 * z[0]))
    
    dzdt = [dTdt, dHdt, dBdt, dMdt]
    return dzdt
