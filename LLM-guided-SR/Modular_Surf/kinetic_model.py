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
        Concentration state [A, B, C]
    
    Returns:
    --------
    list
        Derivatives d[A]/dt, d[B]/dt, d[C]/dt
    """
    k_2 = 1
    k_3 = 2
    k_4 = 0.5

    A = z[0]
    B = z[1]
    C = z[2]

    dAdt = (-0.5) * (((A**(0.5)) * B) / (1 + k_2 * (A**(0.5)) + k_3 * B + k_4 * (B**2)))
    dBdt = (-1) * (((A**(0.5)) * B) / (1 + k_2 * (A**(0.5)) + k_3 * B + k_4 * (B**2)))
    dCdt = (1) * (((A**(0.5)) * B) / (1 + k_2 * (A**(0.5)) + k_3 * B + k_4 * (B**2)))

    dzdt = [dAdt, dBdt, dCdt]
    return dzdt
