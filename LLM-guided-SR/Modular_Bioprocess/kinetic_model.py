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

    B = z[0]
    Sub = z[1]
    P = z[2]

    phi_max = 0.5
    k_s = 2
    k_phi = 7
    Y_BS = 5
    Y_PS = 2

    phi = phi_max * Sub/(k_s + Sub) * (1 - B/(k_phi + B))
    sigma = -1/Y_BS * phi
    pi = Y_PS/Y_BS * phi
    
    dBdt = phi * B
    dSdt = sigma * B
    dPdt = pi * B
    
    dzdt = [dBdt, dSdt, dPdt]
    return dzdt
