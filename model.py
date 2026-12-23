import numpy as np

def simulate_photocurrent_endpoints(duty_cycles,
                                    k1, e1, c1, k2, e2, c2, baseline,
                                    period=None,
                                    T_on=None,
                                    T_off=None,
                                    n1_0=0.0,
                                    n2_0=0.0,
                                    Lambda = 0) :
    
    duty_cycles = np.asarray(duty_cycles, dtype=float)
    n_cycles = len(duty_cycles)

    r1, r2 = k1 + e1, k2 + e2        # effective capture rate
    ss1, ss2 = k1 / r1, k2 / r2      # steady-state trap population

    t_end = np.empty(n_cycles)
    I_end = np.empty(n_cycles)
    n1_end = np.empty(n_cycles)
    n2_end = np.empty(n_cycles)

    n1, n2 = n1_0, n2_0
    t_cursor = 0.0

# First time step

    feedback = 1                    # no feedback for the first input, previous time step output I_ph(t-1) is undefined 
    ton = (duty_cycles[0] * feedback) * period
    toff = period - ton

    n1_mid = ss1 + (n1 - ss1) * np.exp(- r1 * ton)
    n2_mid = ss2 + (n2 - ss2) * np.exp(- r2 * ton)

    n1 = n1_mid * np.exp(- e1 * toff)
    n2 = n2_mid * np.exp(- e2 * toff)

    t_cursor += ton + toff
    t_end[0] = t_cursor
    n1_end[0] = n1
    n2_end[0] = n2
    I_end[0] = baseline + c1 * n1 + c2 * n2

# Following time steps

    for idx in range(1, n_cycles):

        # if Lambda = 0 -> feedback = 1
        feedback = np.exp(Lambda * I_end[idx - 1]) / (1 - duty_cycles[idx] + duty_cycles[idx] * np.exp(Lambda * I_end[idx - 1]))

        ton = (duty_cycles[idx] * feedback) * period
        toff = period - ton

        # photocurrent is simulated at the end of the ON phase 
        n1_mid = ss1 + (n1 - ss1) * np.exp(- r1 * ton)
        n2_mid = ss2 + (n2 - ss2) * np.exp(- r2 * ton)
      
        # photocurrent is simulated at the end of the OFF phase : end-of-cycle photocurrent 
        n1 = n1_mid * np.exp(- e1 * toff)
        n2 = n2_mid * np.exp(- e2 * toff)

        t_cursor += ton + toff
        t_end[idx] = t_cursor
        n1_end[idx] = n1
        n2_end[idx] = n2
        I_end[idx] = baseline + c1 * n1 + c2 * n2

    return dict(t_end = t_end, I_end = I_end,
                n1_end = n1_end, n2_end = n2_end,
                duty_cycles = duty_cycles, 
                T_on = T_on, T_off = T_off)
