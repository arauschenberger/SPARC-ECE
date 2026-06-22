"""
Plot tau_1^O (1-O) and tau_2^X (2-X) optical depth vs. major radius R
for the SPARC primary reference discharge, using the corrected formulas
derived from Bornatici et al. (1983), Table IV:

    tau_1^O = pi^2 * sqrt(1 - (wpe/wce)^2) * <D1> * (wpe/wce)^2
              * (Te/me c^2) * (R / lambda_1)

    tau_2^X = 2*pi^2 * <A2> * (wpe/wce)^2 * (Te/me c^2) * (R / lambda_2)

where lambda_1 = c/f_ce (fundamental wavelength) and
      lambda_2 = c/(2*f_ce) (second-harmonic wavelength),
and <D1>, <A2> are taken as 1 (leading-order tenuous-plasma limit;
see thesis Sec. 5.1.2 caveats on the finite-density corrections).

Density and temperature profiles are simple parabolic shapes
(consistent with the synthetic profile shapes used elsewhere in
Chapter 5, e.g. Figure 5.1) peaking at the PRD core values.
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------
eps0 = 8.8541878128e-12     # vacuum permittivity [F/m]
e = 1.602176634e-19         # elementary charge [C]
me = 9.1093837015e-31       # electron rest mass [kg]
c = 2.99792458e8            # speed of light [m/s]
mec2_keV = 510.998950       # electron rest energy [keV]


def f_ce_GHz(B):
    """Fundamental electron cyclotron frequency [GHz] for field B [T]."""
    return e * B / me / (2 * np.pi) / 1e9


def f_pe_GHz(n_e):
    """Electron plasma frequency [GHz] for density n_e [m^-3]."""
    n_e = np.maximum(n_e, 0.0)
    return (1 / (2 * np.pi)) * np.sqrt(n_e * e**2 / (eps0 * me)) / 1e9


# ---------------------------------------------------------------
# SPARC PRD-like geometry and profile parameters
# ---------------------------------------------------------------
R0 = 1.85       # major radius [m]
a = 0.57        # minor radius [m]
B0 = 12.2       # on-axis toroidal field [T]
ne0 = 3.0e20    # core (peak) electron density [m^-3]
Te0 = 10.0      # core (peak) electron temperature [keV]

# Plot from the magnetic axis (core) out to the LFS edge, i.e. R increasing
# from R0 to R0+a. Avoid the exact edge (rho=1) where ne, Te -> 0 and
# tau -> 0 trivially; stop just shy of the separatrix.
R = np.linspace(R0, R0 + a - 0.005, 400)
rho = np.abs(R - R0) / a

# Parabolic density and temperature profiles, peaking at the core
n_e = ne0 * (1 - rho**2)
T_e = Te0 * (1 - rho**2)   # keV

# 1/R toroidal field
B = B0 * R0 / R

# ---------------------------------------------------------------
# Optical depth calculation
# ---------------------------------------------------------------
fce = f_ce_GHz(B)               # GHz, fundamental
fpe = f_pe_GHz(n_e)              # GHz

wpe_over_wce_sq = (fpe / fce) ** 2
Te_over_mec2 = T_e / mec2_keV    # = (v_t/c)^2, per Bornatici Eq. (2.3.30)

lambda1 = c / (fce * 1e9)        # wavelength at fundamental [m]
lambda2 = c / (2 * fce * 1e9)    # wavelength at 2nd harmonic [m]

D1 = 1.0   # <D1> ~ 1, leading-order tenuous-plasma limit (see thesis caveat)
A2 = 1.0   # <A2> ~ 1, leading-order tenuous-plasma limit (see thesis caveat)

density_factor_O1 = np.sqrt(np.clip(1 - wpe_over_wce_sq, 0, None))

tau1_O = (
    np.pi**2
    * density_factor_O1
    * D1
    * wpe_over_wce_sq
    * Te_over_mec2
    * (R / lambda1)
)

tau2_X = (
    2 * np.pi**2
    * A2
    * wpe_over_wce_sq
    * Te_over_mec2
    * (R / lambda2)
)

# ---------------------------------------------------------------
# Plot
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.5))

ax.plot(R, tau1_O, label=r"$\tau_1^{O}$ (1-O, fundamental)", color="#1f77b4", lw=2)
ax.plot(R, tau2_X, label=r"$\tau_2^{X}$ (2-X, 2nd harmonic)", color="#d62728", lw=2)

ax.axhline(1, color="gray", ls="--", lw=1, alpha=0.7, label=r"$\tau = 1$ (thin/thick boundary)")

ax.set_yscale("log")
ax.set_xlim(R0, R0 + a)
ax.set_xlabel("Major radius $R$ [m]  (core $\\to$ LFS edge)")
ax.set_ylabel(r"Optical depth $\tau$")
ax.set_title(
    "SPARC PRD-like optical depth, core to edge\n"
    r"($B_0=12.2$ T, $n_{e0}=3\times10^{20}\,\mathrm{m}^{-3}$, $T_{e0}=10$ keV, parabolic profiles)"
)
ax.legend(loc="lower left", fontsize=9)
ax.grid(True, which="both", alpha=0.3)

fig.tight_layout()
fig.savefig("/mnt/user-data/outputs/tau_vs_R.png", dpi=200)
print("Saved plot to tau_vs_R.png")

# ---------------------------------------------------------------
# Print core values for reference / cross-check against thesis text
# ---------------------------------------------------------------
print(f"\nAt R = R0 = {R0} m (core):")
print(f"  tau_1^O = {tau1_O[0]:.1f}")
print(f"  tau_2^X = {tau2_X[0]:.1f}")
print(f"\nAt R = R0 + a = {R0 + a:.2f} m (edge):")
print(f"  tau_1^O = {tau1_O[-1]:.3f}")
print(f"  tau_2^X = {tau2_X[-1]:.3f}")
