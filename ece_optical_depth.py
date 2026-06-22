"""
ECE Optical Depth at SPARC parameters
Bornatici 1983 approximate forms:

  tau_1^O ≈ (pi/2) * Y^2 * (R/lambda_1) * (Te/me*c^2)
  tau_2^X ≈ (pi/4) * Y^2 * (R/lambda_2) * (Te/me*c^2) * xi

  where Y^2 = (omega_pe/omega_ce)^2
        xi  = (4 - 3*Y^2) / (4 - Y^2)^(3/2)

Profiles from SPARC PRD (sparc_profile_data2.h5).
12.2 T case uses PRD profiles directly.
8.0 T case scales B and Te by the ratio 8.0/B_axis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import h5py

# ── Physical constants ─────────────────────────────────────────────────────
e     = 1.602e-19    # C
me    = 9.109e-31    # kg
c     = 2.998e8      # m/s
eps0  = 8.854e-12    # F/m
keV_J = 1.602e-16   # J per keV

# ── Load PRD profiles ──────────────────────────────────────────────────────
with h5py.File('SPARC_profile_data2.h5', 'r') as f:
    R  = f['R'][()]
    B  = f['B'][()]
    Te = f['Te'][()]          # keV
    ne = f['ne'][()] * 1e19   # convert from 10^19 m^-3 to m^-3

# ── On-axis values ─────────────────────────────────────────────────────────
R0     = 1.85                          # major radius [m]
i_axis = np.argmin(np.abs(R - R0))
B_axis = B[i_axis]                     # ~12.6 T
Te_axis = Te[i_axis]                   # ~22.8 keV

print(f"PRD on-axis values:  B = {B_axis:.2f} T,  Te = {Te_axis:.2f} keV")

# ── Scale factors for 8 T case ─────────────────────────────────────────────
B_target_8  = 8.0
B_target_12 = 12.2

scale_8  = B_target_8  / B_axis   # ~0.635
scale_12 = B_target_12 / B_axis   # ~0.968

B_8   = B  * scale_8
B_12  = B  * scale_12
Te_12 = Te * scale_12

print(f"8.0 T case:   B_axis = {B_8[i_axis]:.2f} T,  Te_axis = {Te_12[i_axis]:.2f} keV")
print(f"12.2 T case:  B_axis = {B_12[i_axis]:.2f} T,  Te_axis = {Te_12[i_axis]:.2f} keV")

# ── Optical depth calculation ──────────────────────────────────────────────
def optical_depths(B_prof, Te_prof):
    omega_ce = e * B_prof / me
    omega_pe = np.sqrt(ne * e**2 / (me * eps0))
    Y2       = (omega_pe / omega_ce)**2

    R_lam1   = R * omega_ce / (2 * np.pi * c)   # R / lambda_1
    R_lam2   = 2 * R_lam1                        # R / lambda_2

    rel      = Te_prof * keV_J / (me * c**2)     # Te/me*c^2 (dimensionless)

    tau1O    = (np.pi / 2) * Y2 * R_lam1 * rel

    xi       = (4 - 3*Y2) / (4 - Y2)**1.5
    tau2X    = (np.pi / 4) * Y2 * R_lam2 * rel * xi

    tau1O[tau1O < 0] = np.nan
    tau2X[tau2X < 0] = np.nan

    return tau1O, tau2X

tau1O_8,  tau2X_8  = optical_depths(B_8,  Te_12)
tau1O_12, tau2X_12 = optical_depths(B_12, Te_12)

# ── Plot ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family'    : 'serif',
    'font.size'      : 12,
    'axes.labelsize' : 14,
    'axes.titlesize' : 13,
    'legend.fontsize': 11,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'axes.linewidth' : 1.2,
    'lines.linewidth': 2.5,
})

C_O = '#1f77b4'   # blue  – O-mode
C_X = '#d62728'   # red   – X-mode

def panel(ax, tau1O, tau2X, B_str, Te_str, show_mag_axis=True):
    ax.plot(R, tau1O, color=C_O, lw=2.5,
            label=r'$\tau_1^{\,O}$')
    ax.plot(R, tau2X, color=C_X, lw=2.5, ls='--',
            label=r'$\tau_2^{\,X}$ ')
    ax.axhline(1.0, color='k', ls=':', lw=1.4, alpha=0.65,
               label=r'$\tau = 1$')
    ax.axvline(R0, color='0.55', ls=':', lw=1.2, alpha=0.8)

    ax.set_xlabel(r'Major Radius  $R$  [m]', fontsize=14)
    ax.set_ylabel(r'Optical Depth  $\tau$',  fontsize=14)
    ax.set_title(
        rf'$B_0 = {B_str}$ T,  $T_{{e0}} = {Te_str}$ keV',
        pad=7
    )
    ax.set_xlim(R.min() - 0.02, R.max() + 0.02)
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper left', framealpha=0.92, edgecolor='0.7')
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.tick_params(which='both', direction='in', top=True, right=True)

    if show_mag_axis:
        yhi = ax.get_ylim()[1]
        ax.text(R0 - 0.02, yhi * 0.96, 'mag.\naxis',
                fontsize=8.5, color='0.45', va='top', ha='right', linespacing=1.3)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
panel(axes[0], tau1O_8,  tau2X_8,
      f'{B_8[i_axis]:.1f}',  f'{Te_12[i_axis]:.1f}')
panel(axes[1], tau1O_12, tau2X_12,
      f'{B_12[i_axis]:.1f}', f'{Te_12[i_axis]:.1f}')

fig.suptitle(
    r'ECE Optical Depth — SPARC  '
    r'($\tau_1^O \approx \frac{\pi}{2}Y^2\frac{R}{\lambda}\frac{T_e}{m_e c^2}$,  '
    r'$\tau_2^X \approx \frac{\pi}{4}Y^2\frac{R}{\lambda}\frac{T_e}{m_e c^2}\,\xi$,  '
    r'$\xi = \frac{4-3Y^2}{(4-Y^2)^{3/2}}$)',
    fontsize=11, y=1.02
)

plt.tight_layout()
plt.savefig('sparc_optical_depth.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved sparc_optical_depth.png")
plt.show()

# ── Pedestal/edge zoom ────────────────────────────────────────────────────
R_ped_lo = 2.39  # adjust these bounds to taste
R_ped_hi = R.max() + 0.005
 
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5.5))
panel(axes2[0], tau1O_8,  tau2X_8,
      f'{B_8[i_axis]:.1f}',  f'{Te_12[i_axis]:.1f}', show_mag_axis=False)
panel(axes2[1], tau1O_12, tau2X_12,
      f'{B_12[i_axis]:.1f}', f'{Te_12[i_axis]:.1f}', show_mag_axis=False)
 
for ax in axes2:
    ax.set_xlim(R_ped_lo, R_ped_hi)
    mask = (R >= R_ped_lo) & (R <= R_ped_hi)
    yvals = []
    for line in ax.get_lines():
        yd = line.get_ydata()
        if len(yd) == len(R):
            valid = yd[mask]
            valid = valid[np.isfinite(valid)]
            if len(valid): yvals.extend(valid)
    if yvals:
        ax.set_ylim(0, max(yvals) * 1.1)
    ax.set_ylim(bottom=0)   # let ylim autoscale to zoomed region
    ax.relim()
    ax.autoscale_view()
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right', framealpha=0.92, edgecolor='0.7')
 
fig2.suptitle(
    r'ECE Optical Depth — SPARC (Pedestal/Edge Region)  '
    r'($\tau_1^O \approx \frac{\pi}{2}Y^2\frac{R}{\lambda}\frac{T_e}{m_e c^2}$,  '
    r'$\tau_2^X \approx \frac{\pi}{4}Y^2\frac{R}{\lambda}\frac{T_e}{m_e c^2}\,\xi$,  '
    r'$\xi = \frac{4-3Y^2}{(4-Y^2)^{3/2}}$)',
    fontsize=11, y=1.02
)
 
plt.tight_layout()
plt.savefig('sparc_optical_depth_pedestal.png', dpi=200, bbox_inches='tight', facecolor='white')
print("Saved sparc_optical_depth_pedestal.png")
plt.show()
 
# ── Summary table ──────────────────────────────────────────────────────────
print("\n  Optical depths at magnetic axis (R = 1.85 m):")
print("  ─────────────────────────────────────────────────")
print(f"  {'Case':<12}  {'tau_1^O':>10}  {'tau_2^X':>10}")
print("  ─────────────────────────────────────────────────")
for lab, t1, t2 in [('8.0 T',  tau1O_8,  tau2X_8),
                    ('12.2 T', tau1O_12, tau2X_12)]:
    print(f"  {lab:<12}  {t1[i_axis]:>10.2f}  {t2[i_axis]:>10.2f}")


