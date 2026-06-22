#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import e, m_e, epsilon_0, pi
from scipy.interpolate import make_splrep
import h5py

# %% Publication-style matplotlib defaults
# Applied once at the top so every figure in this script is consistent.

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.titlesize': 16,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'axes.linewidth': 1.0,
    'lines.linewidth': 2.0,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Standard legend labels for the four characteristic frequencies, used by
# every plot in this script so the legend wording matches across figures.
FREQ_LABELS = {
    'electron_plasma':     r'$f_{pe}$ (electron plasma)',
    'o_mode_1st_harmonic': r'$f_{ce}$ (1st-harmonic O-mode)',
    'x_mode_2nd_harmonic': r'$2 f_{ce}$ (2nd-harmonic X-mode)',
    'right_hand_wave':     r'$f_R$ (R-cutoff)',
}

# %%

filename = 'SPARC_profile_data2.h5' #your file name

# Open the file
with h5py.File(filename, 'r') as f:
    B = f['B'][()]
    Te = f['Te'][()]
    R = f['R'][()]
    ne = f['ne'][()]

# T_e in units of keV, n_e in units of 10^19 m^-3

B8T = B-4
B115T = B-0.7
B11T = B-1.2

# %%

def Hmode_square_wave_ne(R, ne_original, sp1, sp2,
                         low_value=0.14, high_value=1):

    ne_square = np.copy(ne_original)

    # Create three regions
    mask_low_left = R < sp1           # Left side: low
    mask_high_middle = (R >= sp1) & (R < sp2)  # Middle: high
    mask_low_right = R >= sp2         # Right side: low

    # Apply the values to each region
    ne_square[mask_low_left] = low_value * np.max(ne_original)
    ne_square[mask_high_middle] = high_value * np.max(ne_original)
    ne_square[mask_low_right] = low_value * np.max(ne_original)

    return ne_square

ne_square = Hmode_square_wave_ne(R, ne, sp1=1.30354, sp2=2.40684)

# %%

def Lmode_parabolic_ne(R, ne_original, p1_idx=None, p2_idx=None, p3_idx=None):

    # Extract the three points
    x1, y1 = R[p1_idx], ne_original[p1_idx]
    x2, y2 = R[p2_idx], ne_original[p2_idx]
    x3, y3 = R[p3_idx], ne_original[p3_idx]


    # Solve for parabola coefficients: y = ax² + bx + c
    # Set up system of equations in matrix form
    A = np.array([
        [x1**2, x1, 1],
        [x2**2, x2, 1],
        [x3**2, x3, 1]
    ])
    b = np.array([y1, y2, y3])

    # Solve for coefficients [a, b, c]
    coeffs = np.linalg.solve(A, b)
    a, b, c = coeffs

    # Generate parabolic profile for all R values
    ne_parabolic = a * R**2 + b * R + c

    return ne_parabolic

ne_parabolic = Lmode_parabolic_ne(R, ne, p1_idx=2, p2_idx=111, p3_idx=221)

# %%

def create_profiles(R, n_e, B):

    # Electron plasma frequency
    omega_pe = np.sqrt(n_e*10**19 * e**2 / (epsilon_0 * m_e))  # rad/s
    f_pe = omega_pe / (2 * pi) / 1e9  # Convert to GHz

    # Electron cyclotron frequency
    omega_ce = e * B / m_e  # rad/s
    f_ce = omega_ce / (2 * pi) / 1e9  # Convert to GHz

    # 1st harmonic O-mode electron cyclotron frequency
    # For O-mode, it's simply the electron cyclotron frequency
    f_o_mode = f_ce  # GHz

    # 2nd harmonic X-mode electron cyclotron frequency
    # For 2nd harmonic X-mode, it's 2 times the electron cyclotron frequency
    f_x_mode_2nd = 2 * f_ce  # GHz

    # Right hand polarized wave cutoff frequency
    # R-cutoff: f_R = 0.5*f_ce + sqrt((0.5*f_ce)^2 + f_pe^2)
    f_r_cutoff = 0.5 * f_ce + np.sqrt((0.5 * f_ce)**2 + f_pe**2)  # GHz


    return {
        'electron_plasma': f_pe,
        'o_mode_1st_harmonic': f_o_mode,
        'x_mode_2nd_harmonic': f_x_mode_2nd,
        'right_hand_wave': f_r_cutoff
    }
# %%
def cutoff_ne_1st_omode(R, ne_base, B, start_multiplier=2.8, max_multiplier=3, step=0.001, tolerance=0.5):
    x = start_multiplier

    while x <= max_multiplier:
        ne_current = x * ne_base
        current_profiles = create_profiles(R, ne_current, B)

        intersections = []
        for i in range(len(R)):
            if abs(current_profiles['electron_plasma'][i] - current_profiles['o_mode_1st_harmonic'][i]) <= tolerance:
                intersections.append((R[i], current_profiles['electron_plasma'][i], ne_current[i]*10**19))

        print(f"ne multiplier = {x:.3f}: Found {len(intersections)} intersection(s)")

        if intersections:
            print("  Intersections at:")
            for r_pos, freq, den in intersections:
                print(f"    R = {r_pos:.3f} m, frequency = {freq:.3f} GHz, n_e = {den:.3e} m^-3")
            return x, intersections

        x += step

    print(f"No intersections found up to ne multiplier = {max_multiplier}")
    return None, []


intersection_multiplier, intersection_points = cutoff_ne_1st_omode(R, ne, B)

if intersection_multiplier:
    print(f"\nFirst intersection found at ne multiplier = {intersection_multiplier:.3f}")

    x = intersection_multiplier
    ne_omode_cutoff = x * ne
    profiles = create_profiles(R, ne_omode_cutoff, B)
else:
    print("No intersections found in the searched range")

# %%
def cutoff_ne_2nd_xmode(R, ne_base, B, start_multiplier=5.61, max_multiplier=6, step=0.001, tolerance=0.5):
    x = start_multiplier

    while x <= max_multiplier:
        ne_current = x * ne_base
        current_profiles = create_profiles(R, ne_current, B)

        intersections = []
        for i in range(len(R)):
            if abs(current_profiles['right_hand_wave'][i] - current_profiles['x_mode_2nd_harmonic'][i]) <= tolerance:
                intersections.append((R[i], current_profiles['right_hand_wave'][i], ne_current[i]*10**19))

        print(f"ne multiplier = {x:.3f}: Found {len(intersections)} intersection(s)")

        if intersections:
            print(' Intersections at:')
            for r_pos, freq, den in intersections:
                print(f"    R = {r_pos:.3f} m, frequency = {freq:.3f} GHz, n_e = {den:.3e} m^-3")
            return x, intersections

        x += step

    print(f"No intersections found up to ne multiplier = {max_multiplier}")
    return None, []


intersection_multiplier, intersection_points = cutoff_ne_2nd_xmode(R, ne, B)

if intersection_multiplier:
    print(f"\nFirst intersection found at ne multiplier = {intersection_multiplier:.3f}")

    x = intersection_multiplier
    ne_xmode_cutoff = x * ne
    profiles = create_profiles(R, ne_xmode_cutoff, B)
else:
    print("No intersections found in the searched range")

# %%
# SET UP PLOT PARAMETERS. COMMENT T_E, R_NORM FOR SIMULATED.

def plot_profiles(R, frequencies):
    fig, ax = plt.subplots(figsize=(10, 7))

    for name, freq in frequencies.items():
        ax.plot(R, freq, label=FREQ_LABELS[name])

    ax.set_xlabel(r'$R$ [m]')
    ax.set_ylabel('Frequency [GHz]')
    ax.set_title('Electron cyclotron and plasma frequencies in fusion plasma')
    ax.legend(frameon=True, framealpha=0.9)
    # ax.set_xlim(1.9, 2.1)
    plt.tight_layout()

    return fig
# %%

def main():
    density_profile = ne  # Options: ne, ne_square, ne_parabolic
    magnetic_field = B8T         # Options: B, B8T, B115T, B11T

    # Create plasma profiles with selected configuration
    profiles = create_profiles(R, density_profile, magnetic_field)

    fig, axs = plt.subplots(2, 2, figsize=(16, 12))

    # Plot magnetic field
    axs[0,0].plot(R, magnetic_field)
    axs[0,0].set_title('Magnetic field')
    axs[0,0].set_xlabel(r'$R$ [m]')
    axs[0,0].set_ylabel(r'$B$ [T]')

    # Plot electron density
    axs[0,1].plot(R, density_profile)
    axs[0,1].set_title('Electron density')
    axs[0,1].set_xlabel(r'$R$ [m]')
    axs[0,1].set_ylabel(r'$n_e$ [$10^{19}\,\mathrm{m}^{-3}$]')

    # Plot electron temperature
    axs[1,0].plot(R, Te)
    axs[1,0].set_title('Electron temperature')
    axs[1,0].set_xlabel(r'$R$ [m]')
    axs[1,0].set_ylabel(r'$T_e$ [keV]')

    # Plot frequency profiles
    for name, freq in profiles.items():
        axs[1,1].plot(R, freq, label=FREQ_LABELS[name])

    axs[1,1].set_title('Electron cyclotron emission and cutoffs')
    axs[1,1].set_xlabel(r'$R$ [m]')
    axs[1,1].set_ylabel('Frequency [GHz]')
    axs[1,1].legend(frameon=True, framealpha=0.9, fontsize=10)


    density_name = 'Original' if np.array_equal(density_profile, ne) else \
                  'Square' if np.array_equal(density_profile, ne_square) else 'Parabolic'
    if np.array_equal(magnetic_field, B):
        field_name = '12T'
    elif np.array_equal(magnetic_field, B8T):
        field_name = '8T'
    elif np.array_equal(magnetic_field, B115T):
        field_name = '11.5T'
    elif np.array_equal(magnetic_field, B11T):
        field_name = '11T'
    else:
        field_name = 'unknown'
    fig.suptitle(f'Plasma profiles: {density_name} density, {field_name} field')

    plt.tight_layout()
    plt.show()

    print(f"\nFrequency ranges for {density_name} density profile at {field_name}:")
    print("-" * 60)
    for name, freq in profiles.items():
        print(f"{name.replace('_', ' ').title():<25}: {freq.min():6.2f} - {freq.max():6.2f} GHz")

if __name__ == "__main__":
    main()

# %%
def plot_points_on_axis(ax, R, profiles, r_positions, curve_name='o_mode_1st_harmonic'):

    for r_pos in r_positions:
        idx = np.argmin(np.abs(R - r_pos))
        r_actual = R[idx]
        freq_value = profiles[curve_name][idx]

        # ax.scatter(r_actual, freq_value, color='black', s=25, zorder=5)

        # ax.annotate(f'{freq_value:.1f} GHz',
        #            xy=(r_actual, freq_value),
        #            xytext=(-30, 15), textcoords='offset points',
        #            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

def plot_profile_on_axis(ax, R, profiles, title):
    for name, freq in profiles.items():
        ax.plot(R, freq, label=FREQ_LABELS[name])

    ax.set_title(title)
    ax.set_xlabel(r'$R$ [m]')
    ax.set_ylabel('Frequency [GHz]')
    ax.axhspan(245, 345, alpha=0.1, color='grey', label='Radiometer band (245–345 GHz)')
    ax.legend(frameon=True, framealpha=0.9, fontsize=9)

def main_all_points():
    profiles_data = {
        (0, 0): {'profiles': create_profiles(R, ne, B), 'title': '"peaked H-mode" 12.2T'},
        (0, 1): {'profiles': create_profiles(R, ne_square, B), 'title': 'square "H-mode" 12.2T'},
        (0, 2): {'profiles': create_profiles(R, ne_parabolic, B), 'title': 'parabolic "L-mode" 12.2T'},
        (1, 0): {'profiles': create_profiles(R, ne, B8T), 'title': '"peaked H-mode" 8T'},
        (1, 1): {'profiles': create_profiles(R, ne_square, B8T), 'title': 'square "H-mode" 8T'},
        (1, 2): {'profiles': create_profiles(R, ne_parabolic, B8T), 'title': 'parabolic "L-mode" 8T'}
    }

    r_positions = [1.9, 2.1, 2.39]
    fig, axs = plt.subplots(2, 3, figsize=(22, 12))

    for (row, col), data in profiles_data.items():
        plot_profile_on_axis(axs[row, col], R, data['profiles'], data['title'])


        if row == 0:
            plot_points_on_axis(axs[row, col], R, data['profiles'], r_positions, 'o_mode_1st_harmonic')

        if row == 1:
            plot_points_on_axis(axs[row, col], R, data['profiles'], r_positions, 'x_mode_2nd_harmonic')
            plot_points_on_axis(axs[row, col], R, data['profiles'], r_positions, 'o_mode_1st_harmonic')

    fig.suptitle('SPARC ECE frequencies vs. radius for six density/field combinations')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main_all_points()


# %%
def plot_profile_on_axis(ax, R, profiles, title):
    for name, freq in profiles.items():
        ax.plot(R, freq, label=FREQ_LABELS[name])
    ax.set_title(title)
    ax.set_xlabel(r'$R$ [m]')
    ax.set_ylabel('Frequency [GHz]')
    ax.axhspan(245, 345, alpha=0.1, color='grey', label='Radiometer band (245–345 GHz)')
    ax.legend(frameon=True, framealpha=0.9, fontsize=9)
def main_single_point():
    profiles = create_profiles(R, ne, B)
    title = '"peaked H-mode" 12.2T'
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_profile_on_axis(ax, R, profiles, title)
    fig.suptitle('SPARC ECE frequencies vs. radius')
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    main_single_point()

# %%
def plot_profile_on_axis(ax, R, profiles, title):
    for name, freq in profiles.items():
        ax.plot(R, freq, label=FREQ_LABELS[name])
    ax.set_title(title)
    ax.set_xlabel(r'$R$ [m]')
    ax.set_ylabel('Frequency [GHz]')
    ax.axhspan(245, 345, alpha=0.1, color='grey', label='Radiometer band (245–345 GHz)')
    ax.legend(frameon=True, framealpha=0.9, fontsize=9)
def main_two_points():
    profiles_data = {
        0: {'profiles': create_profiles(R, ne, B), 'title': '"peaked H-mode" 12.2T'},
        1: {'profiles': create_profiles(R, ne, B8T), 'title': '"peaked H-mode" 8T'}
    }
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for col, data in profiles_data.items():
        plot_profile_on_axis(axs[col], R, data['profiles'], data['title'])
    fig.suptitle('SPARC ECE frequencies vs. radius')
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    main_two_points()
# %%

R_arr, Te_arr = np.array(R), np.array(Te)
mask = np.ones(len(R_arr), dtype=bool)
mask[112] = False  # Remove second occurrence of duplicate at position 112
R_clean, Te_clean = R_arr[mask], Te_arr[mask]
f = make_splrep(R_clean, Te_clean, s=0)

# Generate 16 points as separate arrays
R_16 = np.linspace(1.9, 2.419, 16)
Te_16 = f(R_16)
R_17 = np.linspace(1.8654, 2.419, 17)
Te_17 = f(R_17)
R_p1 = [1.8999, 1.9346, 1.9692, 2.0038, 2.0384, 2.073, 2.1076, 2.1422, 2.1768, 2.2114, 2.246, 2.2806, 2.3152, 2.3498, 2.3844, 2.4017, 2.419]
Te_p1 = f(R_p1)
R_p2 = [1.8999, 1.9346, 1.9692, 2.0038, 2.0384, 2.073, 2.1076, 2.1422, 2.1768, 2.2114, 2.246, 2.2806, 2.3152, 2.3498, 2.3844, 2.4017, 2.41035, 2.419]
Te_p2 = f(R_p2)
R_p4 = [1.8999, 1.9346, 1.9692, 2.0038, 2.0384, 2.073, 2.1076, 2.1422, 2.1768, 2.2114, 2.246, 2.2806, 2.3152, 2.3498, 2.3844, 2.4017, 2.4060, 2.41035, 2.4147, 2.419]
Te_p4 = f(R_p4)

R_122PDR = np.concatenate([[1.7616, 1.7962, 1.8308, 1.8654], R_16])
Te_122PDR = np.concatenate([[f(1.7616), f(1.7962), f(1.8308), f(1.8654)], Te_16])

true_spline_x = np.linspace(min(R), max(R), 400)
true_spline_y = f(np.linspace(min(R), max(R), 400))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(true_spline_x, true_spline_y, 'b-', lw=1.5, label='Reference spline')
ax.plot(R_122PDR, Te_122PDR, 'ro', ms=5, label='PDR sample points')
ax.set_xlabel(r'$R$ [m]')
ax.set_ylabel(r'$T_e$ [keV]')
ax.set_title(r'Sampling locations on the $T_e$ profile')
ax.set_xlim(1.75, 2.6)
ax.legend(frameon=True, framealpha=0.9)
plt.tight_layout()
plt.show()

print("R_16:", R_16)
print("Te_16:", Te_16)

# %%


# Simulate some data with noise
np.random.seed(42)
x = R_p4
true_x = x
true_y = Te_p4
noise_stdx = 0.0005
noise_std = 5
# y_noisy = true_y + np.random.normal(0, noise_std, len(x))

n_monte_carlo = 1000
fitted_splines = []

for _ in range(n_monte_carlo):
    # Add random noise to the noisy data in each iteration
    # This simulates repeated measurements or uncertainty in the true y values
    current_y = true_y + np.random.normal(0, noise_std, len(x))
    current_x = true_x + np.random.normal(0, noise_stdx, len(x))
    # Sort by x so make_splrep gets a strictly increasing abscissa even on
    # unlucky noise draws that would otherwise swap neighboring points.
    sort_idx = np.argsort(current_x)
    current_x = np.asarray(current_x)[sort_idx]
    current_y = np.asarray(current_y)[sort_idx]
    # Fit a cubic spline
    #spline = make_splrep(true_x, current_y)
    #spline = make_splrep(current_x, true_y)
    spline = make_splrep(current_x, current_y)
    # spline = make_splrep(true_x, true_y)
    fitted_splines.append(spline)

# Analyze the results
x_plot = R_p4
y_predictions = np.array([s(x_plot) for s in fitted_splines])

mean_spline = np.mean(y_predictions, axis=0)
lower_bound = np.percentile(y_predictions, 2.5, axis=0)
upper_bound = np.percentile(y_predictions, 97.5, axis=0)

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(1.85, 2.45)
# ax.set_ylim(0, 6)
# ax.scatter(x, current_y, label='Noisy data')
# ax.scatter(current_x, true_y, label='Noisy data')
ax.scatter(x, true_y, label='Measurement locations', color='k', zorder=5)
ax.plot(x_plot, mean_spline, color='red', label='Mean spline')
ax.fill_between(x_plot, lower_bound, upper_bound, color='red', alpha=0.2,
                label='95% confidence interval')
ax.plot(true_spline_x, true_spline_y, color='green', linestyle='--',
        label=r'Underlying $T_e(R)$')
ax.set_xlabel(r'$R$ [m]')
ax.set_ylabel(r'$T_e$ [keV]')
ax.set_title(f'Spline fit with Monte Carlo uncertainty ($n={{{n_monte_carlo}}}$)')
ax.legend(frameon=True, framealpha=0.9)
plt.tight_layout()
plt.show()
