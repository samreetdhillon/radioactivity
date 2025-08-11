"""
Physics-packed live Monte Carlo: Branching decay A -> B -> C
- Live line plot vs theory
- Live dot (particle) visualization (subsample)
- Real-time activity, λ estimate and half-life estimate printed
- After-run: histograms of decay times and fitted lifetimes
"""

import numpy as np
import matplotlib.pyplot as plt
import time

# ---------------- PARAMETERS ----------------
N0_A = 2000            # total particles (also tracked individually)
lambda_A = 0.12        # A -> B (1/time)
lambda_B = 0.05        # B -> C (1/time)
dt = 0.05              # time step
t_max = 50.0           # total sim time
seed = 42              # RNG seed for reproducibility

# Dot view settings (visual only — we show a subsample for speed)
N_dot = 400            # number of dots to display (<= N0_A)
dot_seed = 123

# Threshold for fitting ln(N_A): only fit times where N_A > min_counts
min_counts_for_fit = 8

np.random.seed(seed)

# ---------------- TIME ARRAY ----------------
time_steps = int(np.round(t_max / dt))
times = np.linspace(0, t_max, time_steps + 1)

# ---------------- PER-PARTICLE STATE (for exact decay-time extraction) ----------------
# species: 0=A, 1=B, 2=C
species = np.zeros(N0_A, dtype=np.int8)

# Record times when particles leave a state:
A_decay_time = np.full(N0_A, np.nan)   # time when A->B happened (if any)
B_birth_time = np.full(N0_A, np.nan)   # equals A_decay_time (when particle becomes B)
B_decay_time = np.full(N0_A, np.nan)   # time when B->C happened (if any)

# ---------------- STORAGE FOR POPULATIONS ----------------
NA = np.zeros(len(times), dtype=int)
NB = np.zeros(len(times), dtype=int)
NC = np.zeros(len(times), dtype=int)
NA[0] = N0_A
NB[0] = 0
NC[0] = 0

# ---------------- THEORETICAL SOLUTIONS ----------------
theory_A = N0_A * np.exp(-lambda_A * times)
if lambda_A != lambda_B:
    theory_B = N0_A * (lambda_A / (lambda_B - lambda_A)) * (np.exp(-lambda_A * times) - np.exp(-lambda_B * times))
else:
    theory_B = N0_A * lambda_A * times * np.exp(-lambda_A * times)
theory_C = N0_A - theory_A - theory_B

# ---------------- DOT POSITIONS ----------------
rng = np.random.RandomState(dot_seed)
dot_pos = rng.rand(N_dot, 2)  # uniform positions in [0,1]^2
# Map dots to a random subset of particle indices (visual only)
dot_particle_idx = rng.choice(N0_A, size=N_dot, replace=False)

# ---------------- PLOTTING SETUP ----------------
plt.ion()
fig = plt.figure(figsize=(11, 6))
ax_line = fig.add_subplot(1, 2, 1)
ax_dot = fig.add_subplot(1, 2, 2)

# Line plot setup
ax_line.set_xlim(0, t_max)
ax_line.set_ylim(0, N0_A * 1.02)
ax_line.set_xlabel("Time")
ax_line.set_ylabel("Number of particles")
ax_line.set_title("Branching decay A → B → C: MC (live) vs Theory")
ax_line.grid(True)
# MC lines (updated live)
mc_A_line, = ax_line.plot([], [], 'r-', lw=2, label='A (MC)')
mc_B_line, = ax_line.plot([], [], 'g-', lw=2, label='B (MC)')
mc_C_line, = ax_line.plot([], [], 'b-', lw=2, label='C (MC)')
# Theory dashed lines (static)
ax_line.plot(times, theory_A, 'r--', lw=1.5, label='A (theory)')
ax_line.plot(times, theory_B, 'g--', lw=1.5, label='B (theory)')
ax_line.plot(times, theory_C, 'b--', lw=1.5, label='C (theory)')
ax_line.legend(loc='upper right')

# Dot plot setup
ax_dot.set_title("Particle view (subsample)")
ax_dot.set_xlim(0, 1)
ax_dot.set_ylim(0, 1)
ax_dot.axis('off')
# initial colors: all A -> red
dot_colors = np.array(['red'] * N_dot)
dot_scatter = ax_dot.scatter(dot_pos[:, 0], dot_pos[:, 1], c=dot_colors, s=16, edgecolors='k', linewidths=0.2)

plt.tight_layout()

# ---------------- RUN SIMULATION ----------------
start_time_wall = time.time()
last_print = start_time_wall
est_lambda = np.nan
est_half_life = np.nan

for i in range(1, len(times)):
    t = times[i]

    # probabilities for this dt
    pA = lambda_A * dt
    pB = lambda_B * dt
    pA = min(max(pA, 0.0), 1.0)
    pB = min(max(pB, 0.0), 1.0)

    # how many A -> B this step (binomial from current NA)
    nA_current = np.sum(species == 0)
    nB_current = np.sum(species == 1)
    decA = np.random.binomial(nA_current, pA) if nA_current > 0 else 0
    decB = np.random.binomial(nB_current, pB) if nB_current > 0 else 0

    # pick which particles decay (random selection among alive ones)
    if decA > 0:
        idxA = np.where(species == 0)[0]
        chosenA = np.random.choice(idxA, size=decA, replace=False)
        species[chosenA] = 1
        A_decay_time[chosenA] = t
        B_birth_time[chosenA] = t

    if decB > 0:
        idxB = np.where(species == 1)[0]
        chosenB = np.random.choice(idxB, size=decB, replace=False)
        species[chosenB] = 2
        B_decay_time[chosenB] = t

    # update population arrays
    NA[i] = np.sum(species == 0)
    NB[i] = np.sum(species == 1)
    NC[i] = np.sum(species == 2)

    # compute Activity (decays per unit time) = (decA + decB)/dt
    activity = (decA + decB) / dt

    # estimate lambda from current NA by fitting ln(NA) vs t (simple linear fit on available points)
    valid_idx = np.where(NA[:i+1] > min_counts_for_fit)[0]
    if valid_idx.size >= 2:
        # perform linear fit: ln(NA) = ln(N0) - lambda * t  => slope = -lambda
        x_fit = times[valid_idx]
        y_fit = np.log(NA[valid_idx])
        slope, intercept = np.polyfit(x_fit, y_fit, 1)
        est_lambda = -slope
        est_half_life = np.log(2) / est_lambda if est_lambda > 0 else np.nan
    else:
        est_lambda = np.nan
        est_half_life = np.nan

    # update plots
    mc_A_line.set_data(times[:i+1], NA[:i+1])
    mc_B_line.set_data(times[:i+1], NB[:i+1])
    mc_C_line.set_data(times[:i+1], NC[:i+1])

    # update dot colors for the subsample
    # map particle species -> color for the N_dot subsample
    subspecies = species[dot_particle_idx]  # species for displayed particles
    # color mapping
    colmap = np.array(['red', 'green', 'blue'])
    dot_colors = colmap[subspecies]
    dot_scatter.set_color(dot_colors)

    # redraw artistically
    fig.canvas.draw()
    fig.canvas.flush_events()

    # occasionally (every 0.5 s) print compact status to console
    now_wall = time.time()
    if now_wall - last_print >= 0.5 or i == len(times)-1:
        print(f"t={t:.2f} | NA={NA[i]:4d} NB={NB[i]:4d} NC={NC[i]:4d} | activity={activity:.1f}/unit_time | "
              f"λ_est={np.nan if np.isnan(est_lambda) else est_lambda:.4f} | T1/2_est={np.nan if np.isnan(est_half_life) else est_half_life:.3f}")
        last_print = now_wall

    # small pause so animation is watchable
    time.sleep(0.005)

# done simulation
plt.ioff()
print(f"\nSimulation finished in {time.time() - start_time_wall:.2f} s.")
plt.show()

# ---------------- POST-SIMULATION: ANALYSIS ----------------
# 1) Final counts
print("\nFinal counts:")
print(f"A: {NA[-1]}, B: {NB[-1]}, C: {NC[-1]}")

# 2) Time when B reached max
t_Bmax = times[np.argmax(NB)]
print(f"Time of B max: {t_Bmax:.3f}")

# 3) Extract decay time distributions
# A decay times are in A_decay_time (NaN if never decayed within sim)
A_times = A_decay_time[~np.isnan(A_decay_time)]
# B lifetimes: time between B birth and B decay (for those that decayed B->C)
B_lifetimes = B_decay_time[~np.isnan(B_decay_time)] - B_birth_time[~np.isnan(B_decay_time)]

print(f"Recorded A decays: {A_times.size}  |  Recorded B->C decays: {B_lifetimes.size}")

# 4) Fit exponential to A decay times (MLE for exponential: lambda_hat = 1 / mean(lifetimes))
if A_times.size > 0:
    # note: these are absolute decay times; the exponential lifetime (from birth at t=0) has pdf ~ exp(-λ t)
    A_mean_time = np.mean(A_times)
    lambda_hat_A = 1.0 / A_mean_time
    T_half_hat_A = np.log(2) / lambda_hat_A
    print(f"A: mean decay time = {A_mean_time:.4f} -> λ_hat = {lambda_hat_A:.4f}  T1/2_hat = {T_half_hat_A:.4f}")
else:
    print("No A decay times recorded.")

# 5) Fit exponential to B lifetimes (time spent as B until B->C)
if B_lifetimes.size > 0:
    mean_B_lt = np.mean(B_lifetimes)
    lambda_hat_B = 1.0 / mean_B_lt
    T_half_hat_B = np.log(2) / lambda_hat_B
    print(f"B lifetimes: mean = {mean_B_lt:.4f} -> λ_hat_B = {lambda_hat_B:.4f}  T1/2_hat_B = {T_half_hat_B:.4f}")
else:
    print("No B lifetimes recorded.")

# 6) Plot histograms + fitted exponentials for A decay times and B lifetimes
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
if A_times.size > 0:
    plt.hist(A_times, bins=40, density=True, alpha=0.6, color='r', label='A decay times')
    xs = np.linspace(0, np.nanmax(A_times)*1.05, 200)
    lambda_plot = lambda_hat_A if A_times.size>0 else lambda_A
    plt.plot(xs, lambda_plot * np.exp(-lambda_plot * xs), 'k--', label=f'exp fit λ={lambda_plot:.3f}')
    plt.xlabel('decay time (A -> B)')
    plt.ylabel('pdf (normalized)')
    plt.legend()
else:
    plt.text(0.5, 0.5, 'no A decay times', ha='center')

plt.subplot(1, 2, 2)
if B_lifetimes.size > 0:
    plt.hist(B_lifetimes, bins=40, density=True, alpha=0.6, color='g', label='B lifetimes')
    xs = np.linspace(0, np.nanmax(B_lifetimes)*1.05, 200)
    lambda_plot_B = lambda_hat_B if B_lifetimes.size>0 else lambda_B
    plt.plot(xs, lambda_plot_B * np.exp(-lambda_plot_B * xs), 'k--', label=f'exp fit λ_B={lambda_plot_B:.3f}')
    plt.xlabel('lifetime as B (time between B birth and B->C)')
    plt.ylabel('pdf (normalized)')
    plt.legend()
else:
    plt.text(0.5, 0.5, 'no B lifetimes')

plt.suptitle('Decay-time histograms and exponential fits')
plt.show()

# The arrays NA, NB, NC, times, A_times, B_lifetimes are all available for saving/analysis.
