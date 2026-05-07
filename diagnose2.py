# Diagnostic test to check variance in randomly placed sensors
# Tested for 2, 4, 6, and 8 sensors

import random
import numpy as np
from EPANETRL import run_contamination_simulation, SensorPlacementEnv

INP_FILE          = "nettest2.inp"
K_VALUES          = [2, 4, 6, 8]     # sensor counts to test
PLACEMENTS_PER_K  = 3                 # different random placements per k
NUM_RUNS          = 8                 # evaluations of each placement (measures noise)
NUM_EVENTS        = 20                # contamination scenarios per evaluation

print("Loading network...")
env = SensorPlacementEnv(INP_FILE, k=4)
all_nodes = env.all_nodes
print(f"Network: {len(all_nodes)} junctions\n")

# Storage for summary plot data
summary = {}   # k -> list of result dicts

for k in K_VALUES:
    print("=" * 65)
    print(f"  k = {k} sensors")
    print("=" * 65)

    k_results = []

    for p_idx in range(PLACEMENTS_PER_K):
        placement = random.sample(all_nodes, k)
        print(f"\n  Placement {p_idx+1}: {placement}")
        print(f"  {'Run':<6} {'Fitness':>9} {'Det. Rate':>11} {'Avg Time (h)':>13}")
        print(f"  {'-'*42}")

        fitnesses = []
        rates     = []
        times_h   = []

        for run in range(NUM_RUNS):
            rate, avg_time, _ = run_contamination_simulation(
                INP_FILE, placement, all_nodes, num_events=NUM_EVENTS
            )
            fitness = rate / max(avg_time / 3600.0, 1e-6)
            fitnesses.append(fitness)
            rates.append(rate)
            times_h.append(avg_time / 3600.0)
            print(f"  {run+1:<6} {fitness:>9.4f} {rate:>10.0%}  {avg_time/3600:>12.2f}h")

        mean_f = np.mean(fitnesses)
        std_f  = np.std(fitnesses)
        cv     = (std_f / max(mean_f, 1e-6)) * 100

        print(f"\n  -- Placement {p_idx+1} summary --")
        print(f"     Fitness  mean={mean_f:.4f}  std={std_f:.4f}  CV={cv:.1f}%")
        print(f"     Det rate mean={np.mean(rates):.1%}  std={np.std(rates):.1%}")
        print(f"     Avg time mean={np.mean(times_h):.2f}h  std={np.std(times_h):.2f}h")

        noise_label = ("HIGH -- increase NUM_EVENTS"  if cv > 15 else
                       "MODERATE"                     if cv > 7  else
                       "LOW -- signal is stable")
        print(f"     Noise level: {noise_label}")

        k_results.append({
            "placement":    placement,
            "mean_fitness": mean_f,
            "std_fitness":  std_f,
            "mean_rate":    np.mean(rates),
            "mean_time_h":  np.mean(times_h),
            "cv":           cv,
        })

    # Per-k summary
    all_means = [r["mean_fitness"] for r in k_results]
    all_cvs   = [r["cv"]           for r in k_results]
    best      = max(k_results, key=lambda r: r["mean_fitness"])

    print(f"\n  -- k={k} overall summary --")
    print(f"     Fitness across {PLACEMENTS_PER_K} placements: "
          f"min={min(all_means):.4f}  max={max(all_means):.4f}  "
          f"spread={max(all_means)-min(all_means):.4f}")
    print(f"     Mean CV across placements: {np.mean(all_cvs):.1f}%")
    print(f"     Best placement: {best['placement']}")
    print(f"       -> fitness={best['mean_fitness']:.4f}  "
          f"rate={best['mean_rate']:.1%}  "
          f"time={best['mean_time_h']:.2f}h")

    summary[k] = k_results

# Cross-k comparison
print("\n" + "=" * 65)
print("  CROSS-k COMPARISON  (best placement at each k)")
print("=" * 65)
print(f"  {'k':>4} {'Best Fitness':>13} {'Det. Rate':>11} {'Avg Time (h)':>13} {'Noise CV':>10}")
print(f"  {'-'*55}")

best_per_k = {}
fitnesses_by_k = {}
for k in K_VALUES:
    best = max(summary[k], key=lambda r: r["mean_fitness"])
    best_per_k[k] = best
    fitnesses_by_k[k] = best["mean_fitness"]
    print(f"  {k:>4} {best['mean_fitness']:>13.4f} {best['mean_rate']:>10.1%} "
          f"{best['mean_time_h']:>12.2f}h {best['cv']:>9.1f}%")

# Interpretation
print("\n" + "=" * 65)
print("  INTERPRETATION")
print("=" * 65)

for i in range(1, len(K_VALUES)):
    delta = fitnesses_by_k[K_VALUES[i]] - fitnesses_by_k[K_VALUES[i-1]]
    print(f"  k={K_VALUES[i-1]} -> k={K_VALUES[i]}: fitness change = {delta:+.4f}")

avg_cv = np.mean([r["cv"] for k in K_VALUES for r in summary[k]])
print(f"\n  Average evaluation noise (CV): {avg_cv:.1f}%")

if avg_cv > 15:
    print("  >> Noise is HIGH. Fitness jumps during RL/GA training are largely")
    print("     evaluation noise, not real placement differences.")
    print("     Fix: increase NUM_EVENTS to 40-50 in sensor_placement_rl.py")
elif avg_cv > 7:
    print("  >> Noise is MODERATE. NUM_EVENTS=30-40 would improve stability.")
else:
    print("  >> Noise is LOW. Fitness variation reflects real placement quality.")

spread_at_k4 = (max(r["mean_fitness"] for r in summary[4]) -
                min(r["mean_fitness"] for r in summary[4]))
if spread_at_k4 < 0.05:
    print("\n  >> Placement spread at k=4 is SMALL -- most placements perform")
    print("     similarly. Either the network is well-connected or noise dominates.")
else:
    print(f"\n  >> Placement spread at k=4 is {spread_at_k4:.4f} -- there IS a real")
    print("     difference between good and bad placements. The RL/GA signal is real.")

# Optional plot
try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Sensor Placement Diagnostic", fontsize=13)

    # Plot 1: Best fitness vs k  (cost-protection tradeoff curve)
    best_fits = [fitnesses_by_k[k] for k in K_VALUES]
    axes[0].plot(K_VALUES, best_fits, marker='o', linewidth=2, color='steelblue')
    axes[0].set_xlabel("Number of Sensors (k)")
    axes[0].set_ylabel("Best Fitness Score")
    axes[0].set_title("Fitness vs Sensor Count\n(cost-protection tradeoff)")
    axes[0].set_xticks(K_VALUES)
    axes[0].grid(True)

    # Plot 2: Detection rate vs k
    best_rates = [best_per_k[k]["mean_rate"] for k in K_VALUES]
    axes[1].plot(K_VALUES, best_rates, marker='s', linewidth=2, color='green')
    axes[1].set_xlabel("Number of Sensors (k)")
    axes[1].set_ylabel("Detection Rate")
    axes[1].set_title("Detection Rate vs Sensor Count")
    axes[1].set_xticks(K_VALUES)
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    axes[1].grid(True)

    # Plot 3: Noise CV boxplot across placements at each k
    cv_data = [[r["cv"] for r in summary[k]] for k in K_VALUES]
    bp = axes[2].boxplot(cv_data, labels=[f"k={k}" for k in K_VALUES], patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('steelblue')
        patch.set_alpha(0.6)
    axes[2].axhline(15, color='red',    linestyle='--', linewidth=1, label='High noise (15%)')
    axes[2].axhline(7,  color='orange', linestyle='--', linewidth=1, label='Moderate (7%)')
    axes[2].set_ylabel("Coefficient of Variation (%)")
    axes[2].set_title("Evaluation Noise by k\n(lower = more stable fitness signal)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, axis='y')

    plt.tight_layout()
    plt.savefig("diagnostic_results.png", dpi=150)
    plt.show()
    print("\nPlot saved to diagnostic_results.png")

except ImportError:
    print("\nmatplotlib not available -- skipping plot.")