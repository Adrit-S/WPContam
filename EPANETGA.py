import wntr
import numpy as np
import random
import time
import warnings

warnings.filterwarnings("ignore")


# Contamination Sim

def simulate_contamination(inp_file, sensor_nodes, all_nodes,
                           num_events=10, sim_duration=24 * 3600):

    detected_count = 0
    detection_times = []
    sim_count = 0
    sim_start_wall = time.time()

    INJECT_STRENGTH  = 100.0    # mg/min
    INJECT_END       = 2 * 3600 # inject for first 2 hours
    DETECT_THRESHOLD = 0.001    # mg/L

    for event_i in range(num_events):
        source_node = random.choice(all_nodes)

        wn = wntr.network.WaterNetworkModel(inp_file)
        wn.options.time.duration     = sim_duration
        wn.options.quality.parameter = 'CHEMICAL'

        # Build injection pattern
        pstep        = wn.options.time.pattern_timestep
        n_steps      = int(sim_duration / pstep) + 2
        inject_steps = int(INJECT_END / pstep)
        multipliers  = [1.0] * inject_steps + [0.0] * (n_steps - inject_steps)

        pat_name = f'src_pat_{event_i}'
        wn.add_pattern(pat_name, multipliers)
        wn.add_source(f'src_{event_i}', source_node, 'MASS', INJECT_STRENGTH, pat_name)

        sim = wntr.sim.EpanetSimulator(wn)
        try:
            results = sim.run_sim()
            sim_count += 1
        except Exception as e:
            print(f"  [Sim error] node={source_node}: {e}")
            detection_times.append(sim_duration)
            continue

        quality       = results.node['quality']
        valid_sensors = [s for s in sensor_nodes if s in quality.columns]

        detected       = False
        detection_time = sim_duration

        for t in quality.index:
            if t == 0:
                continue
            if (quality.loc[t, valid_sensors] > DETECT_THRESHOLD).any():
                detection_time = t
                detected       = True
                break

        detection_times.append(detection_time)
        if detected:
            detected_count += 1

    wall_elapsed       = time.time() - sim_start_wall
    detection_rate     = detected_count / num_events
    avg_detection_time = float(np.mean(detection_times))
    sims_per_second    = sim_count / max(wall_elapsed, 1e-6)
    return detection_rate, avg_detection_time, sims_per_second


# Fitness

def fitness(inp_file, sensor_nodes, all_nodes, num_events=10, sim_duration=24 * 3600):
    detection_rate, avg_time, sims_per_sec = simulate_contamination(
        inp_file, sensor_nodes, all_nodes,
        num_events=num_events, sim_duration=sim_duration
    )
    if avg_time <= 0:
        avg_time = 1.0
    score = detection_rate / max(avg_time / 3600.0, 1e-6)
    return score, detection_rate, avg_time, sims_per_sec


# Genetic Algorithm

class GeneticAlgorithm:
    def __init__(self, inp_file, k, population_size=20, generations=30,
                 mutation_rate=0.15, num_events=25, sim_duration=24 * 3600):
        self.inp_file        = inp_file
        self.k               = k
        self.population_size = population_size
        self.generations     = generations
        self.mutation_rate   = mutation_rate
        self.num_events      = num_events
        self.sim_duration    = sim_duration

        wn = wntr.network.WaterNetworkModel(inp_file)
        self.nodes = list(wn.junction_name_list)
        print(f"Network loaded : {len(self.nodes)} junctions")
        print(f"Sensor budget  : {k}")
        print(f"Pop={population_size}  Gen={generations}  Events/eval={num_events}\n")

        if k >= len(self.nodes):
            raise ValueError(f"k={k} must be less than number of junctions ({len(self.nodes)})")

    def initialize_population(self):
        return [random.sample(self.nodes, self.k)
                for _ in range(self.population_size)]

    def select(self, population, fitnesses):
        selected = []
        for _ in range(len(population)):
            i, j   = random.sample(range(len(population)), 2)
            winner = population[i] if fitnesses[i] > fitnesses[j] else population[j]
            selected.append(list(winner))
        return selected

    def crossover(self, p1, p2):
        cut   = self.k // 2
        child = list(dict.fromkeys(p1[:cut] + p2[cut:]))
        pool  = [n for n in self.nodes if n not in child]
        random.shuffle(pool)
        while len(child) < self.k:
            child.append(pool.pop())
        return child[:self.k]

    def mutate(self, individual):
        individual = list(individual)
        for idx in range(self.k):
            if random.random() < self.mutation_rate:
                pool = [n for n in self.nodes if n not in individual]
                if pool:
                    individual[idx] = random.choice(pool)
        return individual

    def run(self):
        population         = self.initialize_population()
        best_overall       = None
        best_score_overall = -1.0
        history            = []  # all-time best per generation
        gen_history        = []  # per-generation best (raw)

        for gen in range(self.generations):
            eval_results = [
                fitness(self.inp_file, ind, self.nodes,
                        num_events=self.num_events,
                        sim_duration=self.sim_duration)
                for ind in population
            ]
            fitnesses  = [r[0] for r in eval_results]
            det_rates  = [r[1] for r in eval_results]
            det_times  = [r[2] for r in eval_results]
            sims_per_s = [r[3] for r in eval_results]

            best_idx   = int(np.argmax(fitnesses))
            best_score = fitnesses[best_idx]

            if best_score > best_score_overall:
                best_score_overall = best_score
                best_overall       = list(population[best_idx])

            history.append(best_score_overall)
            gen_history.append(best_score)

            print(f"Gen {gen+1:>3}/{self.generations} | "
                  f"Gen best: {best_score:.4f} | "
                  f"All-time best: {best_score_overall:.4f} | "
                  f"Detection: {det_rates[best_idx]:.0%} | "
                  f"Avg time: {det_times[best_idx]/3600:.2f}h | "
                  f"Sims/s: {sims_per_s[best_idx]:.2f} | "
                  f"Sensors: {best_overall}")

            selected        = self.select(population, fitnesses)
            next_population = []
            for i in range(0, len(selected), 2):
                p1 = selected[i]
                p2 = selected[(i + 1) % len(selected)]
                next_population.append(self.mutate(self.crossover(p1, p2)))
                next_population.append(self.mutate(self.crossover(p2, p1)))

            next_population[0] = list(population[best_idx])  # elitism
            population = next_population[:self.population_size]

        return best_overall, best_score_overall, history, gen_history


# Evaluate

def evaluate(inp_file, best_solution, all_nodes, k, sim_duration=24 * 3600):
    print("Running detailed contamination simulation (50 events)...")
    sim_start = time.time()
    rate, avg_time, sims_per_sec = simulate_contamination(
        inp_file, best_solution, all_nodes,
        num_events=50, sim_duration=sim_duration
    )
    sim_elapsed = time.time() - sim_start

    print("Running baseline (random placement, 50 events)...")
    random_sensors = random.sample(all_nodes, k)
    base_rate, base_time, base_sps = simulate_contamination(
        inp_file, random_sensors, all_nodes,
        num_events=50, sim_duration=sim_duration
    )

    print("\n" + "=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)
    print(f"  {'Metric':<35} {'GA Best':>12}  {'Random':>10}")
    print(f"  {'-'*57}")
    print(f"  {'Detection rate':<35} {rate:>11.1%}  {base_rate:>9.1%}")
    print(f"  {'Avg detection time (hours)':<35} {avg_time/3600:>11.2f}  {base_time/3600:>9.2f}")
    print(f"  {'Simulations/second':<35} {sims_per_sec:>11.2f}  {base_sps:>9.2f}")
    print(f"  {'Eval wall time (seconds)':<35} {sim_elapsed:>11.2f}")
    print("=" * 65)

    return {
        "ga_sensors":          best_solution,
        "random_sensors":      random_sensors,
        "ga_detection_rate":   rate,
        "ga_avg_time_h":       avg_time / 3600,
        "base_detection_rate": base_rate,
        "base_avg_time_h":     base_time / 3600,
        "sims_per_second":     sims_per_sec,
    }


# Plot

def plot_results(history, gen_history, metrics, k, inp_file):
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f"GA Sensor Placement — Training Results ({k} sensors)", fontsize=13)

        # Panel 1: raw per-generation best fitness
        axes[0].plot(range(1, len(gen_history) + 1), gen_history,
                     linewidth=2, color='steelblue', marker='o', markersize=3)
        axes[0].set_xlabel("Generation")
        axes[0].set_ylabel("Generation Best Fitness")
        axes[0].set_title("Per-Generation Best Fitness")
        axes[0].grid(True)

        # Panel 2: grey raw line + blue all-time best
        axes[1].plot(range(1, len(gen_history) + 1), gen_history,
                     alpha=0.3, color='grey', label='Gen fitness')
        axes[1].plot(range(1, len(history) + 1), history,
                     linewidth=2, color='steelblue', label='All-time best')
        axes[1].set_xlabel("Generation")
        axes[1].set_ylabel("Fitness Score")
        axes[1].set_title("Fitness Convergence")
        axes[1].legend()
        axes[1].grid(True)

        # Panel 3: GA vs Random bar chart
        labels   = ['Detection Rate', 'Avg Time (h, inverted)']
        ga_vals  = [metrics['ga_detection_rate'],
                    1 / max(metrics['ga_avg_time_h'], 0.01)]
        rnd_vals = [metrics['base_detection_rate'],
                    1 / max(metrics['base_avg_time_h'], 0.01)]

        x = np.arange(len(labels))
        w = 0.3
        axes[2].bar(x - w/2, ga_vals,  w, label='GA',     color='steelblue')
        axes[2].bar(x + w/2, rnd_vals, w, label='Random',  color='tomato')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels, fontsize=9)
        axes[2].set_title("GA vs Random Placement")
        axes[2].legend()
        axes[2].grid(True, axis='y')

        plt.tight_layout()
        plt.savefig("ga_results.png", dpi=150)
        plt.show()
        print("Convergence plot saved to ga_results.png")

    except ImportError:
        pass


# Main

if __name__ == "__main__":
    inp_file = "nettest2.inp"
    k        = 8  # sensor count

    ga = GeneticAlgorithm(
        inp_file        = inp_file,
        k               = k,
        population_size = 20,
        generations     = 30,
        mutation_rate   = 0.15,
        num_events      = 10,
        sim_duration    = 24 * 3600
    )

    best_solution, best_score, history, gen_history = ga.run()

    print("\n" + "=" * 50)
    print(f"Optimal sensor placement ({k} sensors): {best_solution}")
    print(f"Best fitness score : {best_score:.5f}")
    print("=" * 50)

    wn        = wntr.network.WaterNetworkModel(inp_file)
    all_nodes = list(wn.junction_name_list)

    metrics = evaluate(inp_file, best_solution, all_nodes, k)
    plot_results(history, gen_history, metrics, k, inp_file)