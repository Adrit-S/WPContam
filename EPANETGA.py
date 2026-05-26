import wntr
import numpy as np
import random
import time
import copy
import warnings

warnings.filterwarnings("ignore")


# Config

ELITE_COUNT      = 2    
TOURNAMENT_SIZE  = 4    


# Contamination Sim
# instead of re-parsing the .inp file from disk on every simulation call.

def simulate_contamination(base_wn, sensor_nodes, all_nodes,
                           num_events=10, sim_duration=24 * 3600):

    detected_count = 0
    detection_times = []
    sim_count = 0
    sim_start_wall = time.time()

    INJECT_STRENGTH  = 100.0
    INJECT_END       = 2 * 3600
    DETECT_THRESHOLD = 0.001

    for _ in range(num_events):
        source_node = random.choice(all_nodes)

        # Parsing the .inp file is ~10x slower than copying an in-memory object.
        wn = copy.deepcopy(base_wn)
        wn.options.time.duration     = sim_duration
        wn.options.quality.parameter = 'CHEMICAL'

        pstep        = wn.options.time.pattern_timestep
        n_steps      = int(sim_duration / pstep) + 2
        inject_steps = int(INJECT_END / pstep)
        multipliers  = [1.0] * inject_steps + [0.0] * (n_steps - inject_steps)

        wn.add_pattern('src_pat', multipliers)
        wn.add_source('src', source_node, 'MASS', INJECT_STRENGTH, 'src_pat')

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

def fitness(base_wn, sensor_nodes, all_nodes, num_events=10, sim_duration=24 * 3600):
    detection_rate, avg_time, sims_per_sec = simulate_contamination(
        base_wn, sensor_nodes, all_nodes,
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

        # as base_wn and deep-copied per event instead of re-parsed from disk
        self.base_wn = wntr.network.WaterNetworkModel(inp_file)
        self.nodes   = list(self.base_wn.junction_name_list)

        print(f"Network loaded : {len(self.nodes)} junctions")
        print(f"Sensor budget  : {k}")
        print(f"Pop={population_size}  Gen={generations}  Events/eval={num_events}")

        if k >= len(self.nodes):
            raise ValueError(f"k={k} must be less than number of junctions ({len(self.nodes)})")

    def initialize_population(self):
        return [random.sample(self.nodes, self.k)
                for _ in range(self.population_size)]

    # Larger tournament = stronger selection pressure = faster convergence.
    # Size 2 (original) gives weak pressure; size 4 eliminates poor individuals faster.
    def select(self, population, fitnesses):
        selected = []
        for _ in range(len(population)):
            candidates = random.sample(range(len(population)), TOURNAMENT_SIZE)
            winner     = max(candidates, key=lambda i: fitnesses[i])
            selected.append(list(population[winner]))
        return selected

    # draws from parent1 or parent2 with equal probability.
    # Original fixed-point crossover always took the first k//2 from p1
    # and last k//2 from p2, creating a systematic position bias.
    def crossover(self, p1, p2):
        child = []
        used  = set()
        for g1, g2 in zip(p1, p2):
            gene = g1 if random.random() < 0.5 else g2
            if gene not in used:
                child.append(gene)
                used.add(gene)

        # Fill any gaps caused by duplicates being skipped
        pool = [n for n in self.nodes if n not in used]
        random.shuffle(pool)
        while len(child) < self.k:
            child.append(pool.pop())

        return child[:self.k]

    def mutate(self, individual, rate):
        individual = list(individual)
        for idx in range(self.k):
            if random.random() < rate:
                pool = [n for n in self.nodes if n not in individual]
                if pool:
                    individual[idx] = random.choice(pool)
        return individual

    def run(self):
        population         = self.initialize_population()
        best_overall       = None
        best_score_overall = -1.0
        history            = []
        gen_history        = []

        for gen in range(self.generations):
            eval_results = [
                fitness(self.base_wn, ind, self.nodes,
                        num_events=self.num_events,
                        sim_duration=self.sim_duration)
                for ind in population
            ]
            fitnesses_list = [r[0] for r in eval_results]
            det_rates      = [r[1] for r in eval_results]
            det_times      = [r[2] for r in eval_results]
            sims_per_s     = [r[3] for r in eval_results]

            sorted_pairs   = sorted(zip(fitnesses_list, population), key=lambda x: x[0], reverse=True)
            best_idx       = int(np.argmax(fitnesses_list))
            best_score     = fitnesses_list[best_idx]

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


            selected        = self.select(population, fitnesses_list)
            next_population = []

            elites = [list(pair[1]) for pair in sorted_pairs[:ELITE_COUNT]]
            next_population.extend(elites)

            existing = {tuple(e) for e in next_population}
            attempts = 0
            while len(next_population) < self.population_size and attempts < self.population_size * 10:
                i  = random.randrange(len(selected))
                j  = random.randrange(len(selected))
                p1 = selected[i]
                p2 = selected[j]
                child = self.mutate(self.crossover(p1, p2), self.mutation_rate)
                if tuple(child) not in existing:
                    next_population.append(child)
                    existing.add(tuple(child))
                attempts += 1

            # If we couldn't fill without duplicates, pad with random individuals
            while len(next_population) < self.population_size:
                candidate = random.sample(self.nodes, self.k)
                if tuple(candidate) not in existing:
                    next_population.append(candidate)
                    existing.add(tuple(candidate))

            population = next_population[:self.population_size]

        return best_overall, best_score_overall, history, gen_history


# Evaluate

def evaluate(inp_file, best_solution, all_nodes, k, sim_duration=24 * 3600):
    base_wn = wntr.network.WaterNetworkModel(inp_file)

    print("Running detailed contamination simulation (100 events)...")
    sim_start = time.time()
    rate, avg_time, sims_per_sec = simulate_contamination(
        base_wn, best_solution, all_nodes,
        num_events=100, sim_duration=sim_duration
    )
    sim_elapsed = time.time() - sim_start

    print("Running baseline (random placement, 100 events)...")
    random_sensors = random.sample(all_nodes, k)
    base_rate, base_time, base_sps = simulate_contamination(
        base_wn, random_sensors, all_nodes,
        num_events=100, sim_duration=sim_duration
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
        fig.suptitle(f"GA Sensor Placement Optim — Training Results ({k} sensors)", fontsize=13)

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
        axes[2].bar(x - w/2, ga_vals,  w, label='GA',    color='steelblue')
        axes[2].bar(x + w/2, rnd_vals, w, label='Random', color='tomato')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels, fontsize=9)
        axes[2].set_title("GA vs Random Placement")
        axes[2].legend()
        axes[2].grid(True, axis='y')

        plt.tight_layout()
        plt.savefig("ga_results_optim.png", dpi=150)
        plt.show()
        print("Convergence plot saved to ga_results_optim.png")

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
        num_events      = 25, 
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