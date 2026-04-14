import wntr
import numpy as np
import random
import warnings

warnings.filterwarnings("ignore")


# =========================
# CONTAMINATION SIMULATION
# =========================
def simulate_contamination(inp_file, sensor_nodes, all_nodes,
                           num_events=10, sim_duration=24 * 3600):
    """
    For each random contamination event:
      - Injects contaminant at a random junction using MASS source type
        (mass injection is independent of local concentration/flow,
         making it the most reliable injection method)
      - Contaminant injected only during first 2 hours (realistic spill window)
      - Records the first time any sensor node exceeds the detection threshold
      - If no sensor detects within sim_duration, records sim_duration as penalty

    Returns:
        detection_rate      : fraction of events detected  (0.0 – 1.0)
        avg_detection_time  : mean time-to-detection in seconds
    """
    detected_count  = 0
    detection_times = []

    # Injection strength and window
    INJECT_STRENGTH   = 100.0        # mg/min  (MASS source units)
    INJECT_END        = 2 * 3600     # inject for first 2 hours only
    DETECT_THRESHOLD  = 0.001        # mg/L  — very sensitive threshold

    for event_i in range(num_events):
        source_node = random.choice(all_nodes)

        wn = wntr.network.WaterNetworkModel(inp_file)
        wn.options.time.duration          = sim_duration
        wn.options.quality.parameter      = 'CHEMICAL'

        # Build injection pattern: 1.0 for first INJECT_END seconds, 0 after
        pstep      = wn.options.time.pattern_timestep
        n_steps    = int(sim_duration / pstep) + 2
        inject_steps = int(INJECT_END / pstep)
        multipliers  = [1.0] * inject_steps + [0.0] * (n_steps - inject_steps)

        pat_name = f'src_pat_{event_i}'
        wn.add_pattern(pat_name, multipliers)

        # MASS injection: mg/min delivered regardless of pressure/concentration
        wn.add_source(f'src_{event_i}', source_node, 'MASS', INJECT_STRENGTH, pat_name)

        sim = wntr.sim.EpanetSimulator(wn)
        try:
            results = sim.run_sim()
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

    detection_rate     = detected_count / num_events
    avg_detection_time = float(np.mean(detection_times))
    return detection_rate, avg_detection_time


# =========================
# FITNESS FUNCTION
# =========================
def fitness(inp_file, sensor_nodes, all_nodes, num_events=10, sim_duration=24 * 3600):
    detection_rate, avg_time = simulate_contamination(
        inp_file, sensor_nodes, all_nodes,
        num_events=num_events, sim_duration=sim_duration
    )
    if avg_time <= 0:
        avg_time = 1.0
    score = detection_rate / (avg_time / 3600.0)
    return score, detection_rate, avg_time


# =========================
# GENETIC ALGORITHM
# =========================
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

    # ------------------------------------------------------------------
    def initialize_population(self):
        return [random.sample(self.nodes, self.k)
                for _ in range(self.population_size)]

    def select(self, population, fitnesses):
        selected = []
        for _ in range(len(population)):
            i, j    = random.sample(range(len(population)), 2)
            winner  = population[i] if fitnesses[i] > fitnesses[j] else population[j]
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

    # ------------------------------------------------------------------
    def run(self):
        population          = self.initialize_population()
        best_overall        = None
        best_score_overall  = -1.0
        history             = []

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

            best_idx   = int(np.argmax(fitnesses))
            best_score = fitnesses[best_idx]

            # Update all-time best BEFORE appending to history
            if best_score > best_score_overall:
                best_score_overall = best_score
                best_overall       = list(population[best_idx])

            # Track all-time best so the curve is monotonically non-decreasing
            history.append(best_score_overall)

            print(f"Gen {gen+1:>3}/{self.generations} | "
                  f"Gen best: {best_score:.4f} | "
                  f"All-time best: {best_score_overall:.4f} | "
                  f"Detection: {det_rates[best_idx]:.0%} | "
                  f"Avg time: {det_times[best_idx]/3600:.2f}h | "
                  f"Sensors: {best_overall}")

            selected       = self.select(population, fitnesses)
            next_population = []
            for i in range(0, len(selected), 2):
                p1 = selected[i]
                p2 = selected[(i + 1) % len(selected)]
                next_population.append(self.mutate(self.crossover(p1, p2)))
                next_population.append(self.mutate(self.crossover(p2, p1)))

            next_population[0] = list(population[best_idx])   # elitism
            population = next_population[:self.population_size]

        return best_overall, best_score_overall, history


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    inp_file = "nettest2.inp"
    k        = 4   # sensors to place

    ga = GeneticAlgorithm(
        inp_file        = inp_file,
        k               = k,
        population_size = 20,
        generations     = 30,
        mutation_rate   = 0.15,
        num_events      = 10,
        sim_duration    = 24 * 3600
    )

    best_solution, best_score, history = ga.run()

    print("\n" + "=" * 50)
    print(f"Optimal sensor placement ({k} sensors): {best_solution}")
    print(f"Best fitness score : {best_score:.5f}")
    print("=" * 50)

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4))
        plt.plot(range(1, len(history) + 1), history, marker='o', linewidth=2)
        plt.xlabel("Generation")
        plt.ylabel("Best Fitness Score")
        plt.title(f"GA Convergence — {k} Sensors on {inp_file}")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("ga_convergence.png", dpi=150)
        plt.show()
        print("Convergence plot saved to ga_convergence.png")
    except ImportError:
        pass