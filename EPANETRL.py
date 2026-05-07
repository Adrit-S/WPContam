

import time
import random
import warnings
import collections
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from gymnasium import spaces
import wntr

warnings.filterwarnings("ignore")

# Config variables

INP_FILE        = "nettest2.inp"
K_SENSORS       = 8          # total sensors to place per episode
NUM_EVENTS      = 40         # contamination scenarios per reward evaluation
SIM_DURATION    = 24 * 3600  # seconds
INJECT_STRENGTH = 100.0      # mg/min  (MASS source)
INJECT_END      = 2 * 3600   # inject for first 2 hours
DETECT_THRESH   = 0.001      # mg/L

# DQN hyperparameters
LR              = 1e-3
GAMMA           = 0.95       # discount factor
EPSILON_START   = 1.0        # initial exploration rate
EPSILON_END     = 0.05       # minimum exploration rate
EPSILON_DECAY   = 0.97       # multiplicative decay per episode
REPLAY_CAPACITY = 5_000
BATCH_SIZE      = 64
TARGET_UPDATE   = 10         # sync target network every N episodes
HIDDEN_DIM      = 128
TRAIN_EPISODES  = 150
EVAL_EPISODES   = 30         # episodes used for final metric collection


# EPANET Sim w
def run_contamination_simulation(inp_file: str,
                                  sensor_nodes: list,
                                  all_nodes: list,
                                  num_events: int = NUM_EVENTS,
                                  sim_duration: int = SIM_DURATION):
    detected_count  = 0
    detection_times = []
    sim_count       = 0
    sim_start_wall  = time.time()

    for _ in range(num_events):
        source_node = random.choice(all_nodes)

        wn = wntr.network.WaterNetworkModel(inp_file)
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
            results  = sim.run_sim()
            sim_count += 1
        except Exception:
            detection_times.append(sim_duration)
            continue

        quality       = results.node['quality']
        valid_sensors = [s for s in sensor_nodes if s in quality.columns]

        detected       = False
        detection_time = sim_duration

        for t in quality.index:
            if t == 0:
                continue
            if valid_sensors and (quality.loc[t, valid_sensors] > DETECT_THRESH).any():
                detection_time = t
                detected       = True
                break

        detection_times.append(detection_time)
        if detected:
            detected_count += 1

    wall_elapsed    = time.time() - sim_start_wall
    detection_rate  = detected_count / num_events
    avg_detect_time = float(np.mean(detection_times))
    sims_per_second = sim_count / max(wall_elapsed, 1e-6)

    return detection_rate, avg_detect_time, sims_per_second


# Feature extraction

def extract_node_features(inp_file: str, node_list: list) -> np.ndarray:
    wn = wntr.network.WaterNetworkModel(inp_file)
    G  = wn.get_graph()

    demands    = []
    degrees    = []
    elevations = []

    for node_id in node_list:
        junc = wn.get_node(node_id)
        demands.append(junc.base_demand if junc.base_demand else 0.0)
        degrees.append(G.degree(node_id))
        elevations.append(junc.elevation)

    def norm(arr):
        arr = np.array(arr, dtype=np.float32)
        rng = arr.max() - arr.min()
        return (arr - arr.min()) / (rng + 1e-8)

    features = np.stack([norm(demands), norm(degrees), norm(elevations)], axis=1)
    return features.astype(np.float32)


# Sequential sensor placement

class SensorPlacementEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, inp_file: str, k: int, num_events: int = NUM_EVENTS):
        super().__init__()

        self.inp_file   = inp_file
        self.k          = k
        self.num_events = num_events

        wn = wntr.network.WaterNetworkModel(inp_file)
        self.all_nodes  = list(wn.junction_name_list)
        self.N          = len(self.all_nodes)
        self.node_index = {n: i for i, n in enumerate(self.all_nodes)}

        # Static node features  shape=(N, F)
        self.node_features = extract_node_features(inp_file, self.all_nodes)
        self.F             = self.node_features.shape[1]

        # Gymnasium spaces
        obs_dim              = self.N + self.N * self.F
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.N)

        # Episode state
        self.placed_mask    = np.zeros(self.N, dtype=np.float32)
        self.sensors_placed = []
        self.steps_taken    = 0
        self.prev_fitness   = 0.0

    def _get_obs(self) -> np.ndarray:
        return np.concatenate([
            self.placed_mask,
            self.node_features.flatten()
        ]).astype(np.float32)

    def _fitness(self, sensor_nodes: list) -> float:
        if not sensor_nodes:
            return 0.0
        rate, avg_time, _ = run_contamination_simulation(
            self.inp_file, sensor_nodes, self.all_nodes,
            num_events=self.num_events, sim_duration=SIM_DURATION
        )
        if avg_time <= 0:
            avg_time = 1.0
        return rate / (avg_time / 3600.0)

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        self.placed_mask    = np.zeros(self.N, dtype=np.float32)
        self.sensors_placed = []
        self.steps_taken    = 0
        self.prev_fitness   = 0.0
        return self._get_obs(), {}

    def step(self, action: int):
        node_id = self.all_nodes[action]

        # --- Invalid action penalty (shouldn't happen with proper masking) ---
        if self.placed_mask[action] == 1.0:
            return self._get_obs(), -1.0, False, False, {"invalid": True}

        # Place the sensor
        self.placed_mask[action] = 1.0
        self.sensors_placed.append(node_id)
        self.steps_taken += 1

        # Reward = improvement in fitness from adding this sensor
        current_fitness = self._fitness(self.sensors_placed)
        reward          = current_fitness - self.prev_fitness
        self.prev_fitness = current_fitness

        terminated = (self.steps_taken == self.k)

        # Bonus on final step: extra reward for high detection rate
        if terminated:
            rate, _, _ = run_contamination_simulation(
                self.inp_file, self.sensors_placed, self.all_nodes,
                num_events=self.num_events
            )
            reward += rate  # bonus up to +1.0

        info = {
            "sensors":        list(self.sensors_placed),
            "fitness":        current_fitness,
            "steps":          self.steps_taken,
        }

        return self._get_obs(), reward, terminated, False, info

    def action_masks(self) -> np.ndarray:
        """Returns boolean mask — True = action is valid (node not yet used)."""
        return self.placed_mask == 0.0


# DQN architecture

class DQN(nn.Module):
    """
    Maps state observations to Q-values for each action (junction).
    Architecture: Linear → ReLU → Linear → ReLU → Linear
    """
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)



# Replay buffer

class ReplayBuffer:
    def __init__(self, capacity: int = REPLAY_CAPACITY):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states),      dtype=torch.float32),
            torch.tensor(actions,               dtype=torch.long),
            torch.tensor(rewards,               dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones,                 dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)



# Agent

class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int):
        self.n_actions = n_actions
        self.device    = torch.device("cpu")  # CPU sufficient for this scale

        self.policy_net = DQN(obs_dim, n_actions, HIDDEN_DIM).to(self.device)
        self.target_net = DQN(obs_dim, n_actions, HIDDEN_DIM).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.replay    = ReplayBuffer(REPLAY_CAPACITY)
        self.epsilon   = EPSILON_START
        self.steps     = 0

    def select_action(self, state: np.ndarray, valid_mask: np.ndarray) -> int:
        """Epsilon-greedy with invalid-action masking."""
        valid_indices = np.where(valid_mask)[0]

        if random.random() < self.epsilon:
            return int(random.choice(valid_indices))

        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_t).squeeze(0).cpu().numpy()

        # Mask invalid actions with -inf
        masked_q           = np.full(self.n_actions, -np.inf)
        masked_q[valid_mask] = q_values[valid_mask]
        return int(np.argmax(masked_q))

    def store(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)

    def learn(self):
        if len(self.replay) < BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(BATCH_SIZE)
        states      = states.to(self.device)
        next_states = next_states.to(self.device)
        actions     = actions.to(self.device)
        rewards     = rewards.to(self.device)
        dones       = dones.to(self.device)

        # Current Q values
        q_current = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q values (Bellman)
        with torch.no_grad():
            q_next   = self.target_net(next_states).max(1)[0]
            q_target = rewards + GAMMA * q_next * (1 - dones)

        loss = nn.MSELoss()(q_current, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        self.steps += 1
        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())



# Training loop

def train(inp_file: str = INP_FILE,
          k: int         = K_SENSORS,
          episodes: int  = TRAIN_EPISODES):

    print("=" * 65)
    print("  REINFORCEMENT LEARNING — SENSOR PLACEMENT")
    print("=" * 65)
    print(f"  Network  : {inp_file}")
    print(f"  Sensors  : k = {k}")
    print(f"  Episodes : {episodes}")
    print(f"  Algorithm: DQN (Deep Q-Network)")
    print("=" * 65 + "\n")

    env   = SensorPlacementEnv(inp_file, k, num_events=NUM_EVENTS)
    agent = DQNAgent(env.observation_space.shape[0], env.N)

    print(f"Junctions : {env.N}")
    print(f"State dim : {env.observation_space.shape[0]}")
    print(f"Action dim: {env.N}\n")

    episode_rewards   = []
    episode_fitnesses = []
    best_fitness      = -1.0
    best_sensors      = []
    training_start    = time.time()

    for ep in range(1, episodes + 1):
        state, _      = env.reset()
        total_reward  = 0.0
        ep_loss       = []

        for step in range(k):
            valid_mask = env.action_masks()
            action     = agent.select_action(state, valid_mask)
            next_state, reward, terminated, _, info = env.step(action)

            agent.store(state, action, reward, next_state, float(terminated))
            loss = agent.learn()
            if loss is not None:
                ep_loss.append(loss)

            state        = next_state
            total_reward += reward

            if terminated:
                break

        agent.decay_epsilon()
        if ep % TARGET_UPDATE == 0:
            agent.sync_target()

        ep_fitness = info.get("fitness", 0.0)
        episode_rewards.append(total_reward)
        episode_fitnesses.append(ep_fitness)

        if ep_fitness > best_fitness:
            best_fitness = ep_fitness
            best_sensors = list(info.get("sensors", []))

        avg_loss = np.mean(ep_loss) if ep_loss else 0.0
        print(f"Ep {ep:>4}/{episodes} | "
              f"Reward: {total_reward:+.3f} | "
              f"Fitness: {ep_fitness:.4f} | "
              f"Best: {best_fitness:.4f} | "
              f"ε: {agent.epsilon:.3f} | "
              f"Loss: {avg_loss:.4f}")

    training_time = time.time() - training_start
    print(f"\nTraining complete in {training_time:.1f}s")
    print(f"Best fitness found: {best_fitness:.5f}")
    print(f"Best sensor set   : {best_sensors}\n")

    return agent, env, best_sensors, episode_rewards, episode_fitnesses

# EVALUATION & METRICS

def evaluate(agent: DQNAgent,
             env: SensorPlacementEnv,
             best_sensors: list,
             eval_episodes: int = EVAL_EPISODES):
    """
    Runs the trained agent greedily (epsilon=0) for eval_episodes episodes,
    then runs a detailed contamination simulation on the best placement found.

    Reports:
      - Detection rate
      - Average detection time
      - Computational efficiency (simulations per second)
    """
    print("=" * 65)
    print("  EVALUATION")
    print("=" * 65)

    # Greedy rollouts with trained agent
    old_eps      = agent.epsilon
    agent.epsilon = 0.0  # pure exploitation

    greedy_sensors_list = []
    greedy_fitnesses    = []

    for _ in range(eval_episodes):
        state, _ = env.reset()
        for _ in range(env.k):
            valid_mask = env.action_masks()
            action     = agent.select_action(state, valid_mask)
            state, _, terminated, _, info = env.step(action)
            if terminated:
                break
        greedy_sensors_list.append(list(info.get("sensors", [])))
        greedy_fitnesses.append(info.get("fitness", 0.0))

    agent.epsilon = old_eps

    best_eval_idx     = int(np.argmax(greedy_fitnesses))
    best_eval_sensors = greedy_sensors_list[best_eval_idx]

    # Pick the overall best between training best and eval best
    final_sensors = best_eval_sensors if (
        greedy_fitnesses[best_eval_idx] > 0 and
        greedy_fitnesses[best_eval_idx] >= 0
    ) else best_sensors

    print(f"Greedy eval over {eval_episodes} episodes")
    print(f"  Mean fitness : {np.mean(greedy_fitnesses):.4f}")
    print(f"  Best fitness : {max(greedy_fitnesses):.4f}")
    print(f"  Best sensors : {best_eval_sensors}\n")

    # --- Detailed metric run on best placement ---
    print("Running detailed contamination simulation (50 events)...")
    sim_start = time.time()
    rate, avg_time, sims_per_sec = run_contamination_simulation(
        env.inp_file, final_sensors, env.all_nodes,
        num_events=50, sim_duration=SIM_DURATION
    )
    sim_elapsed = time.time() - sim_start

    # Baseline: random sensor placement for comparison
    print("Running baseline (random placement, 50 events)...")
    random_sensors = random.sample(env.all_nodes, env.k)
    base_rate, base_time, base_sps = run_contamination_simulation(
        env.inp_file, random_sensors, env.all_nodes,
        num_events=50, sim_duration=SIM_DURATION
    )

    print("\n" + "=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)
    print(f"\n  {'Metric':<35} {'RL Agent':>12}  {'Random':>10}")
    print(f"  {'-'*57}")
    print(f"  {'Sensor placement':<35} {str(final_sensors):>12}")
    print(f"  {'Detection rate':<35} {rate:>11.1%}  {base_rate:>9.1%}")
    print(f"  {'Avg detection time (hours)':<35} {avg_time/3600:>11.2f}  {base_time/3600:>9.2f}")
    print(f"  {'Simulations/second':<35} {sims_per_sec:>11.2f}  {base_sps:>9.2f}")
    print(f"  {'Eval wall time (seconds)':<35} {sim_elapsed:>11.2f}")
    print("=" * 65)

    return {
        "rl_sensors":         final_sensors,
        "random_sensors":     random_sensors,
        "rl_detection_rate":  rate,
        "rl_avg_time_h":      avg_time / 3600,
        "base_detection_rate": base_rate,
        "base_avg_time_h":    base_time / 3600,
        "sims_per_second":    sims_per_sec,
    }

# PLOT RESULTS

def plot_results(episode_rewards, episode_fitnesses, metrics):
    try:
        import matplotlib.pyplot as plt

        # --- Smooth helper ---
        def smooth(arr, w=10):
            if len(arr) < w:
                return arr
            return np.convolve(arr, np.ones(w)/w, mode='valid')

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle("RL Sensor Placement — Training Results", fontsize=13)

        # Plot 1: Episode reward
        axes[0].plot(smooth(episode_rewards), linewidth=2, color='steelblue')
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Total Episode Reward")
        axes[0].set_title("Training Reward (smoothed)")
        axes[0].grid(True)

        # Plot 2: Fitness convergence (all-time best)
        best_so_far = np.maximum.accumulate(episode_fitnesses)
        axes[1].plot(episode_fitnesses, alpha=0.3, color='grey', label='Episode fitness')
        axes[1].plot(best_so_far, linewidth=2, color='steelblue', label='All-time best')
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Fitness Score")
        axes[1].set_title("Fitness Convergence")
        axes[1].legend()
        axes[1].grid(True)

        # Plot 3: RL vs Random bar chart
        labels   = ['Detection Rate', 'Avg Time (h, inverted)']
        rl_vals  = [metrics['rl_detection_rate'],
                    1 / max(metrics['rl_avg_time_h'], 0.01)]
        rnd_vals = [metrics['base_detection_rate'],
                    1 / max(metrics['base_avg_time_h'], 0.01)]

        x   = np.arange(len(labels))
        w   = 0.3
        axes[2].bar(x - w/2, rl_vals,  w, label='RL Agent', color='steelblue')
        axes[2].bar(x + w/2, rnd_vals, w, label='Random',   color='tomato')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels, fontsize=9)
        axes[2].set_title("RL Agent vs Random Placement")
        axes[2].legend()
        axes[2].grid(True, axis='y')

        plt.tight_layout()
        plt.savefig("rl_results.png", dpi=150)
        plt.show()
        print("\nPlot saved to rl_results.png")

    except ImportError:
        print("matplotlib not available — skipping plots.")



# Main

if __name__ == "__main__":
    agent, env, best_sensors, rewards, fitnesses = train(
        inp_file = INP_FILE,
        k        = K_SENSORS,
        episodes = TRAIN_EPISODES
    )

    metrics = evaluate(agent, env, best_sensors, eval_episodes=EVAL_EPISODES)

    plot_results(rewards, fitnesses, metrics)

    # Paste this at the bottom of sensor_placement_rl.py and run once
from EPANETRL import run_contamination_simulation, SensorPlacementEnv

env = SensorPlacementEnv("nettest2.inp", k=4)
fixed_sensors = ['109', '199', '121', '215']  # any 4 nodes

print("Same placement evaluated 10 times:")
for i in range(10):
    rate, avg_time, _ = run_contamination_simulation(
        "nettest2.inp", fixed_sensors, env.all_nodes, num_events=20
    )
    fitness = rate / (avg_time / 3600)
    print(f"  Run {i+1}: fitness={fitness:.4f}  rate={rate:.0%}  time={avg_time/3600:.2f}h")