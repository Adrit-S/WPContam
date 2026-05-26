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
import networkx as nx
import wntr

warnings.filterwarnings("ignore")

# Config

INP_FILE        = "nettest2.inp"
K_SENSORS       = 8
NUM_EVENTS      = 40
SIM_DURATION    = 24 * 3600
INJECT_STRENGTH = 100.0
INJECT_END      = 2 * 3600
DETECT_THRESH   = 0.001

# DQN hyperparameters
LR              = 1e-3
LR_DECAY        = 0.995         
LR_MIN          = 1e-5          # floor for LR decay
GAMMA           = 0.95
EPSILON_START   = 1.0
EPSILON_END     = 0.05
EPSILON_DECAY   = 0.97
REPLAY_CAPACITY = 10_000        
BATCH_SIZE      = 64
TARGET_UPDATE   = 10
HIDDEN_DIM      = 128
TRAIN_EPISODES  = 150
EVAL_EPISODES   = 30
WARMUP_EPISODES = 10            


PER_ALPHA       = 0.6           # how much to prioritize high-error transitions (0=uniform)
PER_BETA_START  = 0.4           # importance-sampling correction weight (anneals to 1)
PER_BETA_END    = 1.0
PER_EPS         = 1e-6          # small constant so no transition has zero priority


# EPANET Sim

def run_contamination_simulation(inp_file, sensor_nodes, all_nodes,
                                  num_events=NUM_EVENTS, sim_duration=SIM_DURATION):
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
            results   = sim.run_sim()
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
# Betweenness centrality measures how often a node sits on shortest paths
# between other nodes — high-centrality nodes sit on backbone flow paths
# and are therefore high-value sensor locations.

def extract_node_features(inp_file, node_list):
    wn = wntr.network.WaterNetworkModel(inp_file)
    G  = wn.get_graph()

    demands     = []
    degrees     = []
    elevations  = []
    centrality  = []

    # Betweenness centrality on undirected graph (flow direction varies over time)
    G_undirected = G.to_undirected()
    bc = nx.betweenness_centrality(G_undirected, normalized=True)

    for node_id in node_list:
        junc = wn.get_node(node_id)
        demands.append(junc.base_demand if junc.base_demand else 0.0)
        degrees.append(G.degree(node_id))
        elevations.append(junc.elevation)
        centrality.append(bc.get(node_id, 0.0))

    def norm(arr):
        arr = np.array(arr, dtype=np.float32)
        rng = arr.max() - arr.min()
        return (arr - arr.min()) / (rng + 1e-8)

    features = np.stack([norm(demands), norm(degrees), norm(elevations), norm(centrality)], axis=1)
    return features.astype(np.float32)


# Environment

class SensorPlacementEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, inp_file, k, num_events=NUM_EVENTS):
        super().__init__()

        self.inp_file   = inp_file
        self.k          = k
        self.num_events = num_events

        wn = wntr.network.WaterNetworkModel(inp_file)
        self.all_nodes  = list(wn.junction_name_list)
        self.N          = len(self.all_nodes)
        self.node_index = {n: i for i, n in enumerate(self.all_nodes)}

        self.node_features = extract_node_features(inp_file, self.all_nodes)
        self.F             = self.node_features.shape[1]  # now 4 features

        obs_dim = self.N + self.N * self.F
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.N)

        self.placed_mask    = np.zeros(self.N, dtype=np.float32)
        self.sensors_placed = []
        self.steps_taken    = 0
        self.prev_fitness   = 0.0

    def _get_obs(self):
        return np.concatenate([
            self.placed_mask,
            self.node_features.flatten()
        ]).astype(np.float32)

    def _fitness(self, sensor_nodes):
        if not sensor_nodes:
            return 0.0
        rate, avg_time, _ = run_contamination_simulation(
            self.inp_file, sensor_nodes, self.all_nodes,
            num_events=self.num_events, sim_duration=SIM_DURATION
        )
        if avg_time <= 0:
            avg_time = 1.0
        return rate / (avg_time / 3600.0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.placed_mask    = np.zeros(self.N, dtype=np.float32)
        self.sensors_placed = []
        self.steps_taken    = 0
        self.prev_fitness   = 0.0
        return self._get_obs(), {}

    def step(self, action):
        node_id = self.all_nodes[action]

        if self.placed_mask[action] == 1.0:
            return self._get_obs(), -1.0, False, False, {"invalid": True}

        self.placed_mask[action] = 1.0
        self.sensors_placed.append(node_id)
        self.steps_taken += 1

        current_fitness = self._fitness(self.sensors_placed)


        # Large unclipped rewards cause Q-values to grow unboundedly,
        # destabilising training especially in early episodes.
        raw_reward        = current_fitness - self.prev_fitness
        reward            = float(np.clip(raw_reward, -1.0, 1.0))
        self.prev_fitness = current_fitness

        terminated = (self.steps_taken == self.k)

        if terminated:
            rate, _, _ = run_contamination_simulation(
                self.inp_file, self.sensors_placed, self.all_nodes,
                num_events=self.num_events
            )
            # Clip bonus too
            reward += float(np.clip(rate, 0.0, 1.0))

        info = {
            "sensors": list(self.sensors_placed),
            "fitness": current_fitness,
            "steps":   self.steps_taken,
        }

        return self._get_obs(), reward, terminated, False, info

    def action_masks(self):
        return self.placed_mask == 0.0


# DQN architecture

class DQN(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        )

    def forward(self, x):
        return self.net(x)



# Instead of sampling transitions uniformly, PER assigns each transition a
# priority based on its TD error — transitions the network is still getting
# wrong are sampled more often. This makes each batch more informative.
# Importance-sampling weights correct for the introduced bias.

class PrioritizedReplayBuffer:
    def __init__(self, capacity=REPLAY_CAPACITY, alpha=PER_ALPHA):
        self.capacity  = capacity
        self.alpha     = alpha
        self.buffer    = []
        self.pos       = 0
        self.priorities = np.zeros(capacity, dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        max_priority = self.priorities.max() if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)
        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta):
        n = len(self.buffer)
        priorities = self.priorities[:n]
        probs      = priorities ** self.alpha
        probs     /= probs.sum()

        indices = np.random.choice(n, batch_size, replace=False, p=probs)
        samples = [self.buffer[i] for i in indices]

        # Importance-sampling weights to correct for biased sampling
        weights = (n * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights  = torch.tensor(weights, dtype=torch.float32)

        states, actions, rewards, next_states, dones = zip(*samples)
        return (
            torch.tensor(np.array(states),      dtype=torch.float32),
            torch.tensor(actions,               dtype=torch.long),
            torch.tensor(rewards,               dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones,                 dtype=torch.float32),
            indices,
            weights,
        )

    def update_priorities(self, indices, td_errors):
        for idx, err in zip(indices, td_errors):
            self.priorities[idx] = abs(err) + PER_EPS

    def __len__(self):
        return len(self.buffer)


# Agent

class DQNAgent:
    def __init__(self, obs_dim, n_actions, total_episodes=TRAIN_EPISODES):
        self.n_actions      = n_actions
        self.device         = torch.device("cpu")
        self.total_episodes = total_episodes

        self.policy_net = DQN(obs_dim, n_actions, HIDDEN_DIM).to(self.device)
        self.target_net = DQN(obs_dim, n_actions, HIDDEN_DIM).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)

        self.scheduler = optim.lr_scheduler.ExponentialLR(
            self.optimizer, gamma=LR_DECAY
        )

        self.replay  = PrioritizedReplayBuffer(REPLAY_CAPACITY)
        self.epsilon = EPSILON_START
        self.steps   = 0
        self.episode = 0

        self.beta_start = PER_BETA_START
        self.beta_end   = PER_BETA_END

    def _beta(self):
        frac = min(self.episode / max(self.total_episodes, 1), 1.0)
        return self.beta_start + frac * (self.beta_end - self.beta_start)

    def select_action(self, state, valid_mask):
        valid_indices = np.where(valid_mask)[0]

        if random.random() < self.epsilon:
            return int(random.choice(valid_indices))

        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_t).squeeze(0).cpu().numpy()

        masked_q             = np.full(self.n_actions, -np.inf)
        masked_q[valid_mask] = q_values[valid_mask]
        return int(np.argmax(masked_q))

    def store(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)

    def learn(self):
        if len(self.replay) < BATCH_SIZE:
            return None

        beta = self._beta()
        states, actions, rewards, next_states, dones, indices, weights = \
            self.replay.sample(BATCH_SIZE, beta)

        states      = states.to(self.device)
        next_states = next_states.to(self.device)
        actions     = actions.to(self.device)
        rewards     = rewards.to(self.device)
        dones       = dones.to(self.device)
        weights     = weights.to(self.device)

        q_current = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(1)
            q_next       = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            q_target     = rewards + GAMMA * q_next * (1 - dones)

        td_errors = (q_current - q_target).detach().cpu().numpy()

        loss = (weights * nn.MSELoss(reduction='none')(q_current, q_target)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # Update priorities with new TD errors
        self.replay.update_priorities(indices, td_errors)

        self.steps += 1
        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)
        self.episode += 1
        if self.optimizer.param_groups[0]['lr'] > LR_MIN:
            self.scheduler.step()

    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())


# Training loop

def train(inp_file=INP_FILE, k=K_SENSORS, episodes=TRAIN_EPISODES):

    env   = SensorPlacementEnv(inp_file, k, num_events=NUM_EVENTS)
    agent = DQNAgent(env.observation_space.shape[0], env.N, total_episodes=episodes)

    print(f"Junctions  : {env.N}")
    print(f"State dim  : {env.observation_space.shape[0]}")
    print(f"Action dim : {env.N}")
    print(f"Node feats : {env.F} (demand, degree, elevation, betweenness)\n")

    episode_rewards   = []
    episode_fitnesses = []
    best_fitness      = -1.0
    best_sensors      = []
    training_start    = time.time()

    for ep in range(1, episodes + 1):
        state, _     = env.reset()
        total_reward = 0.0
        ep_loss      = []

        # with diverse experience before gradient updates begin
        in_warmup = (ep <= WARMUP_EPISODES)

        for step in range(k):
            valid_mask = env.action_masks()

            if in_warmup:
                action = int(random.choice(np.where(valid_mask)[0]))
            else:
                action = agent.select_action(state, valid_mask)

            next_state, reward, terminated, _, info = env.step(action)
            agent.store(state, action, reward, next_state, float(terminated))

            if not in_warmup:
                loss = agent.learn()
                if loss is not None:
                    ep_loss.append(loss)

            state        = next_state
            total_reward += reward

            if terminated:
                break

        # Don't decay epsilon or sync target during warmup — epsilon should
        # start decaying only once the agent is actually making decisions
        if not in_warmup:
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
        lr_now   = agent.optimizer.param_groups[0]['lr']
        warmup_tag = " [warmup]" if in_warmup else ""
        print(f"Ep {ep:>4}/{episodes} | "
              f"Reward: {total_reward:+.3f} | "
              f"Fitness: {ep_fitness:.4f} | "
              f"Best: {best_fitness:.4f} | "
              f"ε: {agent.epsilon:.3f} | "
              f"LR: {lr_now:.2e} | "
              f"Loss: {avg_loss:.4f}{warmup_tag}")

    training_time = time.time() - training_start
    print(f"\nTraining complete in {training_time:.1f}s")
    print(f"Best fitness found: {best_fitness:.5f}")
    print(f"Best sensor set   : {best_sensors}\n")

    return agent, env, best_sensors, episode_rewards, episode_fitnesses


# Evaluate

def evaluate(agent, env, best_sensors, eval_episodes=EVAL_EPISODES):
    print("=" * 65)
    print("  EVALUATION")
    print("=" * 65)

    old_eps       = agent.epsilon
    agent.epsilon = 0.0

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
    best_eval_fitness = greedy_fitnesses[best_eval_idx]

    if best_eval_fitness >= agent.episode:  # fallback guard
        pass
    final_sensors = best_eval_sensors if best_eval_fitness > 0 else best_sensors

    # True comparison: re-evaluate both on same 50-event test
    train_rate, train_time, _ = run_contamination_simulation(
        env.inp_file, best_sensors, env.all_nodes, num_events=20
    )
    eval_rate, eval_time, _ = run_contamination_simulation(
        env.inp_file, best_eval_sensors, env.all_nodes, num_events=20
    )
    train_fitness = train_rate / max(train_time / 3600.0, 1e-6)
    eval_fitness  = eval_rate  / max(eval_time  / 3600.0, 1e-6)
    final_sensors = best_eval_sensors if eval_fitness >= train_fitness else best_sensors

    print(f"Greedy eval over {eval_episodes} episodes")
    print(f"  Mean fitness : {np.mean(greedy_fitnesses):.4f}")
    print(f"  Best fitness : {max(greedy_fitnesses):.4f}")
    print(f"  Best sensors : {best_eval_sensors}\n")

    print("Running detailed contamination simulation (50 events)...")
    sim_start = time.time()
    rate, avg_time, sims_per_sec = run_contamination_simulation(
        env.inp_file, final_sensors, env.all_nodes,
        num_events=50, sim_duration=SIM_DURATION
    )
    sim_elapsed = time.time() - sim_start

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
        "rl_sensors":          final_sensors,
        "random_sensors":      random_sensors,
        "rl_detection_rate":   rate,
        "rl_avg_time_h":       avg_time / 3600,
        "base_detection_rate": base_rate,
        "base_avg_time_h":     base_time / 3600,
        "sims_per_second":     sims_per_sec,
    }


# Plot

def plot_results(episode_rewards, episode_fitnesses, metrics):
    try:
        import matplotlib.pyplot as plt

        def smooth(arr, w=10):
            if len(arr) < w:
                return arr
            return np.convolve(arr, np.ones(w)/w, mode='valid')

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle("RL Sensor Placement Optim — Training Results", fontsize=13)

        axes[0].plot(smooth(episode_rewards), linewidth=2, color='steelblue')
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Total Episode Reward")
        axes[0].set_title("Training Reward (smoothed)")
        axes[0].grid(True)

        best_so_far = np.maximum.accumulate(episode_fitnesses)
        axes[1].plot(episode_fitnesses, alpha=0.3, color='grey', label='Episode fitness')
        axes[1].plot(best_so_far, linewidth=2, color='steelblue', label='All-time best')
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Fitness Score")
        axes[1].set_title("Fitness Convergence")
        axes[1].legend()
        axes[1].grid(True)

        labels   = ['Detection Rate', 'Avg Time (h, inverted)']
        rl_vals  = [metrics['rl_detection_rate'],
                    1 / max(metrics['rl_avg_time_h'], 0.01)]
        rnd_vals = [metrics['base_detection_rate'],
                    1 / max(metrics['base_avg_time_h'], 0.01)]

        x = np.arange(len(labels))
        w = 0.3
        axes[2].bar(x - w/2, rl_vals,  w, label='RL Agent', color='steelblue')
        axes[2].bar(x + w/2, rnd_vals, w, label='Random',   color='tomato')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels, fontsize=9)
        axes[2].set_title("RL Agent vs Random Placement")
        axes[2].legend()
        axes[2].grid(True, axis='y')

        plt.tight_layout()
        plt.savefig("rl_results_optim.png", dpi=150)
        plt.show()
        print("\nPlot saved to rl_results_optim.png")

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