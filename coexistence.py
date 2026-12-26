"""
Channel allocation among radio networks that share fewer channels than there are networks,
learned by a central DQN agent from the interference and data rates the networks report.

Code for the specialization project "Reinforcement learning for wireless coexistence"
(NTNU, 2026). README.md describes the model, the experiments and how to run them.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

RESULTS = Path(__file__).parent / "results"

# ------------------------------------------------------------------ parameters (Appendix A)
M = 10                       # radios per network
C = 3                        # channels
RADIUS_M = 300.0             # network radius (m)
P_TX_DBM = 30.0              # transmit power of every radio
NOISE_DBM = -120.0           # noise power per channel (25 kHz, noise figure 10 dB)
PL0_DB, ALPHA = 40.0, 3.5    # path loss at 1 m, path-loss exponent
BW_HZ = 25e3                 # channel bandwidth
DT_S = 2.0                   # time between two decisions
S = 5                        # transmissions per network and decision
SPEED = 1.5                  # speed of network A (m/s)
RICE_K = 0.0                 # Rician K-factor of the fading; 0 is Rayleigh fading
FADE_BLOCK = 10              # decisions a fading value is held (20 s)
BETA, GAMMA_DB = 0.75, 1.25  # modified Shannon formula, Mogensen et al. (2007)
R_MAX = 0.83 * 6 * 4 / 5     # highest MCS (64QAM, rate 4/5) times 0.83: 3.98 bit/s/Hz
EPS = 0.01                   # constant in the log sum rate (bit/s/Hz)
P_JAM_DBM = 45.0             # jammer power
JAM_POS = (350.0, -700.0)    # jammer position in the fixed layout
JAM_DWELL = 2                # decisions the jammer stays on a channel
HOP_DB = 20.0                # reactive hopping: interference threshold above the noise
EXPECT_DRAWS = 20            # expected oracle: draws of the transmissions it averages over
OUTAGE_KBPS = 16.0           # outage: below the rate of the speech codec ITU-T G.728

P_TX = 10 ** (P_TX_DBM / 10)
NOISE = 10 ** (NOISE_DBM / 10)
P_JAM = 10 ** (P_JAM_DBM / 10)
GAMMA = 10 ** (GAMMA_DB / 10)
OUTAGE_RATE = OUTAGE_KBPS * 1e3 / BW_HZ  # 0.64 bit/s/Hz

# Fixed layout: B, C and D on a triangle with 700 m sides, A walks 2.4 km through its centre
NAMES = ["A", "B", "C", "D"]
CENTRES = {"B": (0.0, 0.0), "C": (350.0, 606.0), "D": (700.0, 0.0)}
PATH = [(-850.0, 202.0), (1550.0, 202.0)]
PATH_LEN = float(np.linalg.norm(np.subtract(PATH[1], PATH[0])))
EPISODE_LEN = round(PATH_LEN / (SPEED * DT_S))  # 800 decisions

# Random layouts (Appendix C)
LAYOUT_CENTRE = np.array([350.0, 202.0])  # centre of the fixed triangle
LAYOUT_HALF = 750.0                       # B, C and D within 750 m of the centre ...
LAYOUT_MIN_SEP = 400.0                    # ... and at least 400 m apart
LAYOUT_PATH_OFFSET = 200.0                # the path of A passes within 200 m of the centre
LAYOUT_JAM_DIST = 1000.0                  # the jammer 1 km from the centre

# Scenarios (Table 4.2)
SCENARIOS = {
    "two-networks":   dict(networks=2, moving=False, fading=False, jammer=None),
    "static":         dict(networks=4, moving=False, fading=False, jammer=None),
    "moving":         dict(networks=4, moving=True,  fading=False, jammer=None),
    "fading":         dict(networks=4, moving=True,  fading=True,  jammer=None),
    "jammer":         dict(networks=4, moving=True,  fading=True,  jammer="sweep"),
    "random-jammer":  dict(networks=4, moving=True,  fading=True,  jammer="random"),
    "random-layouts": dict(networks=4, moving=True,  fading=True,  jammer="sweep", random_layout=True),
}

# Training and testing (Appendix B)
GAMMA_RL = 0.5            # discount factor (delta in the report)
EXPLORE_FRACTION = 0.3    # epsilon falls from 1 to EXPLORE_FINAL over this share of training
EXPLORE_FINAL = 0.02
LEARNING_STARTS = 5_000   # DQN: random steps before learning starts
EVAL_SEED, EVAL_EPISODES, EVAL_EVERY = 999, 3, 2_500  # learning curve during training
TEST_SEED, TEST_EPISODES = 12345, 20                  # final test episodes
INR_LEVELS_DB = (5.0, 20.0)  # tabular Q: interference below 5, 5 to 20, above 20 dB
ALPHA_TAB = 0.1              # tabular Q: learning rate


def gain(d):
    """Path gain for a distance d (m), without fading."""
    return 10 ** (-(PL0_DB + 10 * ALPHA * np.log10(np.maximum(d, 1.0))) / 10)


def rate(sinr):
    """Rate (bit/s/Hz) for a linear SINR: modified Shannon formula, capped at R_MAX."""
    return np.minimum(BETA * np.log2(1 + sinr / GAMMA), R_MAX)


def utility(rates):
    """Log sum rate over the last axis."""
    return np.log(rates + EPS).sum(axis=-1)


def random_layout(rng):
    """Centres of B, C and D (3, 2), the path of A (2, 2) and the jammer position (2,)."""
    while True:
        others = LAYOUT_CENTRE + rng.uniform(-LAYOUT_HALF, LAYOUT_HALF, (3, 2))
        d = np.linalg.norm(others[:, None] - others[None], axis=-1)
        if d[np.triu_indices(3, 1)].min() >= LAYOUT_MIN_SEP:
            break
    th = rng.uniform(0, 2 * np.pi)
    direction, normal = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    mid = LAYOUT_CENTRE + rng.uniform(-LAYOUT_PATH_OFFSET, LAYOUT_PATH_OFFSET) * normal
    path = np.array([mid - PATH_LEN / 2 * direction, mid + PATH_LEN / 2 * direction])
    phi = rng.uniform(0, 2 * np.pi)
    jam = LAYOUT_CENTRE + LAYOUT_JAM_DIST * np.array([np.cos(phi), np.sin(phi)])
    return others, path, jam


# ------------------------------------------------------------------ environment
class Coexistence(gym.Env):
    """N networks of M radios on C channels; one action gives every network a channel."""

    def __init__(self, scenario="jammer", sense="all", history=1, noise_db=0.0):
        sc = SCENARIOS[scenario]
        self.scenario, self.sense, self.history, self.noise_db = scenario, sense, history, noise_db
        self.n, self.moving, self.fading, self.jammer = (sc[k] for k in
                                                         ("networks", "moving", "fading", "jammer"))
        self.random_jammer = self.jammer == "random"
        self.random_layout = sc.get("random_layout", False)
        self.path = np.array(PATH)
        self.others = np.array([CENTRES[k] for k in NAMES[1:]])
        self.jam_pos = np.array(JAM_POS)
        self.episode_len = EPISODE_LEN
        self.actions = np.array(list(itertools.product(range(C), repeat=self.n)))  # (C**n, n)
        self.frame_size = self.n * (2 * C + 1) if sense == "all" else self.n * (C + 2)
        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(history * self.frame_size,),
                                            dtype=np.float32)

    # --- geometry, fading and jammer
    def _centres(self):
        u = self.t * SPEED * DT_S / PATH_LEN if self.moving else self.u_static
        a = np.add(self.path[0], np.multiply(min(u, 1.0), np.subtract(self.path[1], self.path[0])))
        return np.vstack([a] + list(self.others[:self.n - 1]))

    def _update_gains(self):
        """G[c, i, j]: gain from radio i to radio j on channel c; G_jam[c, i]: jammer to radio i."""
        c = self._centres()
        pos = np.repeat(c, M, axis=0) + self.offsets
        g = gain(np.linalg.norm(pos[:, None] - pos[None], axis=-1))
        g_jam = gain(np.linalg.norm(pos - self.jam_pos, axis=-1))
        self.G = g[None] * 10 ** (self.X / 10)
        self.G_jam = g_jam[None] * 10 ** (self.X_jam / 10)

    def _fading_db(self, shape):
        """Fading power gain 10 log10 |h|^2 (dB), Rician with K = RICE_K and mean power 1."""
        rng = self.np_random
        los = np.sqrt(RICE_K / (RICE_K + 1)) * np.exp(2j * np.pi * rng.random(shape))
        scatter = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2 * (RICE_K + 1))
        return 10 * np.log10(np.maximum(np.abs(los + scatter) ** 2, 1e-12))

    def _fade(self, first=False):
        """Block fading: new values for the links whose block starts at this step."""
        if not self.fading:
            return
        for X, phase in ((self.X, self.fade_phase), (self.X_jam, self.fade_phase_jam)):
            new = np.ones(X.shape, dtype=bool) if first else (self.t + phase) % FADE_BLOCK == 0
            X[new] = self._fading_db(int(new.sum()))

    def jammed(self):
        """Channels the jammer covers in the current step (C,)."""
        out = np.zeros(C, dtype=bool)
        if self.random_jammer:
            out[self.jam_seq[self.t // JAM_DWELL]] = True
        elif self.jammer:
            out[(self.jam_start + self.t // JAM_DWELL) % C] = True
        return out

    def _draw_links(self):
        """Transmissions of the current step: radio tx[s, n] to radio rx[s, n] in network n."""
        self.tx = np.empty((S, self.n), dtype=int)
        self.rx = np.empty((S, self.n), dtype=int)
        for s in range(S):
            for n in range(self.n):
                self.tx[s, n], self.rx[s, n] = self.np_random.permutation(M)[:2] + n * M

    # --- SINR and rates
    def rates(self, acts, per_tx=False, links=None, jam=None):
        """Rate of every network (len(acts), n) for each allocation in acts (len(acts), n).
        links = (tx, rx) and jam (C,) replace the true transmissions and jammed channels."""
        n = self.n
        tx, rx = links if links is not None else (self.tx, self.rx)
        g = self.G[:, tx[:, :, None], rx[:, None, :]]
        g = g[acts[:, None, None, :], np.arange(len(tx))[None, :, None, None],
              np.arange(n)[None, None, :, None], np.arange(n)[None, None, None, :]]  # (A, S, m, k)
        same = (acts[:, :, None] == acts[:, None, :]) & ~np.eye(n, dtype=bool)
        signal = P_TX * g[:, :, np.arange(n), np.arange(n)]
        interference = P_TX * (g * same[:, None]).sum(axis=2)
        jammed = self.jammed() if jam is None else jam
        jam = P_JAM * self.G_jam[acts[:, None, :], rx[None]] * jammed[acts][:, None]
        r = rate(signal / (NOISE + interference + jam))
        return r if per_tx else r.mean(axis=1)

    def sensing(self, ch):
        """Interference plus noise on every channel at each network (n, C), averaged over its
        radios and the transmissions of the step."""
        jam = self.jammed()
        I = np.full((self.n, C), NOISE)
        for k in range(self.n):
            own = np.arange(k * M, (k + 1) * M)
            I[k, jam] += P_JAM * self.G_jam[jam][:, own].mean(axis=1)
            for m in range(self.n):
                if m != k:
                    I[k, ch[m]] += P_TX * self.G[ch[m]][self.tx[:, m][:, None], own[None]].mean()
        return I

    # --- observation
    def _frame(self):
        """Reports of the last step, scaled to [-1, 1]."""
        inr_db = 10 * np.log10(self.last_I / NOISE)
        if self.noise_db > 0:
            inr_db = inr_db + self.noise_rng.normal(0.0, self.noise_db, inr_db.shape)
        used = np.zeros((self.n, C))
        own_db = np.zeros(self.n)
        if self.prev_ch is not None:
            used[np.arange(self.n), self.prev_ch] = 1.0
            own_db = inr_db[np.arange(self.n), self.prev_ch]
        inr = lambda x: np.clip(x / 30 - 1, -1, 1)  # 0 dB -> -1, 60 dB -> +1
        r = 2 * self.last_rates / R_MAX - 1
        if self.sense == "all":
            parts = [inr(inr_db).ravel(), used.ravel(), r]
        else:
            parts = [used.ravel(), inr(own_db), r]
        return np.concatenate(parts).astype(np.float32)

    def decode(self, obs):
        """From the newest report: the channel each network used (-1 before the first step), the
        interference in dB on that channel, and on every channel (None with own-channel sensing)."""
        n, f = self.n, obs[-self.frame_size:]
        if self.sense == "all":
            inr_all = (f[: n * C].reshape(n, C) + 1) * 30
            used = f[n * C: 2 * n * C].reshape(n, C)
        else:
            inr_all = None
            used = f[: n * C].reshape(n, C)
        ch = np.where(used.any(axis=1), used.argmax(axis=1), -1)
        if self.sense == "all":
            own_db = np.where(ch >= 0, inr_all[np.arange(n), np.maximum(ch, 0)], 0.0)
        else:
            own_db = (f[n * C: n * C + n] + 1) * 30
        return ch, own_db, inr_all

    # --- gym interface
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        r = RADIUS_M * np.sqrt(rng.random(self.n * M))
        th = 2 * np.pi * rng.random(self.n * M)
        self.offsets = np.stack([r * np.cos(th), r * np.sin(th)], axis=-1)
        self.u_static = rng.random()  # where A stands when it does not move
        self.jam_start = int(rng.integers(C))
        # Separate generators, so that the policies, measurement errors, layouts and jammer
        # jumps do not change the other random draws of an episode
        s = int(rng.integers(2 ** 31))
        self.policy_rng = np.random.default_rng(s)
        self.noise_rng = np.random.default_rng([s, 1])
        if self.random_layout:
            self.others, self.path, self.jam_pos = random_layout(np.random.default_rng([s, 3]))
        if self.random_jammer:  # every dwell, a random other channel than the one before
            jumps = np.random.default_rng([s, 2]).integers(1, C, self.episode_len // JAM_DWELL + 2)
            self.jam_seq = (self.jam_start + np.concatenate([[0], np.cumsum(jumps)])) % C
        self.X = np.zeros((C, self.n * M, self.n * M))
        self.X_jam = np.zeros((C, self.n * M))
        if self.fading:  # each link starts its fading blocks at its own step
            self.fade_phase = rng.integers(FADE_BLOCK, size=self.X.shape)
            self.fade_phase_jam = rng.integers(FADE_BLOCK, size=self.X_jam.shape)
        self.t = 0
        self.prev_ch = None
        self.last_I = np.full((self.n, C), NOISE)
        self.last_rates = np.zeros(self.n)
        self._fade(first=True)
        self._update_gains()
        self._draw_links()
        self.frames = deque([self._frame()] * self.history, maxlen=self.history)
        return np.concatenate(self.frames), {}

    def step(self, action):
        ch = self.actions[action]
        tx_rates = self.rates(ch[None], per_tx=True)[0]  # (S, n)
        rates = tx_rates.mean(axis=0)
        info = {"tx_rates": tx_rates, "utility": float(utility(rates)), "channels": ch}
        self.last_I, self.last_rates, self.prev_ch = self.sensing(ch), rates, ch
        self.t += 1
        self._fade()
        self._update_gains()
        self._draw_links()
        self.frames.append(self._frame())
        truncated = self.t >= self.episode_len
        return np.concatenate(self.frames), info["utility"] / self.n, False, truncated, info

    def all_utilities(self):
        """Log sum rate of every allocation in the next step (C**n,)."""
        return utility(self.rates(self.actions))

    def expected_oracle_action(self):
        """Best allocation on average over EXPECT_DRAWS draws of which radios transmit. Knows the
        positions, the fading and the jammed channel; with the random jammer, in a step where it
        jumps, also averages over the channels it may jump to."""
        pair = self.policy_rng.random((EXPECT_DRAWS * S, self.n, M)).argsort(axis=-1)[..., :2]
        pair = pair + np.arange(self.n)[:, None] * M
        links = (pair[..., 0], pair[..., 1])
        if self.random_jammer and self.t > 0 and self.t % JAM_DWELL == 0:
            before = self.jam_seq[self.t // JAM_DWELL - 1]
            jams = [np.arange(C) == c for c in range(C) if c != before]
        else:
            jams = [None]
        u = 0.0
        for jam in jams:
            r = self.rates(self.actions, per_tx=True, links=links, jam=jam)
            r = r.reshape(len(self.actions), EXPECT_DRAWS, S, self.n).mean(axis=2)
            u = u + utility(r).mean(axis=1) / len(jams)
        return int(np.argmax(u))


# ------------------------------------------------------------------ reference policies (Table 4.1)
def _action_of(env, ch):
    return int(np.ravel_multi_index(tuple(ch), (C,) * env.n))


def random_allocation(obs, env):
    return int(env.policy_rng.integers(len(env.actions)))


_FIXED = {}


def fixed_plan_action(scenario, episodes=5, seed=777):
    """The single allocation with the highest log sum rate over separate episodes."""
    if scenario not in _FIXED:
        env = Coexistence(scenario)
        total = np.zeros(len(env.actions))
        for ep in range(episodes):
            env.reset(seed=seed + ep)
            done = False
            while not done:
                total += env.all_utilities()
                done = env.step(0)[3]
        _FIXED[scenario] = int(np.argmax(total))
    return _FIXED[scenario]


def fixed_frequency_plan(obs, env):
    return fixed_plan_action(env.scenario)


def least_interference(obs, env):
    """In turn from A, each network takes the least used channel with the lowest interference
    it measured in the last step. Needs all channels measured."""
    _, _, inr = env.decode(obs)
    count, ch = np.zeros(C), []
    for k in range(env.n):
        free = np.flatnonzero(count == count.min())
        ch.append(int(free[np.argmin(inr[k, free])]))
        count[ch[-1]] += 1
    return _action_of(env, ch)


def reactive_hopping(obs, env):
    """A network stays until its own channel is above HOP_DB, then moves to a random other
    channel among the least used."""
    used, own_db, _ = env.decode(obs)
    if used[0] < 0:
        return _action_of(env, [k % C for k in range(env.n)])
    ch = [int(c) for c in used]
    for k in range(env.n):
        if own_db[k] > HOP_DB:
            count = np.bincount(np.delete(ch, k), minlength=C)
            count[ch[k]] = 10 ** 6
            ch[k] = int(env.policy_rng.choice(np.flatnonzero(count == count.min())))
    return _action_of(env, ch)


def expected_oracle(obs, env):
    return env.expected_oracle_action()


def oracle(obs, env):
    """Best allocation for the actual transmissions of the next step."""
    return int(np.argmax(env.all_utilities()))


def reference_policies(sense):
    rules = {"random allocation": random_allocation, "fixed frequency plan": fixed_frequency_plan}
    if sense == "all":
        rules["least interference"] = least_interference
    rules["reactive hopping"] = reactive_hopping
    return rules


# ------------------------------------------------------------------ evaluation
def evaluate(policy, cfg, episodes=TEST_EPISODES, seed=TEST_SEED):
    """Run a policy on fixed test episodes. cfg: the keyword arguments of Coexistence."""
    env = Coexistence(**cfg)
    U, tx, switches = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, prev = False, None
        U.append([]), tx.append([])
        while not done:
            obs, _, _, done, info = env.step(policy(obs, env))
            U[-1].append(info["utility"])
            tx[-1].append(info["tx_rates"])
            if prev is not None:
                switches.append((info["channels"] != prev).mean())
            prev = info["channels"]
    U, tx = np.array(U), np.array(tx)       # (episodes, steps), (episodes, steps, S, n)
    kbps = tx.mean(axis=2) * BW_HZ / 1e3    # rate of each network in each step
    failed = tx < OUTAGE_RATE
    return {"utility": float(U.mean()),
            "episode_utility": U.mean(axis=1).tolist(),
            "outage": float(failed.mean()),
            "weakest_outage": float(failed.mean(axis=(0, 1, 2)).max()),
            "weakest_kbps": float(kbps.min(axis=2).mean()),
            "sum_kbps": float(kbps.sum(axis=2).mean()),
            "switches": float(np.mean(switches))}


def expected_oracle_results(scenario, episodes=TEST_EPISODES, seed=TEST_SEED):
    """The expected oracle on the test episodes. It takes a few minutes and depends only on the
    scenario and the episodes, so the result is kept in results/expected_oracle/."""
    path = RESULTS / "expected_oracle" / f"{scenario}_e{episodes}_s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    r = evaluate(expected_oracle, dict(scenario=scenario), episodes, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r))
    return r


def add_performance(results, scenario, episodes=TEST_EPISODES, seed=TEST_SEED):
    """Performance (4.1): random allocation 0, expected oracle 1, also per episode."""
    eo = expected_oracle_results(scenario, episodes, seed)
    full = results.pop("oracle", None)
    results["expected oracle"] = eo
    if full is not None:
        results["oracle"] = full
    lo, hi = results["random allocation"], eo
    for r in results.values():
        r["performance"] = (r["utility"] - lo["utility"]) / (hi["utility"] - lo["utility"])
        if len(r.get("run_utility", [])) > 1:  # spread between the runs (seeds)
            r["performance_sd"] = float(np.std(np.array(r["run_utility"]) - lo["utility"], ddof=1)
                                        / (hi["utility"] - lo["utility"]))
        r["episode_performance"] = ((np.array(r["episode_utility"]) - lo["episode_utility"])
                                    / np.subtract(hi["episode_utility"], lo["episode_utility"])).tolist()
    return results


def print_table(results, per_episode=False):
    head = (f"{'policy':<26}{'performance':>14}{'outage':>9}{'weakest-network':>17}"
            f"{'weakest network':>17}{'switches':>10}")
    sub = f"{'':<26}{'':>14}{'':>9}{'outage':>17}{'kbit/s':>17}{'':>10}"
    if per_episode:
        head, sub = head + f"{'per episode':>16}", sub + f"{'lowest-highest':>16}"
    print(head + "\n" + sub)
    for name, r in results.items():
        perf = f"{r['performance']:.2f}" + (f" ± {r['performance_sd']:.2f}" if "performance_sd" in r else "")
        line = (f"{name:<26}{perf:>14}{r['outage']:>9.1%}{r['weakest_outage']:>17.1%}"
                f"{r['weakest_kbps']:>17.1f}{r['switches']:>10.1%}")
        if per_episode:
            e = r["episode_performance"]
            line += f"{min(e):>8.2f} to {max(e):.2f}"
        print(line)


# ------------------------------------------------------------------ learning agents
def dqn_policy(model, margin=0.0):
    """Greedy DQN. With a hysteresis margin, among the allocations whose Q-value is within the
    margin of the highest, the one that switches the fewest networks (then the highest Q)."""
    if margin == 0:
        return lambda obs, env: int(model.predict(obs, deterministic=True)[0])
    import torch

    def act(obs, env):
        with torch.no_grad():
            q = model.q_net(torch.as_tensor(obs[None]))[0].numpy()
        if env.prev_ch is None:
            return int(q.argmax())
        near = np.flatnonzero(q >= q.max() - margin)
        changes = (env.actions[near] != env.prev_ch).sum(axis=1)
        fewest = near[changes == changes.min()]
        return int(fewest[np.argmax(q[fewest])])
    return act


def train_dqn(cfg, steps, seed):
    """Train DQN; record the training reward and the greedy policy on the EVAL episodes."""
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    n = SCENARIOS[cfg["scenario"]]["networks"]

    class LearningCurve(BaseCallback):
        def __init__(self):
            super().__init__()
            self.train, self.evals, self.next_eval = [], [], 0

        def _test(self):
            r = evaluate(dqn_policy(self.model), cfg, EVAL_EPISODES, EVAL_SEED)
            self.evals.append((self.num_timesteps, r["utility"]))
            self.next_eval += EVAL_EVERY

        def _on_training_start(self):
            self._test()

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:  # log sum rate per step of a finished training episode
                    self.train.append((self.num_timesteps, n * info["episode"]["r"] / info["episode"]["l"]))
            if self.num_timesteps >= self.next_eval:
                self._test()
            return True

    env = make_vec_env(Coexistence, n_envs=4, seed=seed, env_kwargs=cfg)
    model = DQN("MlpPolicy", env, learning_rate=1e-4, buffer_size=100_000,
                learning_starts=LEARNING_STARTS, batch_size=128, gamma=GAMMA_RL, train_freq=4,
                target_update_interval=2_000, exploration_fraction=EXPLORE_FRACTION,
                exploration_final_eps=EXPLORE_FINAL, policy_kwargs=dict(net_arch=[128, 128]),
                seed=seed, verbose=0)
    curve = LearningCurve()
    model.learn(total_timesteps=steps, callback=curve)
    return model, curve


def tabular_state(obs, env):
    """The channel of each network and every measurement in three levels (INR_LEVELS_DB)."""
    ch, own_db, inr_all = env.decode(obs)
    levels = np.digitize(inr_all if inr_all is not None else own_db, INR_LEVELS_DB)
    return tuple(int(c) for c in ch) + tuple(int(x) for x in levels.ravel())


class TabularPolicy:
    """Greedy policy of a Q-table; random in unvisited states. Counts the unvisited states met."""

    def __init__(self, n_actions):
        self.Q, self.n_actions = {}, n_actions
        self.seen = self.total = 0

    def __call__(self, obs, env):
        q = self.Q.get(tabular_state(obs, env))
        self.total += 1
        if q is None:
            return int(env.policy_rng.integers(self.n_actions))
        self.seen += 1
        return int(env.policy_rng.choice(np.flatnonzero(q == q.max())))


def train_tabular(cfg, steps, seed):
    """Tabular Q-learning with the observation, reward, discount and exploration of DQN."""
    env = Coexistence(**cfg)
    policy = TabularPolicy(len(env.actions))
    Q, rng = policy.Q, np.random.default_rng(seed)
    curve = SimpleNamespace(train=[], evals=[])
    t, episode, next_eval = 0, 0, 0
    while t < steps:
        obs, _ = env.reset(seed=seed * 100_000 + episode)
        episode += 1
        s, done, total = tabular_state(obs, env), False, 0.0
        while not done and t < steps:
            if t >= next_eval:
                curve.evals.append((t, evaluate(policy, cfg, EVAL_EPISODES, EVAL_SEED)["utility"]))
                next_eval += EVAL_EVERY
            eps = max(EXPLORE_FINAL, 1 - (1 - EXPLORE_FINAL) * t / (EXPLORE_FRACTION * steps))
            q = Q.setdefault(s, np.zeros(len(env.actions)))
            a = (int(rng.integers(len(q))) if rng.random() < eps
                 else int(rng.choice(np.flatnonzero(q == q.max()))))
            obs, reward, _, done, info = env.step(a)
            s_next = tabular_state(obs, env)
            q_next = Q.get(s_next)
            # Bootstrap also at the end of an episode, which only ends because time is up
            q[a] += ALPHA_TAB * (reward + GAMMA_RL * (0.0 if q_next is None else q_next.max()) - q[a])
            s, t, total = s_next, t + 1, total + info["utility"]
        curve.train.append((t, total / env.t))
    curve.evals.append((t, evaluate(policy, cfg, EVAL_EPISODES, EVAL_SEED)["utility"]))
    return policy, curve


# ------------------------------------------------------------------ command line
def config(a):
    return dict(scenario=a.scenario, sense=a.sense, history=a.history, noise_db=a.noise_db)


def run_name(cfg, learner, steps, seed):
    return (f"{cfg['scenario']}_{cfg['sense']}_h{cfg['history']}"
            + (f"_noise{cfg['noise_db']:g}dB" if cfg["noise_db"] else "")
            + ("_tabular" if learner == "tabular" else "")
            + (f"_{steps // 1000}k" if steps != 100_000 else "")
            + f"_seed{seed}")


def cmd_train(a):
    cfg = config(a)
    folder = RESULTS / run_name(cfg, a.learner, a.steps, a.seed)
    print(f"Training {a.learner} on {folder.name} for {a.steps} steps ...", flush=True)
    if a.learner == "dqn":
        model, curve = train_dqn(cfg, a.steps, a.seed)
        name, policy = "DQN", dqn_policy(model)
    else:
        policy, curve = train_tabular(cfg, a.steps, a.seed)
        name = "tabular Q-learning"
        policy.seen = policy.total = 0  # count unvisited states in the test episodes only
    print("Testing ...", flush=True)
    res = {p: evaluate(pol, cfg) for p, pol in reference_policies(a.sense).items()}
    res[name] = evaluate(policy, cfg)
    res["oracle"] = evaluate(oracle, cfg)
    add_performance(res, a.scenario)
    print_table(res, per_episode=SCENARIOS[a.scenario].get("random_layout", False))

    summary = {"config": {**cfg, "learner": a.learner, "steps": a.steps, "seed": a.seed},
               "learned": name, "results": res,
               "learning_curve": {"train": curve.train, "evals": curve.evals,
                                  "random": evaluate(random_allocation, cfg, EVAL_EPISODES, EVAL_SEED)["utility"],
                                  "expected oracle": expected_oracle_results(a.scenario, EVAL_EPISODES,
                                                                             EVAL_SEED)["utility"]}}
    if a.learner == "tabular":
        n = SCENARIOS[a.scenario]["networks"]
        summary["tabular"] = {"states_visited": len(policy.Q),
                              "states_possible": C ** n * 3 ** (n * C if a.sense == "all" else n),
                              "unseen_at_test": 1 - policy.seen / policy.total}
        print(f"\nTabular Q visited {len(policy.Q)} of {summary['tabular']['states_possible']} "
              f"states; {summary['tabular']['unseen_at_test']:.1%} of the test steps were in an "
              "unvisited state")
    folder.mkdir(parents=True, exist_ok=True)
    if a.learner == "dqn":
        model.save(folder / "dqn_model")
    (folder / "results.json").write_text(json.dumps(summary, indent=1))
    print(f"\nSaved in {folder}")


def _test_one(job):
    run, cfg, margin = job
    import torch
    from stable_baselines3 import DQN

    torch.set_num_threads(1)
    model = DQN.load(Path(run) / "dqn_model.zip", device="cpu")
    return evaluate(dqn_policy(model, margin), cfg)


def mean_over_runs(rs):
    out = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k != "episode_utility"}
    out["episode_utility"] = np.mean([r["episode_utility"] for r in rs], axis=0).tolist()
    out["run_utility"] = [r["utility"] for r in rs]
    return out


def cmd_test(a):
    """Test trained DQN runs on another scenario or with hysteresis margins; mean over the runs."""
    from concurrent.futures import ProcessPoolExecutor
    from glob import glob

    runs = sorted(glob(a.run))
    if not runs:
        raise SystemExit(f"no run folder matches {a.run}")
    configs = {json.dumps({k: v for k, v in json.loads((Path(r) / "results.json").read_text())
                           ["config"].items() if k in ("scenario", "sense", "history", "noise_db")})
               for r in runs}
    if len(configs) > 1:
        raise SystemExit("the runs were trained with different settings")
    run = json.loads(configs.pop())
    scenario = a.scenario or run["scenario"]
    cfg = {**run, "scenario": scenario}
    print(f"Testing {len(runs)} run(s) trained on {run['scenario']} on {scenario} ...", flush=True)
    jobs = [(r, cfg, m) for m in a.margin for r in runs]
    with ProcessPoolExecutor(a.jobs) as pool:
        out = list(pool.map(_test_one, jobs))
    res = {p: evaluate(pol, cfg) for p, pol in reference_policies(cfg["sense"]).items()}
    for i, margin in enumerate(a.margin):
        name = f"DQN, margin {margin:g}" if len(a.margin) > 1 or margin else "DQN"
        res[name] = mean_over_runs(out[i * len(runs):(i + 1) * len(runs)])
    add_performance(res, scenario)
    print_table(res, per_episode=SCENARIOS[scenario].get("random_layout", False))


def cmd_references(a):
    cfg = config(a)
    res = {p: evaluate(pol, cfg) for p, pol in reference_policies(a.sense).items()}
    res["oracle"] = evaluate(oracle, cfg)
    add_performance(res, a.scenario)
    print_table(res, per_episode=SCENARIOS[a.scenario].get("random_layout", False))


def cmd_summary(a):
    """Mean over the seeds of every trained configuration in results/."""
    groups = {}
    for f in sorted(RESULTS.glob("*/results.json")):
        groups.setdefault(f.parent.name.rsplit("_seed", 1)[0], []).append(json.loads(f.read_text()))
    print(f"{'configuration':<36}{'seeds':>6}{'performance':>16}{'best rule':>11}{'outage':>9}"
          f"{'weakest-net. outage':>21}{'switches':>10}")
    for name, runs in groups.items():
        rs = [r["results"][r["learned"]] for r in runs]
        p = np.array([r["performance"] for r in rs])
        sd = p.std(ddof=1) if len(p) > 1 else 0.0
        best = max(v["performance"] for k, v in runs[0]["results"].items()
                   if k in ("fixed frequency plan", "least interference", "reactive hopping"))
        mean = lambda k: np.mean([r[k] for r in rs])
        print(f"{name:<36}{len(p):>6}{p.mean():>10.2f} ± {sd:.2f}{best:>11.2f}{mean('outage'):>9.1%}"
              f"{mean('weakest_outage'):>21.1%}{mean('switches'):>10.1%}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the ± in the tables, also when piped on Windows
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    def scenario_args(q, default="jammer"):
        q.add_argument("--scenario", choices=list(SCENARIOS), default=default)
        q.add_argument("--sense", choices=["all", "own"], default="all",
                       help="measure every channel, or only the channel each network used")
        q.add_argument("--history", type=int, default=1, help="reports of the last H steps")
        q.add_argument("--noise-db", type=float, default=0.0,
                       help="standard deviation (dB) of the error on every measurement")

    q = sub.add_parser("train", help="train an agent and test it against the reference policies")
    scenario_args(q)
    q.add_argument("--learner", choices=["dqn", "tabular"], default="dqn")
    q.add_argument("--steps", type=int, default=100_000)
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(func=cmd_train)

    q = sub.add_parser("test", help="test a trained DQN on another scenario or with hysteresis")
    q.add_argument("run", help="folder of a DQN run in results/, or a pattern such as "
                               "'results/jammer_all_h1_seed*' for the mean over the seeds")
    q.add_argument("--scenario", choices=list(SCENARIOS), help="default: the training scenario")
    q.add_argument("--margin", type=float, nargs="+", default=[0.0], help="hysteresis margins")
    q.add_argument("--jobs", type=int, default=4, help="evaluations at the same time")
    q.set_defaults(func=cmd_test)

    q = sub.add_parser("references", help="test only the reference policies")
    scenario_args(q)
    q.set_defaults(func=cmd_references)

    q = sub.add_parser("summary", help="mean over the seeds of every run in results/")
    q.set_defaults(func=cmd_summary)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
