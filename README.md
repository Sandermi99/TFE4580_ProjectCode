# Reinforcement learning for wireless coexistence

Simulation code for the specialization project *Reinforcement learning for wireless coexistence*
(Department of Electronic Systems, NTNU, 2026). Four radio networks share three channels, and a
central agent gives each network a channel every two seconds. The agent sees only the
interference and data rates the networks report. A deep Q-network (DQN) is trained to choose the
allocation, and it is compared with rule-based policies and with an oracle.

All the code is in [`coexistence.py`](coexistence.py). The section, table and figure numbers
below refer to the report.

## Model

**Networks and scenario (Section 3.1).** Each network has ten radios, placed at random within
300 m of its centre. Networks B, C and D stand still on a triangle with 700 m sides. Network A
walks at 1.5 m/s along a 2.4 km path through the triangle. One pass is an episode of 800
decisions, 2 s apart.

**Propagation and jamming (Section 3.2).** The gain between two radios is the log-distance path
loss (40 dB at 1 m, exponent 3.5) times Rayleigh block fading. The fading is drawn independently
for every pair of radios and every channel, and held for ten decisions. The jammer stands 700 m
south of B and D, transmits at 45 dBm and stays on a channel for two decisions. The sweep jammer
then moves to the next channel. The random jammer moves to a random other channel.

**Channels and transmissions (Section 3.3).** There are three orthogonal 25 kHz channels. In each
decision step, every network makes five transmissions, each from a random radio to another radio
in the same network. The s-th transmissions of networks on the same channel interfere with each
other.

**Rate and reward (Section 3.4).** The rate of a transmission follows the modified Shannon formula
of Mogensen et al. (β = 0.75, Γ = 1.25 dB, capped at 3.98 bit/s/Hz). The rate of a network is the
mean over its transmissions. The reward is the log sum rate, the sum over the networks of
log(R + 0.01).

**Reports (Section 3.5).** After each step every network reports the channel it used, its rate,
and the interference plus noise it measured.

- With wideband sensing (`--sense all`), each network measures every channel.
- With own-channel sensing (`--sense own`), each network measures only the channel it used.
- `--history H` gives the agent the reports of the last H steps.
- `--noise-db S` adds a normally distributed error (in dB) with standard deviation S to every
  measurement.

The agent never sees the positions, the fading or the jammer.

All parameter values are at the top of `coexistence.py` and in Appendix A of the report.

## Scenarios and policies

| `--scenario`     | Networks | Network A | Fading | Jammer                              |
|------------------|----------|-----------|--------|-------------------------------------|
| `two-networks`   | 2        | still     | no     | no                                  |
| `static`         | 4        | still     | no     | no                                  |
| `moving`         | 4        | moves     | no     | no                                  |
| `fading`         | 4        | moves     | yes    | no                                  |
| `jammer`         | 4        | moves     | yes    | sweep                               |
| `random-jammer`  | 4        | moves     | yes    | random                              |
| `random-layouts` | 4        | moves     | yes    | sweep, new random layout every episode |

In `static` and `two-networks`, network A stands at a random point on its path. `random-layouts`
draws B, C, D, the path of A and the jammer position at random, as described in Appendix C.

The agent is compared with these policies (Table 4.1, Appendix C):

- **Random allocation**: uniform over the 81 allocations.
- **Fixed frequency plan**: the single best allocation over five separate episodes.
- **Least interference**: in turn, each network takes the least used channel with the lowest
  measured interference.
- **Reactive hopping**: a network changes channel when its own interference exceeds 20 dB over
  the noise.
- **Expected oracle**: knows the positions, the fading and the jammer, and averages over 20 draws
  of which radios transmit.
- **Oracle**: also knows which radios transmit.

**Performance** is (U − U_random) / (U_expected oracle − U_random). U is the log sum rate averaged
over the 20 test episodes, so random allocation scores 0 and the expected oracle scores 1.

The other measures are:

- **Outage**: the share of transmissions below 16 kbit/s.
- **Weakest-network outage**: the outage of the network with the most outage.
- **Weakest network**: the mean rate of the weakest network in each step.
- **Switches**: the share of networks that change channel per step.

## Installation

Python 3.13 with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Running the experiments

```
python coexistence.py train      [--scenario S] [--sense all|own] [--history H] [--noise-db X]
                                 [--learner dqn|tabular] [--steps N] [--seed K]
python coexistence.py test       RUN_FOLDER_OR_PATTERN [--scenario S] [--margin M ...]
python coexistence.py references [--scenario S] [--sense all|own] [--noise-db X]
python coexistence.py summary
```

- `train` trains an agent for 100 000 decisions and tests it on the 20 test episodes, together
  with the reference policies. It saves the model and `results.json` in
  `results/<scenario>_<sense>_h<H>[_noise<X>dB][_tabular]_seed<K>/`.
- `test` tests saved DQN runs on another scenario or with hysteresis margins. A pattern such as
  `"results/jammer_all_h1_seed*"` gives the mean over the seeds.
- `summary` prints the mean ± standard deviation over the seeds of every trained configuration.
- The expected oracle takes a few minutes per scenario. It is computed once and kept in
  `results/expected_oracle/`.

The report uses ten seeds (0–9) for every DQN configuration. The exceptions are `two-networks`
and tabular Q-learning, which use three seeds (0–2). One seed of each experiment:

| Experiment (report)                                              | Command |
|------------------------------------------------------------------|---------|
| Increasing scenario complexity (5.2, Fig. 5.1, Tables 5.1, D.1)  | `python coexistence.py train --scenario moving --seed 0` (likewise `two-networks`, `static`, `fading`, `jammer`) |
| Tabular Q-learning (5.2, Table B.2)                              | `python coexistence.py train --scenario jammer --learner tabular --seed 0` |
| Sensing and observation history (5.3, Fig. 5.2a, Table D.2)      | `python coexistence.py train --scenario jammer --sense own --history 4 --seed 0` (sense `all`/`own`, history 1, 4, 8) |
| Sweep and random jamming (5.4, Fig. 5.2b, Table D.2)             | `python coexistence.py train --scenario random-jammer --history 8 --seed 0` (history 1, 4, 8) |
| Unseen network layouts (5.5, Fig. 5.3a, Table D.3)               | train on `jammer` and on `random-layouts`, then `python coexistence.py test "results/jammer_all_h1_seed*" --scenario random-layouts` (and the same for `random-layouts_all_h1_seed*`) |
| Hysteresis on channel switching (5.6, Fig. 5.3b, Table D.4)      | `python coexistence.py test "results/jammer_all_h1_seed*" --margin 0 0.01 0.02 0.05 0.1 0.2` (likewise `moving`) |
| Measurement errors (5.7.1, Table D.5)                            | `python coexistence.py train --scenario jammer --noise-db 3 --seed 0` (3 and 6 dB, history 1 and 4) |

All seeds of one configuration, in bash:

```
for s in 0 1 2 3 4 5 6 7 8 9; do python coexistence.py train --scenario jammer --seed $s; done
```

or in PowerShell:

```
0..9 | ForEach-Object { python coexistence.py train --scenario jammer --seed $_ }
```

The hysteresis margin is measured in Q-values. Q-values are on the scale of the reward, which is
the log sum rate divided by the number of networks. In the experiments, they are between about
2 and 3.

## Notes

- The rate formula is capped at the highest LTE modulation and coding scheme, so the absolute
  rates are optimistic for narrowband radios. The policies are compared by their performance,
  not by absolute rates.
- A run uses its own random generators for the layout, the jammer jumps, the measurement errors
  and the policies. The same test episodes are therefore the same for every policy and setting.
  With the package versions in `requirements.txt` and a given seed, a run gives the same results
  again.
- The figures in the report were made from `results.json` (the `learning_curve` field holds the
  training curves of Fig. 5.1a). The plotting code is not included.
