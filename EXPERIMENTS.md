# Experiments explained

Every one of the 17 iterations tried something different. This file walks through each, in order, answering: what changed, why, and what happened. The comparative table is at the bottom.

## Shared setup

- **Dataset**: 200 episodes × 1200 steps = 240,000 transitions. 55% expert, 25% noisy expert, 20% random. Collected headlessly by `collect_data.py` (see [`HEADLESS_DATA.md`](HEADLESS_DATA.md)).
- **World model**: trained once (iter 1) by `train_world_model.py`. Six components — encoder, decoder, action encoder, transition, reward head, position head. All later experiments that use the WM use the same frozen checkpoint (`checkpoints/world_model_best.pt`).
- **Reward function**: defined in `environment.py:SquareTrackEnvV4.step`. Dense checkpoint-based reward: +10 per new checkpoint in the correct direction, +50 lap bonus at 75% checkpoint coverage, −5 backtrack, −0.05/step time penalty, −1.0/step off-track, −5 terminal out-of-bounds.
- **Evaluation**: 5 real-sim episodes of up to 2000 steps, starting on-tape. Report mean cumulative reward and total laps across the 5 episodes.

---

## Iter 1 — Train the VAE world model

- **Script**: `train_world_model.py`
- **Approach**: supervised training of all six WM components on 240K real transitions.
- **Loss**: `L_recon + L_next + 0.1·L_reward + 0.1·L_position + β·(KL_enc + KL_trans)` — reconstruction MSE on current and next image, MSE on reward, MSE on predicted (x, z, heading), and two KL terms with β annealed from 1e-4 to 1e-3.
- **Output**: `checkpoints/world_model_best.pt` (~57 MB). Reused by iters 4, 9–17.

## Iter 2 — BC v1, raw-pixel CNN

- **Script**: `train_bc.py`
- **World model**: not used at all.
- **Model**: NatureCNN backbone (1.1M params) → MLP → action.
- **Training**: all 240K transitions, MSE vs recorded action, 50 epochs.
- **Result**: **220 reward, 5 laps**. Baseline.
- **Lesson**: the random/noisy 45% of data teaches the policy bad habits.

## Iter 3 — BC v2, expert-only + longer training

- **Script**: `train_bc_v2.py`
- **Change**: keep only expert-controller episodes. 100 epochs.
- **Result**: **222 reward, 8 laps**. Marginal.
- **Lesson**: cleaner data helps a little; bigger gains are elsewhere.

## Iter 4 — PPO in dream (reward head)

- **Script**: `train_policy.py`
- **World model**: full — encoder + transition + reward head used as an imagined environment (see `dream_env.py`).
- **Policy**: PPO MlpPolicy. State = z (256-dim).
- **Training**: 500,000 dream steps (~3,900 imagined episodes).
- **Result**: **−482 reward, 0 laps**. Dream reward looked great (~10 per step). Real-sim reward collapsed.
- **Lesson**: classic reward hacking — PPO found z values that maximised the reward head without corresponding to real track progress.

## Iter 5 — BC v3, action-speed boost ×1.4

- **Script**: `train_bc_v3.py`
- **Change**: multiply expert v_x and ω by 1.4 before imitation loss.
- **Result**: **1124 reward, 30 laps**. Huge jump.
- **Lesson**: the expert was conservative; the policy drives faster safely.

## Iter 6 — BC v4, max v_x + ω×1.5

- **Script**: `train_bc_v4.py`
- **Change**: set v_x to MAX_VX on every transition, boost ω by 1.5.
- **Result**: **1522 reward, 40 laps**.
- **Lesson**: full-throttle BC dominates on this track geometry.

## Iter 7 — BC v5, adaptive corner speed

- **Script**: `train_bc_v5.py`
- **Change**: scale v_x down when |ω| is large (brake in corners), ω×1.7.
- **Result**: **1432 reward, 35 laps**. Slightly worse than iter 6.
- **Lesson**: adaptive rule hurt more than it helped here.

## Iter 8 — BC v6, bigger CNN + early stopping

- **Script**: `train_bc_v6.py`
- **Change**: larger CNN (1.38M params), dropout, early stopping.
- **Result**: **1528 reward, 40 laps**. Best raw-pixel BC.
- **Lesson**: capacity returns are flat past iter 6.

## Iter 9 — PPO in dream with position-head reward

- **Script**: `iter9_pos_reward_dream.py`
- **Change from iter 4**: replace the hackable reward head with an analytic reward computed from the position head's predicted (x, z, heading): forward progress + tape distance.
- **Result**: **−230 reward, 0 laps**. Less catastrophic, still fails.
- **Lesson**: fixing the reward surrogate does not fix transition-model drift. The policy still wanders into regions the WM's transition cannot model well.

## Iter 10 — Latent BC (z → action)

- **Script**: `iter10_latent_bc.py`
- **World model**: frozen encoder only.
- **Policy**: `LatentBCPolicy` — MLP 256 → 256 → 128 → 64 → 3 with tanh. ~100K params.
- **Training**: expert-only + forward-only transitions, MSE vs action, 60 epochs.
- **Result**: **1504 reward, 39 laps**.
- **Lesson**: the WM's latent is as informative as raw pixels for BC, at 1/65th the input size.

## Iter 11 — BC warm-start + PPO fine-tune in dream

- **Script**: `iter11_bc_ppo.py`
- **Idea**: start PPO from iter 10 so it begins with a good policy, then fine-tune in the dream environment.
- **Result**: **−2044 reward, 0 laps**. PPO actively destroyed the policy.
- **Lesson**: even starting from a good policy, gradient updates in a broken reward landscape destroy it. PPO-in-dream is not recoverable with this world model.

## Iter 12 — Lookahead latent BC

- **Script**: `iter12_lookahead_bc.py`
- **Idea**: give the policy `z_t` plus 5-step-ahead predicted z under a default "drive forward" action.
- **Result**: **1077 reward, 32 laps**. Worse than plain latent BC.
- **Lesson**: 5-step WM prediction is noisy and adds confusion, not information.

## Iter 13 — Position-only BC

- **Script**: `iter13_pos_only_bc.py`
- **Idea**: use only the 3-dim predicted (x, z, heading) as policy input.
- **Result**: **−1889 reward, 0 laps**.
- **Lesson**: position alone is insufficient — the policy cannot see tape or checkpoints without appearance.

## Iter 14 — z + position BC (best overall)

- **Script**: `iter14_z_plus_pos_bc.py`
- **Policy input**: `[z_t (256) || predicted position (3)]` → MLP 259 → 256 → 128 → 64 → 3.
- **Training**: expert-only forward, v_x = MAX_VX, ω×1.5, MSE, 60 epochs.
- **Result**: **1524 reward, 40 laps. Best of all 17 iterations.**
- **Lesson**: the WM contributes two useful signals — compact appearance (z) and explicit spatial state (position). Combining them beats either alone, and beats everything else in this study.

## Iter 15 — MPC with reward-head scoring

- **Script**: `iter15_mpc.py`
- **No training**. Uses iter 10 BC as a prior. At every real step, samples 64 action sequences of length 8 around the BC's suggestion, rolls each through the WM transition, scores with the reward head, picks the best, executes only the first action.
- **Result**: **924 reward, 29 laps**.
- **Lesson**: planning works, but reward-head noise limits it.

## Iter 16 — MPC with position-head scoring

- **Script**: `iter16_mpc_pos.py`
- **Change from iter 15**: replace reward-head scoring with analytic reward on position-head outputs (forward progress + tape distance + off-track penalty).
- **Result**: **1165 reward, 31 laps**. Best of the MPC family.
- **Lesson**: same trick that partially fixed iter 9's training partially fixes iter 15's planning. Still loses to iter 14's plain BC.

## Iter 17 — z + pos BC on 600 episodes

- **Script**: `iter17_more_data_bc.py`
- **Change**: triple the training data to 600 episodes.
- **Result**: not completed in the reference run — summary missing.

---

## Comparative table

| # | Approach | Data | Input | Training | WM role | Reward | Laps |
|---|----------|------|-------|----------|---------|-------:|-----:|
| 1 | Train VAE world model | 240K | o_t, a_t, r_t, pos_t | MSE + KL supervised | target | — | — |
| 2 | BC v1 raw-pixel | all 240K | image | MSE | none | 220 | 5 |
| 3 | BC v2 expert-only | expert | image | MSE | none | 222 | 8 |
| 4 | PPO in dream (reward head) | 500K imagined | z | PPO | full simulator | −482 | 0 |
| 5 | BC v3 speed×1.4 | expert, aug | image | MSE | none | 1124 | 30 |
| 6 | BC v4 max v_x | expert, aug | image | MSE | none | 1522 | 40 |
| 7 | BC v5 adaptive | expert, aug | image | MSE | none | 1432 | 35 |
| 8 | BC v6 bigger CNN | expert, aug | image | MSE | none | 1528 | 40 |
| 9 | PPO in dream (pos reward) | 500K imagined | z | PPO | simulator + pos | −230 | 0 |
| 10 | Latent BC | expert fwd | z | MSE | encoder | 1504 | 39 |
| 11 | BC→PPO in dream | real+imagined | z | BC then PPO | full simulator | −2044 | 0 |
| 12 | Lookahead BC | expert | z + z_{t+5} + pos | MSE | encoder + transition + pos | 1077 | 32 |
| 13 | Position-only BC | expert | pos (3) | MSE | encoder + pos | −1889 | 0 |
| **14** | **z + pos BC (best)** | **expert fwd** | **z + pos (259)** | **MSE** | **encoder + pos** | **1524** | **40** |
| 15 | MPC (reward head) | none (plan) | z (at inference) | — | full WM @ inference | 924 | 29 |
| 16 | MPC (pos reward) | none (plan) | z (at inference) | — | encoder + transition + pos | 1165 | 31 |
| 17 | z+pos BC on 600 eps | 720K | z + pos | MSE | encoder + pos | — | — |

## Glossary

- **BC** — Behavior Cloning. Supervised learning on (observation, expert_action) pairs.
- **PPO** — Proximal Policy Optimization. Reinforcement learning algorithm.
- **MPC** — Model Predictive Control. Plan by simulating candidate futures in a learned model at inference time. No policy is trained.
- **WM** — World Model. Neural net that predicts next observation and reward given current observation + action.
- **VAE** — Variational Autoencoder. Probabilistic encoder-decoder regularised to a Gaussian prior.
- **z** — the 256-dim latent vector output by the WM encoder.
- **(x, z, heading)** — ground-plane pose: x and z are horizontal coordinates (the sim uses Y-up, so the ground is the X–Z plane), heading is yaw angle. Not 3D xyz.
- **KL** — Kullback–Leibler divergence. Pulls the encoder's output distribution toward a standard Gaussian prior.
- **MSE** — Mean Squared Error.
- **Reward hacking** — policy exploits a learned reward model that does not match the real reward. The failure mode of iters 4 and 11.
