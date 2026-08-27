# Self-Balancing Robot RL

A two-wheel-leg self-balancing robot, simulated in [MuJoCo](https://mujoco.org/)
and trained with reinforcement learning (PPO) to balance on its two wheels
without falling over.

**Result:** the trained checkpoint in this repo (`sim/checkpoints/best_model.zip`)
survives a full 20-second, 10-seed evaluation with **zero falls on every single
seed** — every test episode ran out the full 10,000-step (20s at 500Hz) cap
without the robot ever tipping past its fall threshold.

Two training pipelines are included:

- **CPU** (`sim/`) — plain [stable-baselines3](https://stable-baselines3.readthedocs.io/)
  PPO, works on any machine, no GPU required. This is what actually produced
  the checkpoint above. Runs at roughly 1,000-1,150 simulated steps/second.
- **GPU** (`gpu_mjlab/`) — the same task ported to [mjlab](https://github.com/mujocolab/mjlab),
  which runs thousands of copies of the simulation in parallel on an NVIDIA
  GPU via MuJoCo-Warp. On a laptop RTX 3050 Ti (4GB) with 4096 parallel
  environments this hit **~105,000-123,000 steps/second** — roughly 40-100x
  the CPU pipeline's throughput. Optional; requires WSL2 + an NVIDIA GPU.

You can use either pipeline independently. The CPU one is the simplest place
to start.

## The robot

A small robot body ("chassis") sits on two independently-driven wheels, each
wheel attached via a leg with its own servo. Concretely:

- **2 wheel motors** — torque-controlled, drive the wheels directly (this is
  what actually keeps the robot upright, the way a Segway balances).
- **2 leg servos** — position-controlled, set the angle of each leg. These
  let the robot shift its effective center of mass, like a person bending
  their knees to catch their balance.
- **1 IMU** (inertial measurement unit) on the chassis, giving orientation
  (quaternion) and angular velocity (gyro).

CAD source (STEP files, one per physical part) is in `cad/`. The simulation
model (`sim/robot.xml` / `gpu_mjlab/src/mjlab_rl/tasks/balance/robot.xml`,
identical) is a MuJoCo MJCF file built from that CAD, with the physical mesh
geometry in the matching `.obj` files next to it.

## Repo structure

```
.
├── cad/                          STEP files for every physical part (CAD source)
├── sim/                          CPU training pipeline (stable-baselines3 + MuJoCo)
│   ├── robot.xml                 MuJoCo model: bodies, joints, actuators, sensors
│   ├── *.obj                     Mesh geometry referenced by robot.xml
│   ├── balance_env.py            Gymnasium environment wrapping the MuJoCo model
│   ├── train.py                  Train a fresh policy from scratch
│   ├── continue_training.py      Resume + fine-tune an existing checkpoint
│   ├── watch.py                  Watch a trained policy in a live 3D viewer
│   ├── requirements.txt
│   └── checkpoints/
│       └── best_model.zip        The trained policy — zero falls in 20s, 10/10 seeds
├── gpu_mjlab/                     GPU training pipeline (mjlab, optional)
│   ├── train_mjlab.py            Launch massively-parallel GPU training
│   ├── play_mjlab.py             Watch many robots balance at once in a browser
│   ├── pyproject.toml            uv project file
│   └── src/mjlab_rl/tasks/balance/  The task definition (env config + robot files)
├── LICENSE                        MIT
└── README.md                      This file
```

## The simulation model, in detail

**Observation space (11 numbers)**, fed to the policy every control step:

| # | Value | Source |
|---|-------|--------|
| 0-3 | Chassis orientation, as a quaternion | IMU |
| 4-6 | Chassis angular velocity (gyro), 3 axes | IMU |
| 7 | Left wheel angular velocity | wheel joint sensor |
| 8 | Right wheel angular velocity | wheel joint sensor |
| 9 | Left leg angle | leg joint sensor |
| 10 | Right leg angle | leg joint sensor |

**Action space (4 numbers)**, output by the policy every control step:

| # | Value | Actuator | Range |
|---|-------|----------|-------|
| 0 | Left wheel torque | motor | ±0.06 N·m |
| 1 | Right wheel torque | motor | ±0.06 N·m |
| 2 | Left leg target angle | position servo, kp=5 | ±45° |
| 3 | Right leg target angle | position servo, kp=5 | ±45° |

**Reward**, computed every simulation step (`dt = 0.002s`, i.e. 500Hz):

```
reward = upright - 0.02 * dot(gyro, gyro) - 0.001 * dot(action_normalized, action_normalized)
```

- `upright` is how vertical the chassis is: the dot product of the chassis's
  own up-axis with world-up. 1.0 = perfectly vertical, 0 = lying on its side.
- The gyro term penalizes spinning/wobbling — a policy that's technically
  still upright but rocking violently gets less reward than one holding
  still.
- The action term lightly penalizes large motor commands, discouraging
  needlessly aggressive control.

**Termination:** the episode ends the instant `upright` drops below
`cos(15°) ≈ 0.966` — i.e. the chassis has tipped more than 15° from
vertical. There's no separate time limit; a genuinely balanced episode just
keeps running (capped at 10,000 steps = 20s in the evaluation code).

**Reset (start of each episode):** the chassis starts with a random pitch
tilt of ±8°, *plus* a random angular velocity kick of up to ±1 rad/s
independently on all three axes.

This disturbance size matters more than it might look. An earlier, much
weaker reset (a tiny ±0.02 quaternion nudge) let the policy "solve" the task
by essentially standing still near its starting equilibrium — it never had
to practice actually recovering from anything, so it never learned to. Once
the reset was strong enough to force a genuine loss of balance every episode,
the policy had no choice but to learn real corrective behavior. If you adapt
this project to a different robot, make sure your reset distribution is
harsh enough that "do nothing" is not a viable strategy.

## A production bug worth knowing about, if you adapt this to your own robot

The leg servo actuators originally had no `forcerange` set in the MJCF —
meaning MuJoCo let them apply *unlimited* torque to hit their commanded
position. Combined with `kp=5` position control and the leg's very small
rotational inertia, a large commanded position jump (which happens
constantly during normal RL exploration) could demand far more torque than
any real small servo motor could ever produce. In simulation this showed up
as physically-impossible angular velocity spikes — up to ~140 rad/s in a
single 2ms timestep — which corrupted the PPO value function (`value_loss`
in the tens of thousands, versus single digits normally) and destabilized
every training run.

The fix was one line: `forcerange="-0.4 0.4"` on both leg servo actuators
(see `robot.xml`), matching the torque a real small hobby servo could
plausibly deliver. This dropped `value_loss` by three orders of magnitude
and is what made stable training possible at all. **If you're adapting this
project to a different robot and see huge, erratic value-loss spikes or a
policy that never seems to learn no matter what hyperparameters you try,
check your actuators' torque limits first.**

## CPU quickstart

Prerequisites: Python 3.10+.

```bash
cd sim
pip install -r requirements.txt
```

### Option A — see the already-trained result immediately

No training required — this repo already includes a policy that survives
the full 20-second evaluation with zero falls:

```bash
python watch.py
```

A MuJoCo viewer window opens showing the robot balancing live. The console
prints the "upright" value twice a second (1.0 = perfectly vertical; it
terminates and auto-resets below ~0.966). By default it runs for 40 seconds,
resetting on every fall so you can watch several attempts. Pass
`--seconds 120` for a longer run, or `--seed N` to try a different starting
condition.

### Option B — train your own policy from scratch

```bash
python train.py
```

This trains for up to 8,000,000 steps, evaluating the current policy every
50,000 steps (10 seeds, deterministic) and saving a new
`checkpoints/best_by_length.zip` whenever mean survival length improves. Log
lines look like:

```
[len-eval] timesteps=2500000 mean_ep_len=1854 (3.7s) best=1854 (3.7s)  *** NEW BEST ***
```

**Be patient — this genuinely takes a while and is not smooth.** On CPU,
expect several hours to reach strong performance (multiple hours across
several sessions is what this project actually took). Episode length can sit
completely flat for hundreds of thousands of steps and then suddenly jump —
that's normal PPO behavior on this task, not a sign anything is broken.
Because only *improvements* get saved, letting it run longer essentially
never hurts; a training run can wander through a bad-looking phase and it
won't cost you the best checkpoint found so far.

Training checkpoints, TensorBoard logs, etc. all go under `sim/checkpoints/`
and `sim/tb/`. Watch progress live with:

```bash
tensorboard --logdir tb
```

### Option C — squeeze more out of a checkpoint that's plateaued

If a fresh `train.py` run stops finding new bests for a long stretch (say,
a million steps with zero improvement), it's often not actually stuck — it's
that PPO's default learning rate is too high to make further progress once
the policy is already decent (you'll see it hitting `target_kl` and
early-stopping after 0-1 gradient epochs almost every rollout, meaning it's
barely using the data it collects). Dropping the learning rate and
continuing from the best checkpoint so far usually unlocks another jump:

```bash
python continue_training.py --resume-from checkpoints/best_by_length.zip
```

This is exactly how `checkpoints/best_model.zip` — the zero-falls-in-20s
checkpoint included in this repo — was actually produced: a fresh run got to
about 9-10 seconds of survival and plateaued, then two rounds of
`continue_training.py` at a lower learning rate (`5e-5` instead of the
default `3e-4`) pushed it first past the original 8.1s baseline, then in
bursts up to the full 20s cap.

Useful flags:

- `--resume-from PATH` — checkpoint to continue from
- `--output PATH` — where new best checkpoints get saved (default
  `checkpoints/continued`)
- `--learning-rate FLOAT` — default `5e-5`
- `--min-length FLOAT` — don't overwrite your good checkpoint with a worse
  one; set this to the mean episode length (in steps, `seconds * 500`) of
  the checkpoint you're resuming from

As with `train.py`, only improvements get saved — a continuation run can
regress for a while (this happens, and can look alarming — real, sustained
performance drops over hundreds of thousands of steps do occur and can look
like the policy "forgot" how to balance) without losing your best result.

## GPU (mjlab) quickstart

This trains the exact same task, but simulates thousands of robots in
parallel on an NVIDIA GPU instead of 8 on the CPU. It requires Windows +
WSL2 + an NVIDIA GPU (or a native Linux machine with an NVIDIA GPU — skip the
WSL2 steps in that case).

### 1. Install WSL2 with Ubuntu (skip if already set up)

In an elevated (Administrator) PowerShell:

```powershell
wsl --install -d Ubuntu-24.04
```

Reboot if prompted, then finish the Ubuntu first-run setup (create a
username/password) when it opens.

### 2. Verify GPU passthrough

```powershell
wsl -d Ubuntu-24.04 -- nvidia-smi
```

This should print your GPU's name, driver version, and memory. If it
doesn't, update your Windows NVIDIA driver (WSL2 GPU support comes from the
Windows-side driver, not anything installed inside WSL) and try again.

### 3. Install `uv` inside WSL

```powershell
wsl -d Ubuntu-24.04 -- bash -c "curl -LsSf https://astral.sh/uv/install.sh | sh"
```

### 4. Set up the environment

From a WSL shell (`wsl -d Ubuntu-24.04`), `cd` into this repo's `gpu_mjlab`
folder via its `/mnt/c/...` path, then:

```bash
source $HOME/.local/bin/env   # puts uv on PATH in this shell
cd /mnt/c/Users/<you>/path/to/self-balancing-robot-rl/gpu_mjlab
uv sync
```

`uv sync` reads `pyproject.toml`, creates a `.venv`, and installs `mjlab`
(which pulls in PyTorch with CUDA support, MuJoCo-Warp, etc.) — this
downloads several GB the first time and can take a few minutes.

### 5. Train

```bash
uv run python train_mjlab.py
```

By default this uses 4096 parallel environments. The very first run will
pause for 1-2 minutes with no output while NVIDIA Warp JIT-compiles CUDA
kernels for this specific robot model — that's normal and only happens once
per machine (cached afterward in `~/.cache/warp`). After that it trains at
roughly 100,000+ steps/second on a laptop-class GPU (RTX 3050 Ti, 4GB).
Progress and checkpoints land under `logs/rsl_rl/self_balance/<timestamp>/`.

To train for longer, edit `max_iterations` in
`src/mjlab_rl/tasks/balance/balance_env_cfg.py` (in `balance_ppo_runner_cfg()`)
before running — it's currently set low enough for a quick smoke test.

### 6. Watch many robots balance at once

Point `play_mjlab.py` at a saved checkpoint (edit the `CHECKPOINT` constant
near the top of the file to match whatever `model_*.pt` file training
produced under `logs/rsl_rl/self_balance/<timestamp>/`), then:

```bash
uv run python play_mjlab.py
```

This starts a [viser](https://viser.studio/) web server. Open
**http://localhost:8080** in a browser (WSL2 forwards `localhost` to Windows
automatically, no extra setup needed) to see 16 robots running the same
policy simultaneously, side by side. As with training, expect a 1-2 minute
pause on first launch for kernel compilation.

## Results

Evaluated deterministically (`argmax` action, no exploration noise) over 10
different starting seeds, each capped at 10,000 simulation steps (20 seconds
at 500Hz):

| Checkpoint | Mean survival | Range across seeds |
|---|---|---|
| `sim/checkpoints/best_model.zip` (included in this repo) | **10,000 steps (20.0s) — the full cap** | 10,000 / 10,000 on every seed |

In plain terms: across every one of the 10 test conditions tried, the robot
never fell within the 20-second window tested. Watch it yourself with
`python sim/watch.py`.

## License

MIT — see [LICENSE](LICENSE).
