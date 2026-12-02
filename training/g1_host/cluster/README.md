# Training the G1 stand-up policy on Nibi

What this does: trains the robot's fall-recovery ("stand up") policies, one H100 per
policy, with a standard Slurm job array. No code changes or file edits needed; the
only thing you supply is your PI's Alliance allocation (`def-<PI>`, `rrg-<PI>`, or `rpp-<PI>`).

Everything lives in `$SCRATCH` (venv, Warp cache, and runs; avoids `$HOME`'s 50 GB quota).
Results go to `$SCRATCH/humanoid_runs/`.

## Before the first time

- A CCDB account on your PI's Alliance allocation (`def-<PI>` / `rrg-<PI>`), MFA set up, and an SSH key added in CCDB.
- Request Nibi access in CCDB (`Resources -> Access Systems -> Nibi`; takes up to ~1 hour). `/scratch` is available automatically.
- Access to the GitHub repo `University-of-Toronto-Humanoid-Robotics/humanoid` (or your fork).

## The commands

```bash
ssh <you>@nibi.alliancecan.ca   # or open a shell via https://ondemand.sharcnet.ca/

# 1. Get the code (once; later: cd $SCRATCH/humanoid && git pull && git submodule update)
cd $SCRATCH
git clone --recurse-submodules -b marki-standup https://github.com/University-of-Toronto-Humanoid-Robotics/humanoid.git
cd humanoid

# 2. Python environment (once, ~10 min, on the login node or a short salloc session).
#    All Nibi compute nodes have internet access. Ends with "SETUP OK".
bash training/g1_host/cluster/setup.sh

# 3. (Recommended) A ~10-minute test on one H100. The last line of
#    host-smoke-<jobid>.out says "SMOKE PASS" or what failed. It also compiles the
#    GPU kernels that the training jobs then reuse.
sbatch --account=def-<PI> training/g1_host/cluster/smoke.sbatch
#    Optional faster queue using a Nibi MIG slice:
#    sbatch --account=def-<PI> --gpus=h100_3g.40gb:1 training/g1_host/cluster/smoke.sbatch

# 4. The training: 3 policies, one after the other on a single H100, a few hours
#    to ~15 h each (about 1 GPU-day in total, probably less).
sbatch --account=def-<PI> training/g1_host/cluster/train.sbatch
#    Not finished after 24 h? Once those jobs have ended, submit the same line
#    again: unfinished policies continue from their last checkpoint, finished
#    ones only re-run their evaluation.

# 5. Pack the results and copy them back (or move to your group's /project dir).
bash training/g1_host/cluster/collect.sh      # prints the scp command
```

To skip typing the account: `export SBATCH_ACCOUNT=def-<PI>` (e.g. in `~/.bashrc`).

The 3 policies:

| Policy | The robot starts... | Why |
|---|---|---|
| `HoST-Ground` | on its back on flat ground | checks our implementation against the paper (99.5% there) |
| `HoST-Supine-Mixed` | on its back, a side, or sitting against a wall; on flat ground, platforms, walls, ramps, stairs | the one the robot uses when it lands on its back |
| `HoST-Prone-Mixed` | face down or on a side; on flat ground, ramps, stairs | the one the robot uses when it lands face down |

With GPUs to spare, `--array=0-2` (in the sbatch line) runs all three at once.

## Checking on it

```bash
squeue --me                                   # running / waiting
tail -f host-<jobid>_<i>.out                  # one policy's log
grep "Learning iteration" host-<jobid>_*.out | tail -5
```

A healthy run: the `Curriculum/force_and_bound/pull_force` line falls from 200
toward 0 and `beta` from 1.0 toward 0.25 as the robots learn to stand without help;
`success_rate` rises toward 1. Ground takes 12,000 iterations, the mixed ones
20,000; the `ETA:` line (`grep ETA host-*.out | tail -1`) gives the time left.

## What each file does

| File | What it does |
|---|---|
| `setup.sh` | Makes `$SCRATCH/venvs/mjlab` with pinned versions from PyPI (same as our Docker image) and checks the tasks load |
| `env.sh` | Shared by the jobs: paths, `module load python` (and optional `CUDA_MODULE`), the venv, kernel cache in `$SCRATCH` |
| `smoke.sbatch` | 1 H100 (`--gpus=h100:1`, or override with a MIG slice), ~10 min (30 min limit): GPU/driver check, code checks, 5 training iterations |
| `train.sbatch` | Array of 3 jobs, one at a time, 1 H100 each (`--gpus=h100:1`, 6 CPUs, 64 GB, 24 h); resumes from the last checkpoint; evaluates when done |
| `collect.sh` | One `.tar.gz` with the learning curves, last checkpoints, exported policies and evaluations |

## If something goes wrong

| Symptom | Fix |
|---|---|
| `SMOKE FAIL: torch/warp can't use the GPU` | The driver is older than torch's CUDA 13 build. `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 bash training/g1_host/cluster/setup.sh`, then the smoke job again |
| Warp can't find CUDA/NVRTC libraries | Pass `CUDA_MODULE=cuda` in front of `sbatch` |
| `setup.sh` killed on login node | Run it in a short interactive session (`salloc --account=def-<PI> --time=0:30:00 --cpus-per-task=4 --mem=8G`); Nibi compute nodes have internet access |
| `module: python/3.12 not found` | `module avail python`, then `PYTHON_MODULE=python/3.12.4` in front of the commands (setup and sbatch) |
| A job ran out of time | Normal for long policies: submit the same `train.sbatch` line again |
| Out of GPU memory | `NUM_ENVS=4096` (the default) or lower in front of `sbatch` |

Nibi's `/scratch` has a 1 TB soft quota with a 60-day grace period (VAST counts apparent
file size): copy out the `collect.sh` tarball or move finished runs to `/project` (create
your own directory inside your group's `/project` with `mkdir`). Nibi also has AMD MI300A
nodes, which cannot run CUDA/Warp—keep `--gpus=h100:1` explicit.
