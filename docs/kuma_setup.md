# Running on SCITAS Kuma (team guide)

Kuma has 8x L40S (48 GB) per node in the `l40s` partition. Our account `cs-433` allows **4 GPUs per person at once**,
max 3 days per job, and costs nothing. Everything below runs **on Kuma**, not on your laptop.

## 1. Log in (once per session)

```bash
ssh <gaspar>@kuma.hpc.epfl.ch      # GASPAR username + GASPAR password (no 2FA code). EPFL VPN if off campus.
```
You land on a login node (`kuma1` or `kuma2`, note which: tmux sessions live on one node only).
Login nodes are for editing, git and data downloads; training goes through `sbatch`.

## 2. One-time setup

```bash
# uv (Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# SSH key for GitHub (paste the printed key in GitHub > Settings > SSH and GPG keys > New SSH key)
ssh-keygen -t ed25519 -C "<gaspar>@kuma"        # press Enter 3 times
chmod 700 ~/.ssh && chmod 600 ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub
ssh -T git@github.com                            # should greet you by GitHub username

# Clone the team repo on scratch (home is small). You must be a collaborator on b10taj/ml_project_2.
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone git@github.com:b10taj/ml_project_2.git
cd ml_project_2
export UV_CACHE_DIR=/scratch/$USER/uv-cache
uv sync --extra gpu                              # ~5 min, installs torch etc. into .venv
```

Hugging Face token (anonymous downloads are rate-limited and stall): create a free account on huggingface.co,
Settings > Access Tokens > New token (type "Read"), then:
```bash
echo 'export HF_TOKEN=hf_xxxxxxxx' >> ~/.bashrc   # your token; never commit it
chmod 600 ~/.bashrc && source ~/.bashrc
```

## 3. Data

Building data is CPU work (download + filtering + decontamination, hours for the big sources). Do it on the
**login node inside tmux**, never in a GPU job.

**Fast path: copy Badis's already-built data** (same configs give the same fingerprints):
```bash
mkdir -p /scratch/$USER/nanochat
cp -r /scratch/taj/nanochat/{raw,data,tokenizer} /scratch/$USER/nanochat/   # if "Permission denied", ask Badis
```

**Or build it yourself:**
```bash
tmux new -s data                                 # detach: Ctrl+B then d | come back: tmux attach -t data
cd /scratch/$USER/ml_project_2 && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat HF_HOME=/scratch/$USER/hf-cache
python -m scripts.prepare_data --config configs/data/baseline.json
python -m scripts.prepare_data --config configs/data/team_v1.json   # + finemath, codeparrot, more SFT data
python -m scripts.prepare_data --rl                                  # RL problems
```
Sources that are already built are skipped. `python -m scripts.prepare_data --list` shows what you have.

## 4. Run jobs

Always submit from the repo root. `runs/slurm_kuma.sh` sets the paths and runs the script you give it.
```bash
cd /scratch/$USER/ml_project_2 && git pull
sbatch runs/slurm_kuma.sh runs/smoke_cpu.sh                                           # check, ~1 min on 1 GPU
sbatch --gpus=4 --cpus-per-task=32 --time=03:00:00 runs/slurm_kuma.sh runs/baseline.sh  # baseline, ~50 min
```
Rules on Kuma: max 8 CPUs per GPU (so `--cpus-per-task = 8 x gpus`); never pass `--mem` or `--nodes`;
a shorter `--time` starts sooner.

Monitor:
```bash
squeue -u $USER                       # PD = waiting, R = running
tail -f slurm-nanochat-<jobid>.out    # live log (Ctrl+C stops watching, not the job)
sacct -j <jobid>                      # state after it ended
scancel <jobid>                       # kill a job
```

Outputs: checkpoints in `/scratch/$USER/nanochat/{base,chatsft,chatrl}_checkpoints/<tag>`, scores in
`results/<tag>.json`. The baseline should give a FINAL SCORE around 7-9 and `OK, within budget`.

## 5. Experiments

- Give every run its own tag (`TAG=...`, `--model-tag`, `--output-tag`) so runs never overwrite each other.
- One script per experiment (`runs/abl_<name>.sh`), one mixture file per pretraining mix
  (`configs/mixtures/abl_<name>.json`): commit them so every number in the report is reproducible.
- `--load-optimizer 1` (default of `chat_sft`) needs the same GPU count as the pretraining run.
- Log every run in the shared experiment table: tag, hypothesis, change, 4 subset scores, FLOPs (% of B).
- Allowed data: only the catalog (`prepare_data --list`), no data you generate yourself, never `data/val` for training.
- `/scratch` is not backed up and old files may be purged: keep the configs and results in git.
