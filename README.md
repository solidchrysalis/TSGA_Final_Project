# TSGA: reproduction, two new datasets, and a pseudo-anomaly study

## Based on

- Yunlong Li, Xiabi Liu, Liyuan Pan and Yuchen Ren, *Task-Specific Gradient Adaptation for Few-Shot One-Class
  Classification*, CVPR 2025.
- The code builds on the public implementation at [noragami2333/TSGA](https://github.com/noragami2333/TSGA).
- `torchmeta/` is a copy of [Torchmeta](https://github.com/tristandeleu/pytorch-meta) (Deleu et al.).

## How to run

All commands are for Northeastern's Explorer cluster and are run **from the repo root**. Training and installs run in
Slurm jobs, not on the login node.

**1. Get the code and choose where data and outputs go.**
```bash
git clone https://github.com/solidchrysalis/TSGA_Final_Project.git
cd TSGA_Final_Project
export TSGA_DATA=/scratch/$USER/tsga/data        # datasets
export TSGA_OUT=/scratch/$USER/tsga/outputs      # run folders
mkdir -p /scratch/$USER/tsga/logs                # job logs; must exist before the first sbatch
```
Run the two `export` lines in every new shell. Without them the Slurm scripts use `/projects/ML_Small_Data/$USER/tsga/`
while a direct `python tsga.py` reads `/scratch/$USER/tsga/data`. Scratch is purged periodically, so copy results you
want to keep.

**2. Build the environment (once).** The scripts expect [uv](https://docs.astral.sh/uv/) at `~/.local/bin/uv` and create
a venv in `~/venvs/tsga`.
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh  # skip if ~/.local/bin/uv exists
sbatch scripts/setup_env_uv.sh                   # log ends in SETUP_DONE
```
`scripts/setup_env.sh` is a conda alternative; `train.sbatch` and `eval.sbatch` call `~/venvs/tsga/bin/python`, so
edit that path if you use it.

**3. Download the data** (once; wait for step 2 to finish). Names: `cifarfs fc100 cub omniglot miniimagenet`.
```bash
sbatch scripts/slurm/download.sbatch cifarfs fc100 cub
```

**4. Train.** One run is 200 epochs and ends with the test on 600 tasks. TSGA takes about 2.2 to 3.4 h on a V100, so
override the script's 2 h `gpu-short` limit:
```bash
sbatch -p gpu -t 05:00:00 -J cifar-k10 scripts/slurm/train.sbatch dataset=CIFAR n_support=10
```
All arguments after the script name are Hydra overrides of `conf/config.yaml`:

| What | Overrides |
|---|---|
| CIFAR-FS | `dataset=CIFAR` |
| FC100 | `dataset=FC` |
| CUB-200 | `dataset=CUB image_height=84 image_width=84` |
| Omniglot | `dataset=OMN image_channels=1 image_height=28 image_width=28` |
| miniImageNet | `dataset=MIN image_height=84 image_width=84` (allow more time) |
| Shot count | `n_support=2` or `n_support=10` |
| OC-MAML baseline | `loss=false adapter=false mamlpp=false` |
| Ablations | `loss=false` (no loss network), `adapter=false` (no adapter) |
| Pseudo-anomalies | `pseudo=cutpaste`, `shuffle` or `mix`; `pseudo_weight=0.25`; `pseudo_at_test=false` |
| Multi-step outer loss | `multi_step_loss=true` (`msl_epochs=30`) |
| Query size | `n_query=20` is the default (10 normal + 10 anomalous). Omniglot cannot go above `20` at `n_support=10` |
| Seed | `seed=1` |

For a quick check in an interactive GPU session:
```bash
srun -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G -t 00:30:00 --pty bash
# then, on the compute node, from the repo root (with TSGA_DATA and TSGA_OUT exported):
~/venvs/tsga/bin/python tsga.py dataset=CIFAR num_epochs=1 n_train_episodes=3 n_val_episodes=4 n_test_episodes=4
```

**Sweeps** (queue-aware; run on the login node and re-run until all are submitted; default 5 h limit, override with
`TIME=`; `MAX=` caps queued jobs, default 8):
```bash
bash scripts/slurm/submit_sweep.sh scripts/slurm/sweep_datasets.txt          # TSGA vs OC-MAML, 12 runs
bash scripts/slurm/submit_sweep.sh scripts/slurm/sweep_pseudo.txt            # pseudo=mix, 8 runs
bash scripts/slurm/submit_sweep.sh scripts/slurm/sweep_pseudo_ablation.txt   # ablations, 12 runs
```

**5. Read the results.** Job logs are in `/scratch/$USER/tsga/logs/`; jobs from `train.sbatch` write to
`$TSGA_OUT/<dataset>/K<k>_<job name>_<job id>/`. Each run folder holds `train_summary_statistics.csv` (per-epoch
meta-train and validation accuracy), `test_summary_statistics.csv` (600 test tasks: accuracy, AUROC, 95% CIs, for the
best and last checkpoints), `.hydra/` (config) and the checkpoints.

**6. Re-evaluate saved checkpoints** (writes `eval_summary_statistics.csv` into each run folder):
```bash
sbatch scripts/slurm/eval.sbatch <run_dir> [<run_dir> ...]
```

## Running the demo

[`demo/demo.ipynb`](demo/demo.ipynb) rebuilds the tables and figures from [`results/`](results) on a laptop; no GPU, datasets or
cluster account needed. From the repo root:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu    # on macOS: pip install torch
pip install numpy pandas matplotlib jupyter
jupyter notebook demo/demo.ipynb
```
Then choose **Run > Run All Cells**. The notebook overwrites the images in `figures/`.
