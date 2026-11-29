# TSGA: reproduction, two new datasets, and a pseudo-anomaly study

Final project on *Task-Specific Gradient Adaptation for Few-Shot One-Class Classification* (Li et al., CVPR 2025),
built on the authors' code ([noragami2333/TSGA](https://github.com/noragami2333/TSGA)).

**Demo:** [`demo.ipynb`](demo.ipynb) rebuilds every table and figure below from the small files in [`results/`](results)
on a laptop (no GPU, datasets or checkpoints needed). Figures are in [`figures/`](figures).

## 1. Background: the paper

**Problem.** Few-shot one-class classification (FS-OCC): each task gives only *K* examples of one "normal" class
(K = 2 or 10 here) and asks whether new images belong to that class or are anomalous (any other class). The query set is
half normal, half anomalous. Meta-learning trains across many such tasks so the model can adapt to a new normal class
from K images.

**Baseline.** OC-MAML (Frikha et al., 2021) is MAML for this setting: a few SGD steps of cross-entropy on the K normal
examples (the inner loop), with the initialisation meta-learned so these steps produce a good one-class classifier.
The catch: the inner loop only ever sees one class.

**TSGA's idea.** Make the inner-loop update itself task-specific and learned, on top of MAML++ (per-step learned
learning rates and weight decay):
- **Loss network:** a small MLP replaces cross-entropy as the inner-loop loss, so the model learns *how* to update on
  one-class data instead of using a loss designed for two classes.
- **Gradient adapter:** a small Transformer reads layer-wise summaries (means) of the current parameters and gradients
  and outputs per-layer scales α, β, giving the update θ' = βθ − α∇L. The step size and decay adapt to each task.
- The paper reports gains over OC-MAML and other meta-learners on few-shot image benchmarks including Omniglot,
  miniImageNet and CIFAR-FS.

**This repo's model** is a Conv-4 backbone (64 filters, BatchNorm, 2-way linear head; 113.6k parameters at 32 px,
116.3k at 84 px) with 5 inner SGD steps and second-order meta-gradients.

## 2. Our contribution

### Motivation: two questions the paper leaves open
1. **Does TSGA's advantage survive harder task distributions?** The paper's benchmarks split classes at random. We add
   - **FC100**: CIFAR-100 split by *superclass*, so test-time normal and anomalous classes come from superclasses never
     seen in training (a larger semantic shift than CIFAR-FS on the same images), and
   - **CUB-200-2011**: fine-grained bird species, where the anomalies are other birds and differences are subtle.
2. **Can a cheap data-side fix replace or complement TSGA's learned loss?** TSGA's answer to the one-class inner loop is
   a learned loss. A simpler answer is to give the inner loop a second class: **synthesise pseudo-anomalies from the
   support images** and adapt with ordinary two-class cross-entropy. If that works, the learned loss is less necessary;
   if it helps TSGA too, the two are complementary.

We also report **AUROC** next to accuracy. Accuracy depends on the 0.5 decision threshold; AUROC measures whether
anomalies are ranked above normals at all, the standard anomaly-detection metric. The paper reports accuracy only.

### Method: pseudo-anomalies in the inner loop
For each task, every support image *x* also yields a synthetic anomaly *x̃* (labelled anomalous), so the inner loop
adapts on 2K images instead of K. Only the support set is used, so this is legitimate at meta-test time too; the query
set is never touched. Two generators ([`pseudo.py`](pseudo.py)), shown on real test images:

![Pseudo-anomaly examples](figures/pseudo_examples.png)

- **`cutpaste`**: paste a colour-jittered rectangle (¼ to ½ of each side) cut from a random support image at a random
  location: a local defect, after CutPaste (Li et al., CVPR 2021).
- **`shuffle`**: cut the image into a 4×4 grid and permute the tiles: local statistics kept, global structure broken.
- **`mix`**: each pseudo-anomaly uses one of the two at random.

Inner-loop loss with pseudo-anomalies (weight *w*, default 1):
- OC-MAML: (CE on normals + *w*·CE on pseudo-anomalies) / (1 + *w*). *w* = 1 is plain cross-entropy over the 2K images.
- TSGA: learned loss on the K real normals + *w*·CE over all 2K images.

Ablations (`conf/config.yaml`): `pseudo=none|cutpaste|shuffle|mix`, `pseudo_weight` (*w*), and
`pseudo_at_test=false` (pseudo-anomalies during meta-training only; adapt on the plain support at test time).

### Implementation and training details
| | |
|---|---|
| Code | [`tsga.py`](tsga.py) (training loop, inner loop, evaluation), [`utils.py`](utils.py) (MAML++ update, loss network, adapter), [`pseudo.py`](pseudo.py) (pseudo-anomalies, AUROC), [`data.py`](data.py) (dataset loaders incl. FC100/CUB), [`evaluate.py`](evaluate.py) (re-evaluate saved checkpoints) |
| Tasks | K = 2 or 10 support images of one class; query 20 images (10 normal, 10 anomalous from other classes) |
| Inner loop | 5 SGD steps, initial lr 0.01 and weight decay 5e-4, learned per step and per layer (MAML++), second-order |
| Outer loop | Adam, lr 1e-3, betas (0.9, 0.99), 4 tasks per meta-batch, gradient clipping at 1.0 |
| Schedule | 200 epochs × 100 meta-iterations = 20,000 iterations; validation on 160 tasks after each epoch; the best-validation checkpoint is tested on 600 tasks (mean ± 95% CI) |
| OC-MAML | the same code with `loss=false adapter=false mamlpp=false` |
| Images | CIFAR-FS and FC100 at 32 px; CUB decoded from torchmeta's JPEG hdf5 and resized to 84 px |
| Hardware | Northeastern Explorer cluster, one NVIDIA V100-SXM2 per run: TSGA 2.2 to 3.4 h, OC-MAML 1.2 to 2.6 h |
| Runs | 32 training runs reported (12 baseline, 8 pseudo `mix`, 12 ablation) plus one AUROC re-evaluation job; one run that hit its time limit was repeated. [`results/`](results) folders are named `K<k>_<name>_<slurm job>` |
| Seeds | one run per setting, seed 0 (the paper averages 5 restarts) |

### Where this code differs from the paper
The upstream release ships no config and differs from the paper in places. We changed some of it toward the paper (Adam
instead of AdamW, all gradients cleared each iteration, normal query images drawn without replacement, an optional
multi-step loss); the remaining gaps are recorded here.
- **Loss network input:** the paper's loss network takes the features and the predictions; the code takes the predictions
  only. This is the paper's own "label-only" ablation (its Table 6: 81.46 / 76.18 on CIFAR-FS at K = 10 / 2).
- **Adapter:** no learned relative positional encoding (described in the paper); hidden size 32 here vs 4 or 8 in the
  paper (its Table 7 shows little sensitivity).
- **Outer loss:** by default the final inner step's query loss only; the paper's weighted multi-step loss is available
  with `multi_step_loss=true` (the annealing length `msl_epochs=30` is our choice).
- **Unreported values we had to choose:** query size 20, initial inner lr 0.01.
- **Omniglot** (not run here) uses the Vinyals split; the paper splits by alphabet (25/5/20).

## 3. Evaluation

### Reproduction (CIFAR-FS) and new datasets
Test accuracy (%) on 600 tasks, ± 95% CI.

| Dataset | K | TSGA | OC-MAML | Paper TSGA / OC-MAML |
|---|---|---|---|---|
| CIFAR-FS | 10 | **83.07 ± 0.85** | 78.82 ± 0.96 | 81.70 / 79.1 |
| CIFAR-FS | 2 | **75.91 ± 1.03** | 74.88 ± 1.03 | 76.84 / 70.0 |
| FC100 | 10 | **70.97 ± 1.06** | 67.93 ± 0.99 | not in paper |
| FC100 | 2 | **65.51 ± 1.07** | 63.22 ± 1.01 | not in paper |
| CUB | 10 | **85.83 ± 0.75** | 82.49 ± 0.86 | not in paper |
| CUB | 2 | **82.01 ± 0.93** | 77.50 ± 1.05 | not in paper |

![TSGA vs OC-MAML, accuracy and AUROC](figures/tsga_vs_ocmaml.png)

AUROC comes from re-evaluating the same best checkpoints with `evaluate.py` on 600 fresh tasks (so accuracy here
differs slightly from the table above):

| Dataset | K | TSGA acc | TSGA AUROC | OC-MAML acc | OC-MAML AUROC |
|---|---|---|---|---|---|
| CIFAR-FS | 10 | 83.97 ± 0.84 | **90.26 ± 0.76** | 79.30 ± 0.95 | 86.88 ± 0.92 |
| CIFAR-FS | 2 | 76.48 ± 1.02 | **82.89 ± 1.02** | 75.73 ± 1.03 | 82.65 ± 1.06 |
| FC100 | 10 | 70.93 ± 1.01 | **76.72 ± 1.08** | 67.33 ± 0.99 | 73.72 ± 1.14 |
| FC100 | 2 | 65.15 ± 1.05 | **70.09 ± 1.19** | 63.29 ± 1.05 | 68.44 ± 1.20 |
| CUB | 10 | 85.73 ± 0.77 | **92.86 ± 0.56** | 81.28 ± 0.88 | 88.79 ± 0.82 |
| CUB | 2 | 81.47 ± 0.97 | **88.40 ± 0.87** | 77.46 ± 1.00 | 85.25 ± 0.94 |

**Interpretation (question 1).**
- **Reproduction:** TSGA lands within 1.4 points of the paper on CIFAR-FS. Our OC-MAML is close at K = 10 but 4.9 points
  *above* the paper at K = 2, so the K = 2 gap between the methods is 1.0 here vs 6.8 in the paper. With one seed and
  re-chosen hyperparameters we can't say which is closer to the truth.
- **New datasets: yes, the advantage holds.** TSGA beats OC-MAML on FC100 and CUB at both shot counts, by 2.3 to 4.5
  accuracy points and 1.6 to 4.1 AUROC points, all outside the CIs. The gap is largest on fine-grained CUB.
- **FC100 is much harder** than CIFAR-FS (10 to 12 points lower) although both use the same images: the superclass split
  is a real distribution shift, and neither method closes it.
- Validation curves ([`figures/val_curves.png`](figures/val_curves.png)) show TSGA's lead appears within the first
  30 epochs and holds.

### Pseudo-anomalies: a negative result
Accuracy / AUROC (%) at K = 2; the 95% CI is about ±1.0 on every entry. "none" is the re-evaluated baseline above.

| Inner-loop support | FC100 OC-MAML | CUB OC-MAML | FC100 TSGA | CUB TSGA |
|---|---|---|---|---|
| none (baseline) | 63.29 / 68.44 | 77.46 / 85.25 | 65.15 / 70.09 | 81.47 / 88.40 |
| `mix` | 63.44 / 68.33 | 75.47 / 83.14 | 63.69 / 67.44 | 81.53 / 88.73 |
| `cutpaste` | 64.22 / 69.23 | 75.13 / 81.78 | not run | not run |
| `shuffle` | 64.38 / 69.59 | 76.98 / 84.82 | not run | not run |
| `mix`, weight 0.25 | 63.02 / 67.96 | 78.00 / 85.18 | 64.00 / 69.53 | 80.90 / 87.82 |
| `mix`, meta-training only | 53.53 / 68.79 | 78.79 / 85.92 | 62.79 / 67.30 | 54.58 / 57.72 |

At K = 10, `mix` was also neutral: FC100 TSGA 70.54 / 76.86, OC-MAML 67.42 / 74.26; CUB TSGA 85.38 / 92.70,
OC-MAML 80.16 / 88.18.

![Pseudo-anomaly ablation](figures/pseudo_ablation.png)

**Interpretation (question 2): no, pseudo-anomalies neither replace nor complement the learned loss.**
- **No variant reliably helps.** Every change is within about one CI of the baseline, except where it hurts. OC-MAML
  with pseudo-anomalies does not catch up with plain TSGA on CUB (every variant stays 2.7 to 6.3 accuracy points behind),
  so there the synthetic second class is no substitute for the learned loss and adapter. On FC100 the two methods are
  only 1 to 2 points apart to begin with.
- **`cutpaste` hurts on fine-grained CUB** (−3.5 AUROC for OC-MAML); `shuffle` is neutral.
- **Down-weighting** (*w* = 0.25) moves results back towards the baseline without crossing above it.
- **Meta-training only breaks the inner loop's train/test match.** The model is meta-learned to adapt on a two-class
  support set, then adapts on a one-class one at test time. For FC100 OC-MAML, accuracy falls to 53.5 while AUROC is
  unchanged (68.8): the anomaly ranking survives but the decision threshold does not, which accuracy alone would have
  hidden. CUB TSGA collapses (its best validation epoch is 7).
- **The training curves don't move either.** Meta-train and validation accuracy are almost the same with and without
  `mix` ([`figures/train_val_curves_pseudo.png`](figures/train_val_curves_pseudo.png)). The extra two-class signal does
  not turn into better separation of real anomalies. A plausible reason, which these runs do not test directly, is that
  paste edges and tile seams are separable by low-level cues that say little about whether an image shows a different
  object or species. Useful pseudo-anomalies for this problem probably need to be *semantic*.

**Limitations.** One seed per setting; the pseudo-anomaly ablation covers K = 2 on the two new datasets (plus `mix` at
K = 10); the code is the paper's label-only variant (see above), so the absolute numbers are not the full TSGA.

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

[`results/`](results) holds the CSVs and overrides for every run reported here (checkpoints stay on the cluster), plus
`samples.npz`, 12 test images used for the pseudo-anomaly figure.

**Demo** (laptop, no GPU or datasets): `jupyter notebook demo.ipynb` from the repo root; needs `torch`, `numpy`,
`pandas`, `matplotlib`.
