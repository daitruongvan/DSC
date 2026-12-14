# Dynamic Surrogate Control for Binary Neural Networks

This repository contains the training code and processed results for the manuscript **“Dynamic Surrogate Control for Stabilizing Binary Neural Network Optimization.”**

Dynamic Surrogate Control (DSC) changes the support of the weight surrogate during training. It does not change the binary forward path or the inference architecture.

## Repository layout

```text
.
├── primary/                    # training source used for the 20-seed STE–DSC study
│   ├── resume.py               # checks existing primary runs before reuse
│   ├── dsh-mlp-mnist/
│   ├── dsh-lenet-mnist/
│   └── dsh-resnet18-cifar10/
├── extensions/                 # ReSTE, cosine-LR, and LeNet ablation experiments
│   ├── dsh-mlp-mnist/
│   ├── dsh-lenet-mnist/
│   └── dsh-resnet18-cifar10/
├── controls/                   # linear schedules, fixed windows, sensitivity and timing
├── run_round3_*.sh             # fixed windows, independent linear schedule and queue
├── results/                    # processed per-seed results and statistical summaries
└── scripts/                    # repository-level setup and checks
```

The internal key `dsh` is retained in directory names, command-line options, and result files because the experiments were completed before the method was renamed from Dynamic Surrogate Hardening to Dynamic Surrogate Control. Keeping these identifiers unchanged preserves compatibility with the recorded run manifests. In the paper and this README, the method is called DSC.

## Get the code

Use Bash on Linux. Replace `/workspace` with a writable directory if needed.

```bash
git clone https://github.com/daitruongvan/DSC.git /workspace/dsc-bnn-reproducibility
cd /workspace/dsc-bnn-reproducibility
```

Keep the repository layout intact. The primary launchers share the resume and validation utilities; the training and model files are unchanged.

## Verify the reported results without training

Run these commands from the repository root in a fresh Python environment. No GPU, datasets or checkpoints are required for this check.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.26,<3" "scipy>=1.15,<2"
python scripts/check_results.py
```

The check recomputes paired accuracy statistics for Tables 2–4, verifies the nine adjusted diagnostic tests in Table 5 and checks the controls and training cost in Tables 6–9. See the [processed observations and numerical conventions](results/README.md).

## Training requirements

- Ubuntu 22.04 or a compatible Linux distribution
- Python 3.10.12
- NVIDIA GPU with a compatible CUDA driver
- CUDA 12.6 PyTorch wheels for the recorded environment

The recorded runs used PyTorch `2.9.1+cu126`, torchvision `0.24.1+cu126`, CUDA runtime `12.6`, and cuDNN `9.10.2`. The recorded GPUs were NVIDIA GeForce RTX 3070, RTX 3070 Ti, RTX 3090, and RTX 4090. Each run writes its Python, CUDA, cuDNN, GPU, and package information to `run_manifest.json`.

## Setup

The commands below assume that the repository is located at `/workspace/dsc-bnn-reproducibility` and the datasets are stored under `/workspace/data`.

```bash
cd /workspace/dsc-bnn-reproducibility
bash scripts/setup_env.sh
source .venv/bin/activate
```

`TORCH_INDEX_URL` may be changed when another supported CUDA wheel index is required.

## Smoke test

Run a short two-epoch check before starting the full experiments:

```bash
cd /workspace/dsc-bnn-reproducibility
bash scripts/smoke_primary.sh
```

Smoke-test outputs are marked as protocol-invalid and are excluded from scientific summaries.

## Primary 20-seed experiments

The primary study uses paired seeds `2026` through `2045`. Checkpoints are selected only by validation accuracy. The selected checkpoint is evaluated on the test set once after training.

```bash
cd /workspace/dsc-bnn-reproducibility/primary/dsh-mlp-mnist
bash scripts/run_review_protocol.sh

cd /workspace/dsc-bnn-reproducibility/primary/dsh-lenet-mnist
bash scripts/run_review_protocol.sh

cd /workspace/dsc-bnn-reproducibility/primary/dsh-resnet18-cifar10
bash scripts/run_review_protocol.sh
```

The default data directory is `/workspace/data`. Override it when necessary:

```bash
DATA_ROOT=/path/to/data GPU_ID=0 WORKERS=4 bash scripts/run_review_protocol.sh
```

The primary launchers check all requested runs before training. Completed runs must have matching settings, seed and method, a consistent epoch history and the first checkpoint with maximum validation accuracy. Missing test results can be restarted from epoch one with the same settings. Use a new `OUT_DIR` for a different configuration. Do not use `--overwrite` to resume training.

## Additional experiments

### Surrogate windows, sensitivity and training cost (Tables 6–9)

To check just the additional comparisons from the repository root:

```bash
python controls/analyze.py --check
```

See [the experiment guide](controls/README.md) for training commands, schedule definitions and the statistical protocol. [Processed results](results/controls/) include the individual seeds and the measured epochs for each timing repeat.

The following scripts run from the repository root. Preview one model's 40 fixed and 10 independent linear runs without starting training:

```bash
MODEL=mlp bash run_round3_queue.sh --dry-run
```

For the full protocol, first verify the fixed 1.0 boundary on MLP. The reference run selected epoch 10 and achieved 95.75% test accuracy. If the check fails, inspect the environment before running the other jobs.

```bash
MODEL=mlp GPU_ID=0 ALPHAS=1.0 SEEDS=2026 DATA_ROOT=/workspace/data bash run_round3_fixed_alpha.sh
```

Run each model on its assigned machine. Use GPU_ID=0 for a single visible GPU.

```bash
MODEL=mlp GPU_ID=0 DATA_ROOT=/workspace/data bash run_round3_queue.sh
MODEL=lenet GPU_ID=0 DATA_ROOT=/workspace/data bash run_round3_queue.sh
```

To run just one job, substitute [run_round3_fixed_alpha.sh](run_round3_fixed_alpha.sh) or [run_round3_linear.sh](run_round3_linear.sh) for the queue script. The matched schedule, sensitivity and timing experiments use [separate jobs](controls/README.md#run-training).

### ReSTE comparison

```bash
cd /workspace/dsc-bnn-reproducibility/extensions/dsh-mlp-mnist
bash scripts/run_reste_baseline.sh
```

Run the same command in the LeNet and ResNet18 directories.

### Cosine learning-rate comparison

```bash
cd /workspace/dsc-bnn-reproducibility/extensions/dsh-mlp-mnist
bash scripts/run_standard_lr.sh

cd /workspace/dsc-bnn-reproducibility/extensions/dsh-lenet-mnist
bash scripts/run_standard_lr.sh
```

### LeNet controller ablation

```bash
cd /workspace/dsc-bnn-reproducibility/extensions/dsh-lenet-mnist
bash scripts/run_ablation.sh
```

The ablation includes flip-only, gradient-only, additive score, no EMA, no reference, pure-EMA reference, and fixed-alpha variants.

## Output structure

Each completed run produced by a launcher contains:

```text
seed_*/
├── run_manifest.json
├── split_manifest.json
├── epoch_metrics.jsonl
├── best_by_validation.pt
├── test_metrics.json
└── train.log
```

`epoch_metrics.jsonl` contains training and validation metrics only. `test_metrics.json` is written after loading the validation-selected checkpoint.

## Validation and analysis

Return to the repository root and activate the environment before running the checks. Validate a primary experiment:

```bash
cd /workspace/dsc-bnn-reproducibility
source .venv/bin/activate
python extensions/validate_protocol_outputs.py \
  --experiment-dir primary/dsh-mlp-mnist/outputs/review_protocol
```

The audit expects one STE and one DSC run for every seed from 2026 to 2045 by default. For a subset, pass the exact list, e.g. `--seeds 2026 2027`. Every requested pair must exist exactly once. Use `--include-invalid` only to inspect smoke runs.

Run the no-training checks for the reviewer extensions:

```bash
python extensions/run_gate0_checks.py --skip-output-audit
```

Processed results used in the revised tables are provided under `results/`. They are small derived files, not checkpoints or raw datasets.

## Reproducibility notes

The fixed data split seed is `1729`. Model seeds are paired across methods. MNIST uses 55,000 training and 5,000 validation samples. CIFAR-10 uses 45,000 training and 5,000 validation samples. The primary runs use seeds `2026` through `2045`. ReSTE and cosine learning-rate runs use seeds `2026` through `2035`. The LeNet ablation uses seeds `2026` through `2030`.

| Model | Optimizer | Learning rate | Weight decay | Scheduler | Batch size |
|---|---|---:|---:|---|---:|
| MLP–MNIST | Adam | 0.0004 | 0 | Constant | 64 |
| LeNet–MNIST | Adam | 0.0004 | 0 | Constant | 64 |
| ResNet18–CIFAR-10 | Adam | 0.0001 | 0.00005 | Cosine | 512 |

DSC uses `alpha_init=0.03`, `beta=0.9`, and `eta=0.002`. The final target layer uses an update-rate multiplier of `0.7`. DSC targets `fc1` and `fc2` in MLP and LeNet, and `fc` in ResNet18. Activation surrogates remain the fixed clipped STE in all experiments. Runs use deterministic seeds for Python, NumPy, and PyTorch, together with deterministic CUDA and cuDNN settings where supported.

## Citation

Citation metadata is provided in [CITATION.cff](CITATION.cff). Add the final publication DOI after it is assigned.

## License

This project is released under the [MIT License](LICENSE).
