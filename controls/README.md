# Boundary controls, sensitivity and training cost

Run the commands from the repository root. In the code, `dsh` denotes DSC.

## Check the published numbers

With Python 3.10+, NumPy and SciPy installed:

```bash
python controls/analyze.py --check
```

This needs no GPU or datasets. It reconstructs the two reference schedules, checks the boundary means in Section V-G and recomputes Tables 6–9 from the [processed observations](../results/controls/). It uses the matching DSC rows from [the primary results](../results/main/paired_test_accuracy_detailed.csv), not the average across all 20 seeds.

## Experiments

| Job | Models | Runs | Setting |
|---|---|---:|---|
| `matched` | MLP, LeNet | 20 | Table 6: linear expansion to the mean final DSC boundary of each layer |
| `linear` | MLP, LeNet | 20 | Table 6: linear expansion to 1.0, independent of DSC |
| `fixed` | MLP, LeNet | 80 | Table 7: the same constant boundary in fc1 and fc2, 0.1, 0.2, 0.3 or 0.5 |
| `sensitivity` | LeNet | 40 | Table 8: change only eta to 0.001 or 0.004, or only the initial boundary to 0.01 or 0.1 |
| `timing` | MLP, LeNet, ResNet18 | 18 | Table 9: three pairs of STE and DSC runs per model |

Accuracy runs use MNIST, seeds 2026–2035 and 500 epochs. The split seed is 1729. Selection uses the first checkpoint with the highest validation accuracy. The test set is evaluated once. The original five-seed ablation in Table 4 used a fixed boundary of 0.03 and is [reported separately](../results/ablation/).

Both linear schedules start at 0.03. Epoch e uses the value after e − 1 updates. The endpoint is stored after update 500. The matched schedule uses the mean of the epoch 500 boundaries over seeds 2036–2045 for each layer, not the last 50 epoch means in Section V-G. The independent schedule does not read reference values.

The adapters use the existing trainers. `primary_adapter.py` runs the matched schedule, sensitivity and timing jobs. `window_adapter.py` uses the MNIST trainers in `extensions/` with the update rate set to zero for the independent linear and fixed schedules. The public launcher replaces the original machine queues and collection tools. It does not enforce a particular GPU model.

## Run training

Use the [repository setup](../README.md#setup) and activate the environment. The default dataset root is `/workspace/data`; override it with `--data-root`. The trainers use torchvision to download missing datasets.

```bash
source .venv/bin/activate
python controls/run.py --model mlp --job fixed --dry-run
python controls/run.py --model lenet --job sensitivity --smoke
```

A dry run prints the plan. A smoke test uses one configuration and seed, two CPU epochs and one batch per split. Smoke results are isolated and cannot be used in the analysis.

For the recorded setup use Python 3.10, PyTorch 2.9.1 and torchvision 0.24.1 with CUDA 12.6. The MLP, LeNet and ResNet18 jobs used an RTX 3070, RTX 3070 Ti and RTX 4090, with 2, 4 and 8 data workers respectively. Full runs require CUDA. First check the MLP fixed boundary of 1.0 against the original STE run (seed 2026, epoch 10, 95.75%). This check is not a table entry.

```bash
python controls/run.py --model mlp --job identity
```

If the check differs, inspect the environment before continuing. Run each model on its corresponding machine. For multiple machines, merge their distinct model directories under `outputs/controls/` before collecting.

```bash
for model in mlp lenet; do
    for job in matched linear fixed; do
        python controls/run.py --model "$model" --job "$job" || exit 1
    done
done
python controls/run.py --model lenet --job sensitivity
for model in mlp lenet resnet18; do
    python controls/run.py --model "$model" --job timing || exit 1
done
```

The launcher skips completed runs and stops on incomplete runs. Use `--outputs` to choose a fresh root. Each run writes `train.log`, `epoch_metrics.jsonl` and `test_metrics.json` in its run directory.

The [root scripts](../README.md#additional-experiments) call the same launcher. Use `MODEL=mlp` or `MODEL=lenet`, `GPU_ID` and `DATA_ROOT`. The default interpreter is `.venv/bin/python` if present, otherwise `python3`. Override it with `PYTHON_BIN`. Leave `ALPHAS` and `SEEDS` unset except for the MLP identity check. The queue stops if a job fails. Both the scripts and Python commands use the same output layout:

```text
outputs/controls/<model>/alpha_0p1/seed_2026/
outputs/controls/<model>/linear_0p03_to_1/seed_2026/
outputs/controls/<model>/timing/repeat_1/ste/
```

Do not run simultaneous timing jobs on the same GPU. Timing uses seed 2026, one warmup epoch and 20 measured epochs per run. STE runs first in pairs 1 and 3; DSC runs first in pair 2. The summary averages the three paired percentage changes in mean epoch time and the three differences in peak allocated memory. These are observations on the recorded machines, not portable timing targets.

## Analyze new runs

```bash
python controls/collect.py --destination outputs/observations
python controls/analyze.py --input outputs/observations --save outputs/summaries
```

Use new destination directories. Collection expects all 160 accuracy and 18 timing runs. The comparison uses the published DSC baseline. To reconstruct the reference endpoints and the diagnostic means separately after running all primary models with their default output paths:

```bash
python controls/boundaries.py --primary primary --diagnostics --destination outputs/boundaries
```

The analysis reports pointwise 95% paired Student t intervals. Exact two-sided signed-rank tests omit zeros, use average ranks for ties and enumerate all sign assignments. Holm correction is applied separately to each linear schedule (two comparisons each), the eight fixed windows and the four sensitivity variants. The difference is DSC minus comparator in Tables 6–7 and variant minus default DSC in Table 8.
