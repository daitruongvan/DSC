# Processed results

This directory contains the small derived files used to prepare the revised manuscript tables.

- `main/`: paired 20-seed STE–DSC results and controller diagnostics
- `reste/`: ten-seed DSC–ReSTE comparison
- `standard_lr/`: ten-seed cosine learning-rate comparison
- `ablation/`: five-seed LeNet component ablation
- [controls/](controls/): boundary diagnostics and Tables 6–9. See [training and analysis](../controls/README.md).

| File in `controls/` | Contents |
|---|---|
| `boundary_means.csv` | Per-seed mean boundary over epochs 451–500 for each target layer (Section V-G) |
| `reference_endpoints.csv` | Epoch 500 boundaries from independent DSC seeds 2036–2045, used only by the matched linear schedule |
| `accuracy.csv` | Validation-selected epoch and test accuracy (%) for 160 runs. Join with `main/paired_test_accuracy_detailed.csv` by model and seed. |
| `accuracy_summary.csv` | Paired differences, pointwise 95% intervals, exact and Holm adjusted p values (Tables 6–8) |
| `timing.csv` | 360 measured epochs: seconds and peak allocated GPU bytes (one warmup epoch excluded per run) |
| `timing_summary.csv` | Mean paired time increase (%) and extra peak allocated memory (MiB), Table 9 |

Differences are in percentage points. Tables 6 and 7 use DSC minus comparator; Table 8 uses variant minus default DSC. The `direction` column records this convention.

Raw datasets, checkpoints, and training logs are not stored in Git.
