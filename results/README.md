# Processed results

This directory contains the small derived files used to prepare the revised manuscript tables.

- `main/`: paired 20-seed STE–DSC results and controller diagnostics
- `reste/`: ten-seed DSC–ReSTE comparison
- `standard_lr/`: ten-seed cosine learning-rate comparison
- `ablation/`: five-seed LeNet component ablation
- [controls/](controls/): boundary diagnostics and Tables 6–9. See [training and analysis](../controls/README.md).

Run `python scripts/check_results.py` from the repository root. The Table 5 observations are in [main/diagnostics_per_seed.csv](main/diagnostics_per_seed.csv). Each row averages epochs 451–500 for one method, model and seed. For repeated flips this is the mean of cumulative fractions, not a count restricted to the last 50 epochs. The check applies Holm correction to the nine model and metric comparisons shown in Table 5 only.

| File in `controls/` | Contents |
|---|---|
| `boundary_means.csv` | Per-seed mean boundary over epochs 451–500 for each target layer (Section V-G) |
| `reference_endpoints.csv` | Epoch 500 boundaries from independent DSC seeds 2036–2045, used only by the matched linear schedule |
| `accuracy.csv` | Validation-selected epoch and test accuracy (%) for 160 runs. Join with `main/paired_test_accuracy_detailed.csv` by model and seed. |
| `accuracy_summary.csv` | Paired differences, pointwise 95% intervals, exact and Holm adjusted p values (Tables 6–8) |
| `timing.csv` | 360 measured epochs: seconds and peak allocated GPU bytes (one warmup epoch excluded per run) |
| `timing_summary.csv` | Mean paired time increase (%) and extra peak allocated memory (MiB), Table 9 |

Differences are in percentage points. Tables 6 and 7 use DSC minus comparator; Table 8 uses variant minus default DSC. The `direction` column records this convention.

## Numerical conventions

For Tables 2–5, the archived analyses use SciPy's automatic Wilcoxon method on the original differences without rounding. For accuracy, the verifier also checks ranks using differences in the number of correct predictions out of 10,000. This avoids breaking ties due to floating point subtraction. For the LeNet ablation without EMA, the raw two-sided p value is 0.6250 under the original computation and 0.6875 with integer counts. The Holm adjusted value is 1.0000 in both cases. The archived files retain the original values.

For Tables 6–8 the analysis rounds differences to ten decimal places in percentage points before ranking and enumerates all sign assignments. This preserves ties at the resolution of the test set. See [the experiment guide](../controls/README.md).

Raw datasets, checkpoints, and training logs are not stored in Git.
