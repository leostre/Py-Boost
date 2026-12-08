# Does restoring the legacy HASBoost callback change when sketching activates?

On Helena and Otto the current adaptive scheduler enabled sketching in every round after the first across five thresholds in the earlier 80% row-budget sweep. This experiment asks whether normalization by the history of gradient **changes** restores sensitivity to the threshold at the 20% row budget. Weighted F1 and timing are secondary outcomes. A lower activation rate alone does not establish a quality or speed gain.

## What changed between the schedulers

Let `s_t[i]` be the L2 norm across outputs of the gradient for training row `i` before tree `t`. Both gates use the same numerator `d_t = sum_i |s_t[i] - s_(t-1)[i]|`. Both skip tree 1, use the previous history for the gate, and enable sketching when the ratio is strictly below the threshold. In this experiment alpha is 0.9, epsilon is 1e-6, and the enable and disable thresholds are equal.

| Arm | Denominator before tree t, plus epsilon | History used to rank rows and outputs on an enabled round |
|---|---|---|
| `current` | Sum of the absolute entries of the previous vector EMA of per-row gradient **norm levels** | Previous round’s per-row EMAs of gradient and Hessian norm levels |
| `legacy_gate` | Previous scalar EMA of aggregate **change** d | Same previous-round level EMAs as `current` |
| `legacy_callback` | Same scalar change EMA as `legacy_gate` | Per-row EMAs of **signed changes** in gradient and Hessian norms, including the current round’s change |

The current level EMA starts at zero and consumes the first norm vector on tree 1. The legacy scalar EMA starts at zero, with its first observation on tree 2. Thus on tree 2 the legacy ratio is `d_2 / epsilon`; a zero change can still enable sketching. Thereafter the scalar update is `A_t = alpha * A_(t-1) + (1-alpha) * d_t`. The legacy ranking histories also start at zero on tree 1. Only those ranking histories average signed changes. The historical callback’s `stabilization_window` setting does not enter its gate calculation. The implemented equations are in the [historical callback](https://github.com/leostre/py-boost/blob/f2ae76a0aec952026be5123135e7a060a19838a4/py_boost/gpu/accumulation/history_callback.py), [current callback](../../py_boost/gpu/accumulation/history_callback.py), and [current EMA and threshold functions](../../py_boost/multioutput/history_state.py).

Small changes around large gradient levels can yield a tiny current ratio. The same changes can yield a legacy ratio near one when comparable to recent changes. Consequently the same numeric threshold can select very different rounds. Each fitted arm subsequently produces its own gradients, so differences later in training also include feedback from earlier decisions.

## Paired design and interpretation

The [runner](run.py) fits each arm at thresholds 0.75, 1.0, 1.2, 1.5, and 2.0 in each of five matched folds on each dataset (150 full fits). It uses the same seed-42 80/20 development/test split and five shuffled development folds as the previous benchmark. Within each dataset/fold block the arm and threshold order is shuffled with seed 42. The held-out test set is shared across folds. Use validation loss for stopping and treat paired test results as descriptive.

All arms use five top-ranked outputs and 20% top-ranked rows on enabled rounds, full rows and outputs on disabled rounds, all input features, and full-data leaf estimates. The shared sigmoid weight is one minus the sigmoid of the product of the centered gradient and Hessian ratios. The legacy arms reuse the corrected tree-builder decision interface. This isolates callback behavior from the historical output-to-feature indexing error. Depth/L2 are 6/10 for Helena and 8/1 for Otto. Learning rate is 0.015, minimum leaf size is 1, maximum rounds are 20,000 and validation patience is 500. Fixed-order GPU histogram and leaf reductions are enabled in every arm. Use the concurrent current arm for timing comparisons.

For each dataset and threshold report the five paired activation-rate differences, `legacy_gate − current`, and their mean. The rate is applied sketches divided by **all attempted rounds**, including early-stopping patience. For threshold sensitivity compare the endpoint spread (rate at 2.0 minus rate at 0.75) within each fold and then across arms. The predicted effect is a lower rate at 0.75 and a larger endpoint spread for the legacy gate. Failure to see either direction weakens this explanation. Compare `legacy_callback − legacy_gate` to quantify the additional effect of restoring the ranking histories. Report paired weighted F1, training time and inference time alongside activation. Keep datasets separate.

### Experimental units, replication and missing fits

One model fit receives one callback and threshold combination. The full design is a 3 × 5 factorial in ten complete dataset/fold blocks. Each block contains all 15 combinations once. Dataset order is fixed, with Helena followed by Otto; execution order within each fold is randomized to distribute warm-up and machine-load effects across treatments. Record elapsed time on the same GPU. Dataset-level timing differences can include time-of-run effects.

The five folds reuse training observations and the same held-out test set. Show the five within-fold contrasts and their mean per dataset. Round counts describe scheduler behavior within a fit. The five-fold budget was carried over from the benchmark; it supports a descriptive comparison, with no power calculation or significance claim. Use complete matched pairs for each contrast and report the denominator and any failed or missing fits. Interim reports track progress. The stopping rule for the study is completion of the planned matrix, with validation early stopping inside each fit.

### Configuration and provenance

The [Hydra configuration](config/experiment.yaml) records the control and treatment arms, seed, split, dataset-specific tree parameters and shared model settings. The [full](config/protocol/full.yaml) and [smoke](config/protocol/smoke.yaml) profiles define the fold IDs, thresholds and maximum rounds. The migrated full profile reproduces the schedule of the experiment launched at commit `6b712ab`. The expanded design documentation was added after that launch.

## Running and inspecting the experiment

Install the pinned Hydra and OmegaConf versions from [the experiment requirements](../../experiments/requirements.txt). From the repository root in the project CUDA environment, provide the SketchBoost processed directory containing `data_info.pkl` and the Helena/Otto data and target pickles. The runner uses CuPy, MLflow, joblib, and scikit-learn (tested with scikit-learn 1.5.2).

```bash
# Print the seeded schedule on CPU.
PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py plan_only=true
# Inspect resolved settings, then run either profile.
PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py --cfg job --resolve
PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py protocol=smoke data=/path/to/processed
PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py data=/path/to/processed
```

The smoke check uses fold 0, threshold 1.0 and 25 rounds on both datasets (six fits). Each invocation needs a fresh output directory. Full results default to `artifacts/full/` beside the runner. Hydra overrides such as `output=/path/to/new-directory` are supported. Each new run saves its resolved settings in `config.yaml`. Inspect `schedule.json`, `folds.jsonl`, and the local MLflow store `mlflow.db`. Each fit also saves a compressed JSONL trace locally and as an MLflow artifact with the one-based iteration, observed ratio, gate decision and actual application. A missing ratio on the first round is recorded as null. MLflow metrics retain the existing fold suffixes, including `f1_fold_0`, `train_time_fold_0` and `inference_time_fold_0` (both times in milliseconds).
