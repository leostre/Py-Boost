# Does switching between unsigned and signed HASBoost history change when sketching activates?

On Helena and Otto the current adaptive scheduler enabled sketching in every round after the first across five thresholds in the earlier 80% row-budget sweep. This experiment asks whether normalization by the history of gradient **changes** restores sensitivity to the threshold at the 20% row budget. Weighted F1 and timing are secondary outcomes. A lower activation rate alone does not establish a quality or speed gain.

## Implementation specifications

The model hyperparameter `scheduler_modes` accepts `unsigned` or `signed`. Both modes use the scalar change gate. The experiment includes `current` as its control. [Unsigned history (§ 3.19)](../../docs/GLOSSARY.md#term-unsigned-history) · [Signed history (§ 3.20)](../../docs/GLOSSARY.md#term-signed-history)

At tree $t$, let $g_{t,ij}$ and $h_{t,ij}$ be the gradient and Hessian entries for row $i$ and output $j$. For $x\in\{g,h\}$, let $s_t^x$ be the vector of row norms. Both schedulers measure the same total change in gradient norms:

$$
s_{t,i}^{x}=\left\|x_{t,i,:}\right\|_2,\qquad
d_t=\left\|s_t^g-s_{t-1}^g\right\|_1 \quad (t\ge2).
$$

All arms use $\alpha=0.9$, $\varepsilon=10^{-6}$ and the same threshold $\theta$ for enabling and disabling sketching. Given the arm's ratio $r_t$, its sketch decision $b_t$ is

$$
b_1=0,\qquad b_t=\mathbf{1}\{r_t<\theta\}\quad(t\ge2).
$$

### Current callback

Maintain a per-row moving average $L_t^x$ of norm **levels**. At tree $t$, the gate and the ranking weights both read the previous level history:

$$
L_0^x=\mathbf{0},\qquad L_t^x=\alpha L_{t-1}^x+(1-\alpha)s_t^x\quad(t\ge1).
$$

$$
r_t^{\mathrm{current}}=\frac{d_t}{\left\|L_{t-1}^g\right\|_1+\varepsilon},
\qquad R_t^x=L_{t-1}^x.
$$

### Unsigned history

The runner instantiates `UnsignedHistory`, a subclass of `WeightedHistorySampling`. In `before_iteration`, it saves the previous gradient and Hessian histories as ranking references, then computes the gate score from the current gradient norms. Its inherited `_update_history` advances the level EMAs after the gate decision. The saved references still point to the previous arrays when the builder calls `make_decision` for this tree. [Runner](run.py) · [Experimental callbacks](../../py_boost/gpu/accumulation/history_modes.py) · [Inherited update and weighting](../../py_boost/gpu/accumulation/history_callback.py)

Maintain a scalar moving average $A_t$ of total **changes**. The gate reads $A_{t-1}$ before incorporating $d_t$. Ranking still reads the previous level history:

$$
A_1=0,\qquad A_t=\alpha A_{t-1}+(1-\alpha)d_t\quad(t\ge2).
$$

$$
r_t^{\mathrm{unsigned}}=\frac{d_t}{A_{t-1}+\varepsilon},
\qquad R_t^x=L_{t-1}^x.
$$

Thus the scalar change denominator on tree 2 is $\varepsilon$. Under the current gate it is $(1-\alpha)\lVert s_1^g\rVert_1+\varepsilon$.

### Signed history

**Gate.** On tree $t\ge2$, the inherited gate uses the current gradient change $d_t$ and its previous scalar moving average $A_{t-1}$. These correspond to `mass` and `delta_mass_ema` at the point where the code computes `ratio`.

$$
r_t=\frac{d_t}{A_{t-1}+\varepsilon},\qquad b_t=\mathbf{1}\{r_t<\theta\}.
$$

**Ranking.** After deciding $b_t$, the callback updates a separate per-row history for each $x\in\{g,h\}$ on every round:

$$
D_1^x=\mathbf{0},\qquad
D_t^x=\alpha D_{t-1}^x+(1-\alpha)(s_t^x-s_{t-1}^x)\quad(t\ge2).
$$

On an enabled round the builder uses these updated histories directly in the ranking weights:

$$
w_{t,ij}=1-\sigma\!\left[
\left(\frac{g_{t,ij}}{|D_{t,i}^g|+\varepsilon}-1\right)
\left(\frac{h_{t,ij}}{|D_{t,i}^h|+\varepsilon}-1\right)
\right].
$$

Thus $D_t$ affects which rows and outputs are chosen for tree $t$. Through that tree's predictions it can also affect later gradients and gate decisions. [Gate and history update](../../py_boost/gpu/accumulation/history_modes.py) · [Weight calculation](../../py_boost/gpu/accumulation/history_callback.py)

**One-row example.** For gradient norms 10, 8, 8.1 across three rounds, both history modes compute $d_2=2$, $A_2=0.2$ and $r_3=0.1/(0.2+\varepsilon)$. Both enable sketching on tree 3 at threshold 1.0. Their gradient references for ranking differ: `unsigned` uses $L_2^g=1.7$, while `signed` uses $D_3^g=-0.17$ (absolute magnitude 0.17 in the weight formula).

### Ranking on enabled rounds

Each arm substitutes its own $R_t^g,R_t^h$ above into the same sigmoid weight. Here $\sigma(z)=1/(1+e^{-z})$:

$$
w_{t,ij}=1-\sigma\!\left[
\left(\frac{g_{t,ij}}{|R_{t,i}^g|+\varepsilon}-1\right)
\left(\frac{h_{t,ij}}{|R_{t,i}^h|+\varepsilon}-1\right)
\right].
$$

**From weights to selected indices.** In all three experimental arms the shared top-k sampler scores row $i$ by $\sum_j w_{t,ij}+\tau$ and output $j$ by $\sum_i w_{t,ij}+\tau$, with $\tau=10^{-3}$. It normalizes the two marginals separately, takes the largest $\max(1,\lfloor 0.2n\rfloor)$ row scores and five output scores, then sorts the selected indices. The tree builder applies the output indices to gradient/Hessian columns and takes input feature indices from its feature sampler. [Experimental top-k](../../py_boost/gpu/accumulation/sketches/sketch_methods.py) · [Marginal scores](../../py_boost/multioutput/sketch_decision.py) · [Builder](../../py_boost/gpu/tree.py)

**Scope of the historical restoration.** The historical scheduler docstring describes the denominator as a norm of a row-history vector. Its executable return path divides by `aggregated_norm_history + eps`, the scalar EMA $A_{t-1}+\varepsilon$ reproduced by both history modes. The historical top-k sampler ranked rows by their weight-vector L2 norm and outputs by their mean squared weight. Those historical scores can give a different ordering from the sums above. The reported `signed − unsigned` contrast therefore measures the combined effect of changing the ranking history and its read timing under the shared experimental top-k sampler. [Historical gate](https://github.com/leostre/Py-Boost/blob/f2ae76a0aec952026be5123135e7a060a19838a4/py_boost/gpu/accumulation/history_callback.py#L115-L128) · [Historical top-k](https://github.com/leostre/Py-Boost/blob/f2ae76a0aec952026be5123135e7a060a19838a4/py_boost/gpu/accumulation/sketches/sketch_methods.py)

The row and output rankings affect subsequent trees. The two history modes can therefore have different observed activation rates even though they use the same gate equation. [Historical callback](https://github.com/leostre/py-boost/blob/f2ae76a0aec952026be5123135e7a060a19838a4/py_boost/gpu/accumulation/history_callback.py) · [Current callback](../../py_boost/gpu/accumulation/history_callback.py) · [Current EMA and threshold functions](../../py_boost/multioutput/history_state.py) · [Experimental legacy variants](../../py_boost/gpu/accumulation/history_modes.py)

## Paired design and interpretation

The [runner](run.py) fits each arm at thresholds 0.75, 1.0, 1.2, 1.5, and 2.0 in each of five matched folds on each dataset (150 full fits). It uses the same seed-42 80/20 development/test split and five shuffled development folds as the previous benchmark. Within each dataset/fold block the arm and threshold order is shuffled with seed 42. The held-out test set is shared across folds. Use validation loss for stopping and treat paired test results as descriptive.

All arms use five top-ranked outputs and 20% top-ranked rows on enabled rounds, full rows and outputs on disabled rounds, all input features, and full-data leaf estimates. The shared sigmoid weight is one minus the sigmoid of the product of the centered gradient and Hessian ratios. Both history modes reuse the corrected tree-builder decision interface. This isolates callback behavior from the historical output-to-feature indexing error. Depth/L2 are 6/10 for Helena and 8/1 for Otto. Learning rate is 0.015, minimum leaf size is 1, maximum rounds are 20,000 and validation patience is 500. Fixed-order GPU histogram and leaf reductions are enabled in every arm. Use the concurrent current arm for timing comparisons.

For each dataset and threshold report the five paired activation-rate differences, `unsigned − current`, and their mean. The rate is applied sketches divided by **all attempted rounds**, including early-stopping patience. For threshold sensitivity compare the endpoint spread (rate at 2.0 minus rate at 0.75) within each fold and then across arms. The predicted effect is a lower rate at 0.75 and a larger endpoint spread for unsigned history. Failure to see either direction weakens this explanation. Compare `signed − unsigned` to quantify the additional effect of restoring the ranking histories. Report paired weighted F1, training time and inference time alongside activation. Keep datasets separate.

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
# Select one history mode plus the current control (default: both modes plus current).
PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py scheduler_modes=signed plan_only=true
# Inspect resolved settings, then run either profile.
PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py --cfg job --resolve
PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py protocol=smoke data=/path/to/processed
PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py data=/path/to/processed
```

The smoke check uses fold 0, threshold 1.0 and 25 rounds on both datasets (six fits). A new run needs a fresh output directory. With `resume=true`, the runner checks `manifest.json`, resolved settings, the schedule, code revision and source digest, package versions, hashes of processed files and the actual split indices before reusing a fold. Moving identical data is allowed. Old arm labels (`legacy_gate` → `unsigned`, `legacy_callback` → `signed`) are accepted in schedules and fold records only with matching evidence. Keep archives without that evidence for read-only analysis and use a new directory for new runs.

A completed fold must have a unique MLflow run ID, a finished active run with matching parameters, metrics and record digest, and a matching compressed trace. Failed attempts stay in the log and can be retried under new IDs. Incomplete lines, duplicate successes and unaccounted finished runs block continuation. Use one writer per output directory.

Full results default to `artifacts/full/` beside the runner. Hydra overrides such as `output=/path/to/new-directory` are supported. Each new run saves its resolved settings in `config.yaml`. Inspect `schedule.json`, `folds.jsonl`, and the local MLflow store `mlflow.db`. Each fit also saves a compressed JSONL trace locally and as an MLflow artifact with the one-based iteration, observed ratio, gate decision and actual application. A missing ratio on the first round is recorded as null. MLflow metrics retain the existing fold suffixes, including `f1_fold_0`, `train_time_fold_0` and `inference_time_fold_0` (both times in milliseconds).

## Results on Helena and Otto

![Fraction of all attempted boosting rounds with sketching at each stabilization threshold on Helena and Otto](figures/sketching-vs-threshold.png)

![Weighted F1 versus training time for the scheduler variants and baselines on Helena and Otto](figures/f1-training.png)

![Weighted F1 versus inference time for the scheduler variants and baselines on Helena and Otto](figures/f1-inference.png)
