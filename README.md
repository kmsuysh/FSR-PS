# Constrained Online Feature Refreshing for Distributed Inference with Stale Inputs

Synthetic experiments and reference results for the AAAI-27 paper *Constrained Online Feature Refreshing for Distributed Inference with Stale Inputs*.

## Quick start

Use Python 3.10.20 and install the dependencies from the repository root:

```shell
python -m pip install -r requirements.txt
python run.py policy-table --smoke
```

Install Times New Roman to render the paper figures. To run the full Fig. 1 experiment:

```shell
python run.py policy-sweeps
```

## Reproducing the results

The repository includes the [Fig. 1 sweep data](outputs/policy_comparison/figure1_sweeps.csv), [Table 2 policy results](outputs/policy_comparison/representative_seed.csv), and [synthetic appendix outputs](outputs/). The full experiments use rollout seeds **0–9**. Run the commands below from the repository root.

| Paper result | Command | Environment seed |
|---|---|---:|
| Fig. 1 · Policy comparison | `python run.py policy-sweeps` | 14829 |
| Table 2 · Representative setting | `python run.py policy-table` | 14829 |
| Figs. 3–4, Table 4 · Controlled score perturbations | `python run.py perturb-linear` | 77 |
| Table 5 · Linear random walk | `python run.py random-walk` | 42 |
| Figs. 5–7 · Nonlinear score perturbations | `python run.py perturb-nonlinear` | 77 |
| Figs. 8–10 · Learned-score evaluation | `python run.py learned-scores` | 42 |
| Fig. 11 · Bound terms versus V | `python run.py bound-terms` | 42 |
| Tables 6–7 · Budget control | `python run.py budget-control` | 77 |
| AR(1) coefficient comparison | `python run.py estimate-rho` | 42 |

<details>
<summary>Optional settings (the commands above use the paper defaults)</summary>

- **Short run.** append `--smoke`. For one rollout seed, use `--rollout-seed 3` with `perturb-linear` or `random-walk`.
- **Saved results.** add `--save-csv` to `policy-sweeps` to keep the Fig. 1 data. Use `--plot-only` with `learned-scores`, `bound-terms`, `budget-control`, or `estimate-rho` to redraw existing results.
- **Seed switch.** in `controlled_score_perturbations/linear.py`, `controlled_score_perturbations/nonlinear.py`, `linear_random_walk/validate.py`, and `budget_control/sweep.py`, `seed_mode=True` uses seeds 0–9 for full runs. Set it to `False` for seed 0 only.
- **Budget switches** in `budget_control/sweep.py`. Both `v_mode` and `eta_mode` default to `True`. Set either to `False` to skip that sweep. Keep at least one enabled. `fixed_mode=False` uses per-slot sum normalization. `True` uses a fixed scale. `mlp_train_mode=True` trains and saves the predictor. `False` loads the saved model.

</details>
