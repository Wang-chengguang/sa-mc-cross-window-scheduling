# State-Aware Asynchronous Cross-Window Coordination (SA-MC)

Implementation of a state-aware asynchronous cross-window coordination framework for embodied multi-agent scheduling in flexible job shops with constrained AGV transportation resources.

## Repository Structure

```text
.
├── _compat.py                       # Path & optional Ray stub compatibility layer
├── core/
│   ├── ledger.py                    # Immutable window ownership & 6-state operation ledger
│   ├── exogenous_rng.py             # Common Random Numbers (CRN) exogenous RNG streams
│   ├── cross_window_env.py          # Continuous cross-window FJSP-AGV simulation environment
│   ├── boundary_controller.py       # Boundary admission & iterative multi-commit controller
│   ├── features_and_baselines.py    # Candidate feature extraction & rule-based baselines
│   ├── state_aware_policy.py        # Decoupled global/candidate hyper-gating dynamic scorer
│   └── emadrl_lower_policy.py       # Frozen EMADRL PPO batched inference wrapper
├── step1_env_audit.py               # Environment & dependency audit
├── step1_generate_manifest.py       # Train/validation/test instance split manifest generator
├── step1_generate_global_and_local.py  # Global & windowed schedule instance generator
├── step1_run_b0_baseline.py         # Original windowed environment baseline runner
├── step2_verify_p0.py               # Ledger & invariant unit tests
├── step2_verify_b0_b1_equiv.py      # Step-by-step B0 vs. B1 strict equivalence test
├── step3_p1_opportunity_probe.py    # Tail-window opportunity probe
├── collect_branches.py              # Paired counterfactual rollout collector (Round 1)
├── collect_branches_r2.py           # Paired counterfactual rollout collector (Round 2)
├── train_release.py                 # Supervised quantile release model trainer
├── train_direct_policy.py           # Linear residual NES policy trainer
├── train_state_aware_policy.py      # State-aware dynamic-weight multi-commit NES trainer
├── p2_patch_rllib.py                # RLlib compatibility patches for upstream EMADRL
├── p2_train_frozen_emadrl.py        # Frozen EMADRL lower-level PPO trainer
├── evaluate_chain.py                # Whole-order chain evaluator
├── step5_run_experiments.py         # Parallel multi-method evaluation & statistical testing
├── step5_bottleneck_analysis.py     # Transport bottleneck intensity correlation analysis
└── step5_plot_figures.py            # Figure generation utilities from local run outputs
```

## Prerequisites

1. Clone the upstream embodied scheduling environment [`emadrl_scheduling`](https://github.com/ClouDaDaDa/emadrl_scheduling) alongside this repository (or set the `EMADRL_REPO` environment variable to its local path):

```bash
git clone https://github.com/ClouDaDaDa/emadrl_scheduling.git ../emadrl_scheduling
# Or point to a custom location:
# export EMADRL_REPO=/path/to/emadrl_scheduling
```

2. Install Python dependencies (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

To train or evaluate with the frozen EMADRL PPO lower-level policy, install `ray[rllib]==2.40.0` in an isolated environment and apply the RLlib compatibility patches via `python p2_patch_rllib.py`.

## Usage Pipeline

### 1. Environment Audit & Instance Generation

```bash
python step1_env_audit.py
python step1_generate_manifest.py
python step1_generate_global_and_local.py
```

### 2. Core Invariant & Equivalence Verification

```bash
python step2_verify_p0.py
python step2_verify_b0_b1_equiv.py
```

### 3. Policy Training

Train the state-aware dynamic-weight multi-commit boundary policy with Common Random Numbers (CRN) Antithetic NES:

```bash
python train_state_aware_policy.py --num-machines 20 --num-transbots 6 --num-jobs 50 --seed 42
```

(Optional) Train a frozen lower-level EMADRL PPO policy:

```bash
python p2_train_frozen_emadrl.py --num-machines 20 --num-transbots 6 --seed 42
```

### 4. Evaluation & Analysis

Run paired multi-method evaluations and statistical tests:

```bash
python step5_run_experiments.py --help
python step5_bottleneck_analysis.py
python step5_plot_figures.py
```

All generated datasets (`data/`), model weights, logs, and figures (`artifacts/`) are excluded from version control via `.gitignore`.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
