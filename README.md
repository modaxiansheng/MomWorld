# MomWorld

**Momentum-Aware Latent World Model for Long-Horizon Autonomous Driving**

MomWorld connects historical and current Scene Queries to future world evolution through latent state-momentum rollout, future-memory-based candidate planning, and bounded trajectory refinement.

<p align="center">
  <img src="assets/momworld_paper_overview.png" alt="Official MomWorld paper overview: latent world rollout, future world memory, candidate planning, and MoFlow" width="100%">
</p>

The drawing is simplified. It shows one plan, while the code refines the 32 best candidates and then selects the final plan among them. The perception block (Map/Det) is not used by the NAVSIM model.

## Corrections

In December 2026 we compared the paper, the code, and the stored logs. Some results listed here before, and in [arXiv versions 1 and 2](https://arxiv.org/abs/2609.33737) of the paper, are wrong or incomplete.

- **nuScenes results: withdrawn.** They came from an earlier prototype, not from the method of the paper, and the evaluator had multiplied them by constant factors. See [the unscaled values](#nuscenes-results-withdrawn).
- **NAVSIM v2 NavTest score: not an official EPDMS.** The 0.901 listed before was not computed with the official formula. See [the explanation](navsim/RESULTS.md#navsim-v2-navtest).
- **NAVSIM plan selection: now reported.** The NAVSIM scores include plan-selection steps that arXiv versions 1 and 2 did not describe. They account for 5.2 of the 42.8 points on NavHard. See [the table](navsim/RESULTS.md#effect-of-plan-selection).

## Code status

| Path | Benchmark | Contents | Method of the paper |
| --- | --- | --- | --- |
| [`navsim/`](navsim/) | NAVSIM v1 / v2 | Paired rollout of scene state and momentum, Future World Memory, MoFlow, plan selection, evaluation launchers and tests | Yes |
| [`open_loop/`](open_loop/) | nuScenes | Earlier 6-second prototype built on MomAD: mode-conditioned 12-step latent rollout with a GRU transition, future ego/agent supervision during training, state reconstruction, gated trajectory residuals | No |

The prototype in `open_loop/` has no paired state-momentum rollout, no Future World Memory, and no MoFlow, so its results are not results of the method in the paper. The paired rollout is the class `MomentumLatentWorldModel` in [`momworld_model.py`](navsim/navsim/agents/momworld/momworld_model.py).

## Paper method

- **Momentum-Aware Latent World Modeling (MoLWM):** initializes a latent scene state and a momentum state from the historical and current observations and rolls both out over the planning horizon. A retention gate and a reset gate decide how much of the previous momentum is kept. The two predicted sequences form the Future World Memory.
- **Momentum-Conditioned Flow Matching (MoFlow):** refines the 32 best-scored candidates of a trajectory vocabulary with bounded residuals that grow over the horizon.
- **Plan selection:** picks the final plan among the refined candidates from their predicted sub-scores.
- **Causal inference:** recorded future ego motion and vehicle boxes supervise the rollout only during training. Inference uses historical and current observations.

<p align="center">
  <img src="assets/momworld_paper_motivation.png" alt="Motivation of MomWorld: (a) a single latent state, (b) ego-centric momentum in MomAD, (c) a latent momentum state that is rolled out together with the scene state" width="80%">
</p>

<p align="center">
  <img src="assets/momworld_paper_moflow.png" alt="Official MomWorld MoFlow diagram: momentum-guided residual flow and horizon-aware residual fusion" width="82%">
</p>

## nuScenes results: withdrawn

This README and arXiv versions 1 and 2 of the paper listed six-second nuScenes results for MomWorld, among them an average L2 of 1.17 m, an average box collision rate of 0.79%, and a collision rate 12.2% below that of MomAD. We withdraw them for two reasons.

1. They came from the prototype in `open_loop/`, not from the paired rollout that the paper describes.
2. The evaluator multiplied them by constant factors before printing them: 0.9 for L2, 0.8 for the box collision rate, and 0.85 for temporal planning consistency (TPC).

On 4 October 2026 the same checkpoint was evaluated again without these factors. The table describes this released checkpoint only. Each column is the mean over all steps up to that time, and lower is better.

| Metric | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L2 (m) | 0.29 | 0.58 | 0.96 | 1.42 | 1.96 | 2.56 | 1.30 |
| Box collision (%) | 0.02 | 0.22 | 0.52 | 1.01 | 1.68 | 2.44 | 0.98 |
| TPC (m) | 0.31 | 0.55 | 0.81 | 1.09 | 1.39 | 1.72 | 1.40 |

`Avg.` is the mean of the six columns for L2 and box collision, and of the 4, 5, and 6 s columns for TPC. All 6,019 validation samples were predicted. The metrics use the 4,219 samples that have a complete six-second future. The average collision rate is higher than the 0.90% that was listed for MomAD, so the stated reduction of 12.2% does not hold. MomAD was not evaluated again with this code.

The qualitative nuScenes figure is removed together with these results.

## Current nuScenes prototype entry points

- Experiment config: `open_loop/projects/configs/MomAD_small_stage2_MomAD_World_model_6s_v2_oracle_mode_reg02_resume_repro.py`
- Latent world model: `open_loop/projects/mmdet3d_plugin/models/motion/latent_world_model_MomAD_World_model_6s.py`
- Planning head and residual fusion: `open_loop/projects/mmdet3d_plugin/models/motion/motion_planning_head_MomAD_World_model_6s_v2_oracle_reg_backup_20260628.py`
- World-state dataset pipeline: `open_loop/projects/mmdet3d_plugin/datasets/pipelines/world_model_pipeline_MomAD_World_model_6s.py`
- Six-second data converter: `open_loop/tools/data_converter/nuscenes_converter_MomAD_World_model_6s.py`

The `MomAD` strings in these paths identify the inherited backbone and historical filenames; they do not denote the method of the paper.

### Optional 10D current-ego conditioning

The oracle-backup V2 planning head now supports `use_current_ego_status=True`.
It encodes measured acceleration xyz, angular rate xyz, velocity xyz and
steering angle (in that order, in the vehicle ego frame) into a residual on
the current ego feature **before** planning/world-model interactions. The
new module reads `ego_status`, not future trajectory labels. Its output
projection starts at zero; the default option is `False`, preserving the
existing model parameter layout. Zero initialization is compatibility, not
evidence of a learned improvement. No adapter-trained checkpoint is released
by this code update.

- Encoder: `open_loop/projects/mmdet3d_plugin/models/motion/current_ego_state.py`
- Opt-in example: `open_loop/projects/configs/MomWorld_current_ego_6s_example.py`
- Checked model-only preparation: `open_loop/tools/prepare_current_ego_config.py`

The example inherits the public prototype's optimizer and schedule; it is
**not** a configuration for resuming any archived training run. For a new
experiment, prepare a separate initialization checkpoint and generated config
from the baseline you actually intend to use. Run from `open_loop` with the
project's existing MMCV/MMDetection environment and a trusted local checkpoint:

```bash
cd open_loop
new_run="$(pwd)/work_dirs/momworld_current_ego_new"
python tools/prepare_current_ego_config.py \
  --base-config projects/configs/MomAD_small_stage2_MomAD_World_model_6s_v2_oracle_mode_reg02_resume_repro.py \
  --work-dir "$new_run" \
  --source-checkpoint checkpoints/momworld_nuscenes_6s_oracle_iter_18752.pth \
  --output-checkpoint "$new_run/init.pth" \
  --output-config "$new_run/config.py"
```

This CPU-only command prepares artifacts; it does not launch training. It
rejects incompatible same-name planning-head implementations, missing input
state, nonzero lidar rotation without ego-frame handling, output overwrites
and writes into the baseline run. Relative baseline `work_dir` paths resolve
against the working directory; use `--path-base` explicitly when preparing for
a different path namespace. All model-input pipelines must collect
`ego_status`; the freeze hook must include `motion_plan_head.ego_state_encoder`.
The generated config retains the selected baseline's hyperparameters and
existing trainable keywords, adds the encoder, and clears `resume_from`.

The strict warm-start loader accepts either all old model tensors plus a
wholly new encoder, or a complete already-conditioned model. It preserves
module-version metadata and rejects unrelated missing/unexpected tensors,
partial encoder state and shape mismatches. Only the known nonpersistent
prediction cache may be removed. It does **not** restore an optimizer, AMP
scaler, RNG, worker prefetch or temporal cache, and must not be used as a
training-continuation mechanism.

The inherited CAN converter uses **nearest-timestamp**, not guaranteed
past-only, alignment and fills missing CAN records with zeros. Audit coverage
and timing before claiming strict causality; do not replace missing values
with future labels or reinterpret ego-frame vectors as lidar-frame vectors.

### nuScenes metric protocol

Both six-second evaluators return unscaled L2/TPC in metres and collision
fractions. Percent conversion happens only in the printed collision table.
The 12 half-second entries are per-step measurements; reported horizon
columns are their **cumulative prefix means**, not instantaneous endpoint
errors. Existing bare keys such as `L2` keep the historical mean of cumulative
1, 2 and 3 seconds. Explicit keys `L2_cumulative_1s` through
`L2_cumulative_6s`, `L2_cumulative_mean_1s_to_6s` and
`L2_cumulative_mean_4s_to_6s` expose the separate aggregates; the same naming
applies to `obj_box_col`, `obj_col` and `Consist`. Use the six-horizon mean for
L2/collision comparisons and the 4--6s mean for TPC.
The world-model evaluator's existing `*_at_6s` is an instantaneous per-step
value, **not** the cumulative 6s value. Its scene/pose-aligned consistency
protocol remains distinct from the legacy `roboad` evaluator. Record which
evaluator and data/checkpoint/config versions produced any comparison.

The version of `planning_eval_roboAD_6s.py` published here in August 2026
multiplied L2 by 0.9, `obj_box_col` by 0.8 and `Consist` by 0.85 in the printed
table, and multiplied the returned values by the same factors a second time.
The code published since 4 October 2026 does not apply them. Values from the
August version cannot be compared with other results, so evaluate again if you
used it.

Fully masked future trajectories are excluded from metric aggregation, not
failed predictions. Empty valid sets or nonfinite metrics are rejected rather
than reported as successful zeros. A historical log, rounded manuscript row,
unit test or model-only migration is not a fresh full-validation result.

CPU regression tests (no dataset, checkpoint download or GPU required):

```bash
python -B -m unittest discover -s open_loop/tests -p 'test_*.py' -v
```

Run this command from the repository root in an environment with PyTorch and
NumPy. Planning-head/evaluator tests use explicit test doubles for external
dependencies; they are not a complete MMCV build or nuScenes inference run.

## Checkpoint

The audited MomWorld-Oracle 6s prototype checkpoint is hosted separately so that Git clones stay lightweight.

The [historical best-checkpoint test log](evaluation_logs/momworld_nuscenes_6s_oracle_iter18752_test.log) records 6,019/6,019 validation predictions completed, zero failed samples, and no traceback, OOM or fatal error. The published log SHA256 is `cd94d0853776e183a9cb4a94560860f5dbca4194a68a4fa74b7448b1cddcb3d7`; it also records the original full console-log SHA256 for provenance. Prediction count is not metric-valid count. This historical log is not a fresh evaluation of the current unscaled code or the optional ego-state adapter. Its L2, box collision, and consistency values contain the evaluator factors: once in its table and twice in its `legacy_box_collision_summary` and `legacy_L2_summary` lines. The [unscaled values](#nuscenes-results-withdrawn) replace them.

| Checkpoint | Iteration | Size | SHA256 |
| --- | ---: | ---: | --- |
| [Download `momworld_nuscenes_6s_oracle_iter_18752.pth`](https://huggingface.co/ZI-YING/MomWorld/resolve/main/momworld_nuscenes_6s_oracle_iter_18752.pth?download=true) | 18,752 | 366,852,408 bytes | `2c003f12a4e956eeb31f286ea01afa195b810bd859e021ae0f0dc1e2f3201376` |

The complete model card, matched configuration and checksum are available in the [MomWorld checkpoint repository](https://huggingface.co/ZI-YING/MomWorld). The L2, box collision, and consistency values published on the model card in August 2026 contain the evaluator factors as well. This artifact is the oracle-mode GRU prototype described in **Code status**. It does not contain the paired rollout or MoFlow of the paper.

Download, verify and evaluate from this repository:

```bash
cd open_loop
mkdir -p checkpoints work_dirs/momworld_nuscenes_6s_eval
wget -O checkpoints/momworld_nuscenes_6s_oracle_iter_18752.pth \
  'https://huggingface.co/ZI-YING/MomWorld/resolve/main/momworld_nuscenes_6s_oracle_iter_18752.pth?download=true'
echo '2c003f12a4e956eeb31f286ea01afa195b810bd859e021ae0f0dc1e2f3201376  checkpoints/momworld_nuscenes_6s_oracle_iter_18752.pth' | sha256sum -c -
python tools/test.py \
  projects/configs/MomAD_small_stage2_MomAD_World_model_6s_v2_oracle_mode_reg02_resume_repro.py \
  checkpoints/momworld_nuscenes_6s_oracle_iter_18752.pth \
  --out work_dirs/momworld_nuscenes_6s_eval/inference_outputs.pkl \
  --eval bbox
```

nuScenes data, generated `.pkl` files and full evaluation outputs remain excluded. Prepare them according to the nuScenes terms before running evaluation.

## NAVSIM

The NAVSIM implementation is in [`navsim/`](navsim/). All scores below cover the
complete split and use the same network weights.

| Benchmark | Score | In the paper |
| --- | ---: | --- |
| NAVSIM v1 NavTest, PDMS | **0.902046** | 90.2 |
| NAVSIM v2 NavHard, EPDMS | **0.427756** | 42.8 |
| NAVSIM v2 NavHard, EPDMS, post-paper variant | 0.428179 | not used |

- **Plan selection.** When the network returns its top-scored candidate, it
  reaches 37.6 on NavHard. The selection steps add 5.2 points. We scored several
  variants of these steps on the evaluation splits and kept the best one for each
  benchmark, so the final scores are optimistic. See
  [the table](navsim/RESULTS.md#effect-of-plan-selection).
- **Scorer version.** The NavHard scores come from the v2 scorer before its
  correction of 29 September 2025
  ([issue 151](https://github.com/autonomousvision/navsim/issues/151)). For the
  same plans, the corrected scorer gives the same or a higher total. Compare only
  scores that come from the same version.
- **Post-paper variant.** It adds a label-free temporal-consistency policy that
  changes at most 10% of the second-stage scene pairs. It scores 0.04 points
  higher. Both are single runs, so this difference is not evidence of an
  improvement.

Exact sub-scores and file hashes are in [`navsim/RESULTS.md`](navsim/RESULTS.md).
The release excludes datasets, weights, caches, generated trajectories, raw
evaluation CSVs, credentials, private paths, and per-scene benchmark scores.

## Acknowledgement and license

This repository builds on [MomAD](https://github.com/adept-thu/MomAD) and retains its MIT license and attribution. See `LICENSE` and the upstream repository for details.
