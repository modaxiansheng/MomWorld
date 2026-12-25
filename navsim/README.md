# MomWorld for NAVSIM

This directory is the audited MomWorld overlay used for the released NAVSIM
results. It contains the project-specific model, GTRS trajectory ranker,
NAVTRAIN-only selector training, deterministic safety gates, formal evaluation
launchers, and regression tests. It intentionally does **not** vendor the full
NAVSIM devkit.

## Released results

| Benchmark | Strict score | Coverage |
| --- | ---: | ---: |
| NAVSIM v1 NavTest PDMS | **0.9020463636** | 12,146 / 12,146 |
| NAVSIM v2 NavHard EPDMS (paper result1) | **0.4277559498** | 5,912 / 5,912 |
| NAVSIM v2 NavHard EPDMS (post-paper variant) | 0.4281794505 | 5,912 / 5,912 |
| NAVSIM v2 NavTest, project summary score (not an official EPDMS) | 0.9010545135 | 11,989 / 11,989 |

All released benchmark results use the same frozen unified checkpoint. Result1 is
the exact artifact behind the 42.8 on NavHard in the paper (Table 5 in arXiv
versions 1 and 2). The post-paper variant is derived from the same frozen lineage and
additionally applies a label-free temporal-consistency policy. It is a distinct
artifact and is not used in the paper. See [RESULTS.md](RESULTS.md) for exact
sub-scores, artifact hashes, and the numerical comparison.

Before you compare these scores with others, note three points:

- **They include plan selection.** When the same network returns its top-scored
  candidate, it reaches 0.3759 on NavHard instead of 0.4278
  ([table](RESULTS.md#effect-of-plan-selection)). The final scores are also
  optimistic, for the reason given under [Evaluation boundary](#evaluation-boundary).
- **The NavHard scores come from the earlier v2 scorer.** NAVSIM corrected it on
  29 September 2025
  ([issue 151](https://github.com/autonomousvision/navsim/issues/151)). For the
  same plans, the corrected scorer gives the same or a higher total.
- **The v2 NavTest score is not an official EPDMS** and must not be compared with
  published EPDMS values. [RESULTS.md](RESULTS.md#navsim-v2-navtest) explains the
  difference.

## What is included

- `navsim/agents/momworld/`: MomWorld model, feature builder, protocol selectors,
  and the NAVSIM v2 NavHard pairwise gate.
- `navsim/agents/gtrs_dense/`: the dense GTRS candidate generator and ranker.
- `scripts/training/`: NAVTRAIN-only cross-fitting and frozen gate fitting.
- `scripts/evaluation/`: strict v1/v2 launchers, NavHard validation, and the
  label-free pair-consistency exporter used by the post-paper variant.
- `tests/`: focused tests for GTRS, protocol gates, scoring, and cache safety.

Private paths, credentials, datasets, checkpoints, per-scene benchmark scores,
metric caches, generated trajectories, and evaluation CSV files are excluded.

## Installation as an overlay

Prepare a compatible full NAVSIM checkout and its normal dependencies first.
Then copy this directory over the checkout root:

```bash
git clone https://github.com/modaxiansheng/MomWorld.git
rsync -a MomWorld/navsim/ /path/to/NAVSIM/
cd /path/to/NAVSIM
pip install -r requirements.txt
pip install -r requirements-extra.txt
pip install -e .
```

The overlay keeps NAVSIM's original package paths so the official evaluator,
splits, maps, and metric-cache implementation remain in use. Benchmark token
lists and two-stage mappings are deliberately not duplicated here; use the
official split files distributed with the corresponding NAVSIM release.

Set only portable paths in the environment:

```bash
export NAVSIM_DEVKIT_ROOT=/path/to/NAVSIM
export NAVSIM_EXP_ROOT=/path/to/experiments
export OPENSCENE_DATA_ROOT=/path/to/openscene
export NUPLAN_MAPS_ROOT=/path/to/nuplan-maps
export CHECKPOINT_PATH=/path/to/momworld_gtrs_all_navtrain.ckpt
```

## Training

The released selector lineage uses NAVTRAIN supervision only. The main entry
points are:

```bash
python scripts/training/crossfit_momworld_gtrs_fusion_all_navtrain.py --help
python scripts/training/train_momworld_v1_protocol_gate_all_navtrain.py --help
python scripts/training/train_momworld_v2_navtest_selector_gate_all_navtrain.py --help
python scripts/training/refit_momworld_v2_navhard_pairwise_gate.py --help
```

Freeze the produced states and record their SHA-256 digests before formal
evaluation. Do not tune from NavTest or NavHard per-scene scores.

## Formal evaluation

```bash
# NAVSIM v1 NavTest
GPU_IDS=0,1,2,3 \
bash scripts/evaluation/run_momworld_rule_scorer_navtest_v1.sh

# NAVSIM v2 NavTest
GPU_IDS=0,1,2,3 \
bash scripts/evaluation/run_momworld_v2_navtest_selector_gate.sh

# NAVSIM v2 NavHard
GPU_IDS=0,1,2,3 \
V2_NAVHARD_PAIRWISE_STATE_PATH=/path/to/frozen_pairwise_gate.pt \
bash scripts/evaluation/run_momworld_v2_navhard_pairwise_gate.sh
```

The frozen NavHard output is the incumbent result1 lineage. The post-paper
variant is then exported before scoring from that incumbent, NAVTRAIN-fitted
predictions, and input trajectories only:

```bash
python scripts/evaluation/build_momworld_pair_consistency_variants.py --help
```

Validate every candidate against a known complete baseline:

```bash
python scripts/evaluation/validate_navhard_csv.py \
  baseline.csv candidate.csv strict_validation.json
```

Only results with exact token coverage, the expected stage partition, finite
scores, and all strict checks passing should be reported.

## Evaluation boundary

The network, the selection weights, the thresholds, and the learned switches are
fitted on NAVTRAIN. This release does not use benchmark per-scene labels, oracle
selection, or post-evaluation token/trajectory choice.

During development, however, we scored several variants of the selection steps on
NavTest and NavHard and kept the best one for each benchmark. The final scores are
therefore optimistic. The score of the top-scored candidate is the safer reference
for the network itself.

The pair-consistency policy consumes only NAVTRAIN-fitted predictions plus
trajectory geometry. By default its exporter writes variants that change at most
2%, 5%, and 10% of the second-stage scene pairs. The published post-paper
variant uses 10%.

## Provenance and license

The filtered source snapshot is based on internal source revision
`8953f3acd1ff83bce4ebd83f330742c2396f6b5d`. The paper result1 and the post-paper
variant are published as separate result lineages. The pair-consistency exporter
was added after result1 as the label-free policy used by the post-paper variant.

This subproject is released under Apache License 2.0. Upstream copyright and
license notices are retained in [LICENSE](LICENSE) and
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
