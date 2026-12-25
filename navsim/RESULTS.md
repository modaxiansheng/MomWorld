# Strict NAVSIM results

All counts and digests below come from complete formal outputs. Raw CSV files,
checkpoints, trajectories, datasets, caches, and per-scene benchmark values are
not distributed.

## Shared checkpoint

- Artifact: `momworld_gtrs_all_navtrain_98fb9bb.ckpt`
- SHA-256: `4201d129bfb3a5e00025a12d7921d3280d298c301a5b99f4bcfbd466521e8592`
- Training boundary: NAVTRAIN only

## NAVSIM v1 NavTest

| Metric | Value |
| --- | ---: |
| PDMS | **0.9020463636307717** |
| No at-fault collision | 0.9864976123826774 |
| Drivable-area compliance | 0.9817223777375268 |
| Ego progress | 0.8569272922145696 |
| Time to collision | 0.9387452659311708 |
| Comfort | 0.9996706734727482 |
| Scenarios | 12,146 |

Formal CSV SHA-256:
`52cad329bfef25b302f6527d0c01c3f6b6adac2d1f45928a1bb4c135361e7b12`

## NAVSIM v2 NavTest

The summary score in this table is **not an official EPDMS**. It is the mean of
`pdm_score` over all scenes (see `finalize_single_stage_scores` in
`navsim/planning/script/run_pdm_score_gpu_v2.py`), which differs from the official
formula in two ways. It leaves out two-frame extended comfort, and the
human-reference filter sets it to 1 in every scene in which the human reference
itself scores 0. Earlier versions of this file, and Table 4 in arXiv versions 1 and
2 of the paper, listed this score as EPDMS. Do not compare it with published EPDMS
values.

| Metric | Value |
| --- | ---: |
| Project summary score (not an official EPDMS) | 0.9010545135192526 |
| No at-fault collision | 0.9810659771457169 |
| Drivable-area compliance | 0.9809825673534073 |
| Driving-direction compliance | 0.9954958712152807 |
| Traffic-light compliance | 0.9979147551922596 |
| Ego progress | 0.8885466050412962 |
| Time to collision | 0.9819834848611227 |
| Lane keeping | 0.9608808074067896 |
| History comfort | 0.9827341729919092 |
| Scenarios | 11,989 |

Formal CSV SHA-256:
`21d64c2d4d5fd6c02adf98c776d9f71bfdd23a551d9fffd87202125c94ad4254`

## NAVSIM v2 NavHard

Two different complete-split artifacts are published. They share the unified
NAVTRAIN checkpoint but are intentionally identified as separate lineages.

Both totals come from the v2 scorer before its correction of 29 September 2025
([issue 151](https://github.com/autonomousvision/navsim/issues/151), commit
`359c7f7`). In that version the human-reference filter changes the first-stage
components in the table but not the total. For the same plans, the corrected scorer
gives the same or a higher total.

### Paper-reported result1

This is the exact result used for the MomWorld manuscript. Its values round to
the Stage-1, Stage-2, and combined entries in the NavHard table of the paper
(Table 5 in arXiv versions 1 and 2).

| Metric | Stage 1 | Stage 2 |
| --- | ---: | ---: |
| Stage score | 0.7337023328387648 | 0.5679657176434654 |
| No at-fault collision | 0.9688888888888889 | 0.8644121320298176 |
| Drivable-area compliance | 0.9355555555555556 | 0.8820404082251109 |
| Driving-direction compliance | 0.9977777777777778 | 0.9418986317698694 |
| Traffic-light compliance | 0.9977777777777778 | 0.9826115322131169 |
| Ego progress | 0.8036405366925962 | 0.8166788825021591 |
| Time to collision | 0.9688888888888889 | 0.8438997008913939 |
| Lane keeping | 0.9644444444444444 | 0.5526428180480907 |
| History comfort | 0.9755555555555555 | 0.9699806785118246 |
| Two-frame extended comfort | 0.6000000000000000 | 0.5465962769690780 |

- Combined: **0.4277559497825215**
- Scenarios: 5,912
- Formal CSV SHA-256:
  `b4c0a4baff0b4d1055b4be5a85a93b797ce31b4ada8beb260c24175df29fae05`
- Manuscript display: Stage-2 TTC 84.4, LK 55.3, EC 54.7, combined 42.8

### Post-paper variant

Starting from the frozen result1 incumbent, this variant additionally applies a
label-free temporal-consistency policy that changes at most 10% of the second-stage
scene pairs. It was not substituted retroactively into the paper.

| Metric | Value |
| --- | ---: |
| Combined | **0.4281794504595703** |
| Stage 1 | 0.7337023328387648 |
| Stage 2 | 0.5682663154988540 |
| Stage-2 ego progress | 0.8172219891722398 |
| Stage-2 time to collision | 0.8414525443774834 |
| Stage-2 lane keeping | 0.5550281708986450 |
| Stage-2 two-frame extended comfort | 0.5562940122260941 |
| Scenarios | 5,912 |

- Formal CSV SHA-256:
  `719e3ec2186066c07089e0083359390d204b5ffea26a469465e0af18bbe51627`
- Frozen pairwise-gate SHA-256:
  `a5038efd255da7698d847c1b7d96ea50778a055ec52c2e5310076ff6ddd1df1e`
- Frozen selected-trajectory SHA-256:
  `74077c26b512f4c3b8e194872b458133057c1920ee0211910f39376d1a5dfcfb`
- Policy: pair consistency, 10% fraction
- Strict validation: 5,912 unique real tokens, 450 Stage-1 and 5,462
  Stage-2 scenes, three summary rows, finite scores, exact token set, all rows
  valid, all checks passed

### Comparison

The post-paper variant scores **0.0004235006770488** higher, which is about
**0.0423501 points** on the 0--100 display scale. Both results round to 42.8, and
both are single runs, so this difference is not evidence of an improvement. Their
CSV hashes and Stage-2 sub-scores show that they are different formal evaluation
artifacts.

## Effect of plan selection

All rows use the same network weights and refine the candidates with MoFlow. They
differ in how the returned plan is picked.

| Plan returned | v1 NavTest PDMS | v2 NavHard EPDMS |
| --- | ---: | ---: |
| Top-scored candidate | 0.901321 | 0.375930 |
| + re-ranking of the 32 best | 0.901221 | 0.408346 |
| + thresholds on predicted sub-scores | not used | 0.413434 |
| + learned switch (full procedure, result1) | **0.902046** | **0.427756** |

On NavHard the selection steps add 5.2 points on the 0--100 scale. On NavTest they
change little.

The weights, the thresholds, and the learned switches are fitted on NAVTRAIN.
During development, however, we scored several variants of these steps on NavTest
and NavHard and kept the best one for each benchmark. The variants that were not
kept include a scorer with scene-normalized inputs, a monotonic residual scorer,
and thresholds relative to the other candidates. The minimum on predicted progress
did not help in every fold of a five-fold test on NAVTRAIN and was kept because of
its NavHard score. The final scores are therefore optimistic, and the first row is
the safer reference for the network itself.

## Interpretation

These numbers document one shared frozen checkpoint lineage and two distinct
NavHard result artifacts. Hashes are provided for provenance, not as a
substitute for the benchmark data licenses. The release makes no claim that
benchmark outputs can be reconstructed without the official NAVSIM datasets,
maps, caches, and compatible model artifacts.
