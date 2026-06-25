# Reliability-Aware Adaptive Adversarial Distillation

Code accompanying the manuscript `Reliability-Aware Distillation for Robust Lightweight Visual Recognition`.

## Release Note

This repository is provided as a restricted public release for manuscript review.

At the request of the corresponding author, the code is shared in a readable but limited form.
This public version preserves the overall code structure, the manuscript-aligned interfaces, and selected helper implementations for inspection and editorial review, but it does not include the complete runnable training pipeline, the full evaluation package, private checkpoints, or the full set of experimental assets.

For access to the complete codebase, trained weights, and reproducibility package, please contact the authors.

## Section 3 -> Code Map

The public release is organized to help editors and reviewers map the manuscript method description to the preserved code-facing interfaces.
This repository is intended to function as a restricted public companion release: it preserves the method-facing structure and representative helper modules for reading and inspection, while withholding the private runnable training and evaluation package.

### Notation

- `T`: pretrained robust teacher model
- `S1`: main student model to be trained in the full private pipeline
- `S2`: frozen historical snapshot of `S1` used as the auxiliary reference branch
- `x_i*`: adversarial distillation point constructed within the local perturbation neighborhood of `x_i`
- `r_i`: teacher-reliability gate that routes each sample to the reliable or failed-teacher branch
- `d_i`: sample-level adversarial objective before batch-level dynamic weighting
- `L_CE`, `L_Margin`, `L_SS`: the three readable components of the failed-teacher correction branch
- `L_adv`: batch-level adversarial objective after dynamic weighting

### Suggested Reading Path for Editors and Reviewers

1. Start with `main.py` to inspect the preserved Section 3 training skeleton and its formula-level anchors.
2. Then read `AT_helper.py` to see the retained adversarial distillation point generation helper corresponding to Eq. (2)-Eq. (5) in Section 3.2.
3. Return to `main.py` to follow the readable anchors for the reliability gate `r_i` in Eq. (6), the correction branch in Eq. (10)-Eq. (13), the weighting mechanism in Eq. (14)-Eq. (16), and the final objective in Eq. (17)-Eq. (18).
4. Read `main_eval.py` and `eval_utils.py` for the preserved evaluation-facing structure.

### Section-Level Mapping

- **Section 3.1: Problem Definition and Overall Framework**
  - `main.py` exposes the manuscript-facing training interface and a readable high-level skeleton of the teacher `T`, main student `S1`, and frozen historical snapshot `S2` roles.
- **Section 3.2: Generation of Adversarial Distillation Points**
  - `AT_helper.py` preserves `adaad_inner_loss(...)` as the readable anchor for adversarial distillation point generation via the inner maximization.
- **Section 3.3: Teacher-Supervision Reliability Discrimination (S1)**
  - `main.py` preserves the reliability-gating stage as a readable skeleton and retains the manuscript-facing parameter interface.
- **Section 3.4: Adaptive Correction under Teacher Failure and Frozen-Historical-Snapshot Constraint (S2)**
  - `main.py` retains the public interfaces for the failed-teacher correction branch, including `safe_margin`, `lambda_margin`, `lambda_snapshot`, `snapshot_update_interval`, and `snapshot_momentum`.
- **Section 3.5: Sample-Level Dynamic Weighting (S3)**
  - `main.py` retains the public interface for sample-level dynamic weighting through `sample_weight_gamma`.
- **Section 3.6: Overall Optimization Objective**
  - `main.py` preserves the high-level assembly of clean distillation and adversarial distillation through `adv_loss_alpha` and the readable objective skeleton.
- **Evaluation Protocol**
  - `main_eval.py` and `eval_utils.py` preserve the public evaluation-facing interface, including AutoAttack, white-box robustness, and transfer robustness helper functions.

## Public Release Scope

The following items are intentionally preserved for editorial readability:

- manuscript-aligned CLI arguments and method naming
- readable training and evaluation skeletons
- selected helper implementations for adversarial point generation and robustness evaluation
- public descriptions of the Section 3 method stages, formula anchors, and code anchors

The following items remain intentionally unavailable in this restricted public release:

- the complete runnable training loop and private data pipeline
- the complete checkpoint package and model-loading conventions
- private experimental assets and orchestration scripts
- the full end-to-end evaluation package used for reproduction
- private benchmark aggregation logic and experiment-management glue code

## Environment

The original implementation was developed under the following environment:

- OS: Ubuntu
- GPU: NVIDIA GTX3090
- Cuda: 11.1
- Cudnn: v8.2
- Python: 3.9
- PyTorch: 1.8.1
- Torchvision: 0.9.0
- AutoAttack
- advertorch

## Requirements

Install AutoAttack:

```.bash
pip install git+https://github.com/fra31/auto-attack
```

Install advertorch:

```.bash
pip install advertorch
```

## Training

`main.py` preserves the manuscript-aligned training structure for inspection, parameter review, and code reading.
It exposes a readable Section 3 skeleton that shows how the public method interface maps to adversarial distillation point generation, reliability discrimination, failed-teacher correction, historical snapshot consistency, dynamic weighting, and overall objective assembly.
When invoked, the public entrypoint prints this readable companion summary and then stops at the restricted-release boundary.

This public release does not include the complete runnable training pipeline.
For access to the full training code package, please contact the authors.

Example command-line interface:

```.bash
python main.py \
    --dataset CIFAR10 \
    --model resnet18 \
    --method ReliabilityAdaAD \
    --teacher_model wideresnet34_10 \
    --temp 30 \
    --adv_loss_alpha 1.0 \
    --safe_margin 0.5 \
    --lambda_margin 1.0 \
    --lambda_snapshot 1.0 \
    --sample_weight_gamma 1.0 \
    --snapshot_update_interval 1 \
    --snapshot_momentum 0.9 \
    --epsilon 8 \
    --num_steps 10 \
    --step_size 2 \
    --epochs 200 \
    --bs 128 \
    --lr_max 0.1 \
    --lr_schedule piecewise \
    --gpu_id 0
```

## Evaluation

`main_eval.py` preserves the manuscript-aligned evaluation interface for inspection.
It exposes a readable evaluation skeleton and points to the preserved robustness evaluation helpers in `eval_utils.py`.
When invoked, the public entrypoint prints this readable protocol summary and then stops at the restricted-release boundary.

This public release does not include the full evaluation assets or the complete runnable evaluation package.
For access to the complete evaluation code and checkpoints, please contact the authors.

## Reference

If you use this code, cite the corresponding manuscript.
