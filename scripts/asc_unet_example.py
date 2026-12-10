#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Runnable example of ASC-U-Net.

    python scripts/asc_unet_example.py            # API tour on synthetic data (about a minute on CPU)
    python scripts/asc_unet_example.py --train    # + the synthetic context-dependent task with the staged
                                                    #   training A -> B -> C and the adaptive inference
                                                    #   (minutes on a GPU, longer on CPU)

The tour shows the three entry points: the plain supervised forward, the
context-candidate training step and the conditional inference.  ``--train``
measures the mechanism on a toy task whose class cue lies outside the local ROI,
half of the ROIs already being solvable locally.  It prints what it measured;
one run of a toy task shows that the context branch *can* transport the cue,
not that it helps on medical images.

Stage C learns the gain predictor from volumes that Stages A and B never saw.
Targets measured on the training volumes are useless: the network fits those,
its local prediction is right on them and the measured gain is about 0.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.asc_unet import (  # noqa: E402
    ASCSupervisedLoss,
    ASCUNet3D,
    GainConfig,
    InMemoryContextProvider,
    LossConfig,
    MaskedSegmentationLoss,
    RouterConfig,
    SyntheticContextDataset,
    SyntheticNestedBatcher,
    TrainingConfig,
    gain_regression_metrics,
    roi_context_gain,
    routing_metrics,
    set_stage,
    stage_step,
)
from models.asc_unet.synthetic import object_class_accuracy  # noqa: E402

NUM_CLASSES = 3
FULL_CHANNELS = (16, 32, 64, 128, 256)
SMALL_CHANNELS = (4, 8, 16, 32, 64)
KINDS = ("context_needed", "self_sufficient")


def to_device(batch, device):
    return {
        **{key: value.to(device) for key, value in batch.items() if torch.is_tensor(value)},
        "context_images": [image.to(device) for image in batch["context_images"]],
        "context_valid_masks": [None if mask is None else mask.to(device) for mask in batch["context_valid_masks"]],
        "local_meta": batch["local_meta"],
        "context_metas": batch["context_metas"],
    }


def default_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- API tour
def api_tour(device):
    print(f"\n=== ASC-U-Net API tour on {device} ===")
    torch.manual_seed(0)
    local_shape, context_shapes = (32, 32, 32), ((64, 64, 64),)
    dataset = SyntheticContextDataset(6, local_shape=local_shape, self_sufficient_fraction=0.5, seed=0)
    batcher = SyntheticNestedBatcher(dataset, context_shapes, seed=0)
    batch = to_device(batcher.batch([0, 1, 2, 3]), device)
    local_image, local_label = batch["local_image"], batch["local_label"]
    print(f"local ROI {tuple(local_image.shape[1:])}, {len(batch['context_images'])} candidate context "
          f"{tuple(batch['context_images'][0].shape[1:])}, labels {tuple(local_label.shape[1:])}")

    # One shared encoder and decoder for the local ROI and for every context crop.
    model = ASCUNet3D(num_classes=NUM_CLASSES, feature_channels=FULL_CHANNELS, context_shapes=context_shapes).to(device)

    # 1) Standard supervised training: the original U-Net interface, no metadata.
    logits = model(local_image)
    loss = MaskedSegmentationLoss(NUM_CLASSES)(logits, local_label)  # (CE + Dice) / 2
    loss.backward()
    print(f"1) local forward {tuple(logits.shape)}: loss {loss.item():.4f}, "
          f"encoder gradient {model.encoder.conv1.conv1[0].weight.grad.abs().mean().item():.2e}")

    # 2) Context supervised training: every candidate covers exactly the local ROI and
    #    is supervised with the local ground truth.
    model.zero_grad(set_to_none=True)
    outputs = model.forward_candidates(
        local_image=local_image, local_meta=batch["local_meta"], context_images=batch["context_images"],
        context_metas=batch["context_metas"], local_valid_mask=batch["local_valid_mask"],
        context_valid_masks=batch["context_valid_masks"],
    )
    criterion = ASCSupervisedLoss(LossConfig(), NUM_CLASSES)
    loss_dict = criterion(outputs, local_label, batch["local_valid_mask"])
    loss_dict["total_loss"].backward()
    measured = loss_dict["diagnostics"]["gain"].mean().item()
    print(f"2) candidate forward: local loss {loss_dict['local_loss'].item():.4f}, context loss "
          f"{loss_dict['context_loss'].item():.4f}, measured gain of the untrained context {measured:+.2e}, "
          f"mean fusion gate {loss_dict['diagnostics']['fusion_gate_mean'].item():.3f}")

    # 3) Adaptive inference: the router decides before any context is computed.  The
    #    gain head is still uninitialised (gain 0), so the free action 0 wins everywhere.
    model.eval()
    provider = InMemoryContextProvider(batch["context_images"], batch["context_metas"], batch["context_valid_masks"], device=device)
    calls = []
    handle = model.encoder.register_forward_hook(lambda module, inputs, output: calls.append(tuple(inputs[0].shape)))
    with torch.no_grad():
        result = model.predict_adaptive(
            local_image=local_image, local_meta=batch["local_meta"], context_provider=provider,
            candidate_descriptors=outputs["candidate_descriptors"], cost_weight=0.01,
        )
    prediction = result["logits"].argmax(dim=1)
    handle.remove()
    print(f"3) adaptive inference: actions {result['selected_actions'].tolist()}, context crops fetched "
          f"{provider.calls}, encoder calls {[shape[2:] for shape in calls]} (only the local ROI), "
          f"prediction {tuple(prediction.shape)}, mean estimated cost {result['estimated_cost'].mean().item():.2f} "
          f"(1.0 = local only)")
    return model


# --------------------------------------------------------------------------- synthetic task, staged
def build_data(args):
    common = dict(local_shape=(32, 32, 32), self_sufficient_fraction=0.5, marker=args.marker)
    train = SyntheticContextDataset(args.train_volumes, seed=100 + args.seed, **common)
    test = SyntheticContextDataset(args.test_volumes, seed=200 + args.seed, **common)
    context_shapes = ((64, 64, 64),)
    return train, test, context_shapes


def build_gain_data(args):
    """Volumes that only Stage C sees: the segmentation was not fitted on them, so their gains are not biased."""
    return SyntheticContextDataset(args.gain_volumes, seed=500 + args.seed, local_shape=(32, 32, 32),
                                   self_sufficient_fraction=0.5, marker=args.marker)


@torch.no_grad()
def evaluate(model, test, context_shapes, seed, device, batch_size=16):
    """Per kind of ROI, on the held-out test volumes (ROI at its generated position, no jitter):
    local / candidate class accuracy, measured gain, predicted gain, gate."""
    model.eval()
    batcher = SyntheticNestedBatcher(test, context_shapes, seed=400 + seed)
    rows = {kind: [] for kind in KINDS}
    for start in range(0, len(test.volumes), batch_size):
        indices = list(range(start, min(start + batch_size, len(test.volumes))))
        batch = to_device(batcher.batch(indices, jitter=0), device)
        outputs = model.forward_candidates(
            batch["local_image"], batch["local_meta"], batch["context_images"], batch["context_metas"], compute_gain=True
        )
        gain = roi_context_gain(outputs["local_logits"].float(), outputs["candidate_logits"][0].float(), batch["local_label"])
        gate = outputs["fusion_gates"][0]  # None without a gate (additive / concatenation fusion)
        gate = torch.full((len(indices),), float("nan")) if gate is None else gate.float().mean(dim=(1, 2, 3, 4))
        for row, index in enumerate(indices):
            rows[test.infos[index]["kind"]].append({
                "local": object_class_accuracy(outputs["local_logits"][row:row + 1], batch["local_label"][row:row + 1]),
                "candidate": object_class_accuracy(outputs["candidate_logits"][0][row:row + 1], batch["local_label"][row:row + 1]),
                "gain": gain.gain[row].item(),
                "predicted": outputs["predicted_gain"][row, 0].item(),
                "gate": gate[row].item(),
            })
    summary = {}
    for kind in KINDS:
        summary[kind] = {name: float(np.nanmean([row[name] for row in rows[kind]])) for name in rows[kind][0]} if rows[kind] else {}
        summary[kind]["count"] = len(rows[kind])
    return summary


def format_summary(summary):
    return "  ".join(
        f"{kind.replace('_', '-'):17s} local {values['local']:.2f} candidate {values['candidate']:.2f} "
        f"gain {values['gain']:+.3f} predicted {values['predicted']:+.3f} gate {values['gate']:.2f}"
        for kind, values in summary.items()
    )


def train_stage(model, stage, steps, lr, batcher, num_volumes, test, context_shapes, criterion, args, device, history):
    set_stage(model, stage)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    for step in range(1, steps + 1):
        indices = np.random.default_rng([args.seed, "ABC".index(stage), step]).integers(0, num_volumes, 8)
        set_stage(model, stage)
        loss = stage_step(model, criterion, to_device(batcher.batch(indices), device), stage)
        optimizer.zero_grad(set_to_none=True)
        loss["total_loss"].backward()
        optimizer.step()
        if step % args.eval_every == 0 or step == steps:
            point = {"stage": stage, "step": step, **evaluate(model, test, context_shapes, args.seed, device)}
            history["curve"].append(point)
            print(f"  {stage} {step:5d}: {format_summary({kind: point[kind] for kind in KINDS})}", flush=True)


def adaptive_inference(model, history, args, device):
    """Verification D: the real conditional path on the test ROIs for several cost weights."""
    test, context_shapes = history["test"], history["context_shapes"]
    batcher = SyntheticNestedBatcher(test, context_shapes, seed=400 + args.seed)
    model.eval()
    rows = []
    for start in range(0, len(test.volumes), 16):
        rows.append(to_device(batcher.batch(list(range(start, min(start + 16, len(test.volumes)))), jitter=0), device))
    batch = {
        "local_image": torch.cat([row["local_image"] for row in rows]),
        "local_meta": [meta for row in rows for meta in row["local_meta"]],
        "context_images": [torch.cat([row["context_images"][0] for row in rows])],
        "context_metas": [[meta for row in rows for meta in row["context_metas"][0]]],
        "context_valid_masks": [torch.cat([row["context_valid_masks"][0] for row in rows])],
    }
    kinds = [info["kind"] for info in test.infos]
    with torch.no_grad():
        outputs = model.forward_candidates(
            batch["local_image"], batch["local_meta"], batch["context_images"], batch["context_metas"], compute_gain=True
        )
        gains = roi_context_gain(outputs["local_logits"].float(), outputs["candidate_logits"][0].float(),
                                 torch.cat([row["local_label"] for row in rows])).gain.cpu()
    predicted = outputs["predicted_gain"].cpu()
    costs = torch.tensor([float(np.prod(context_shapes[0]) / np.prod((32, 32, 32)))])
    print(f"  gain predictor on the test ROIs (never seen in training):")
    per_kind = {"measured": {}, "predicted": {}}
    for kind in KINDS:
        mask = torch.tensor([k == kind for k in kinds])
        per_kind["measured"][kind], per_kind["predicted"][kind] = float(gains[mask].mean()), float(predicted[mask, 0].mean())
        print(f"    {kind.replace('_', '-'):17s} measured gain {gains[mask].mean():+.4f}  predicted {predicted[mask, 0].mean():+.4f}")
    metrics = gain_regression_metrics(predicted, gains[:, None], torch.ones_like(gains, dtype=torch.bool))
    print(f"    MAE {metrics['mae']:.4f}, Spearman {metrics['spearman']:+.3f}, sign accuracy {metrics['sign_accuracy']:.2f}, "
          f"positive precision {metrics['positive_precision']:.2f}, recall {metrics['positive_recall']:.2f}")

    print(f"  adaptive inference (cost_weight = nats of predicted gain paid per unit of relative compute; the context costs "
          f"{costs[0].item():.1f}x the local ROI):")
    table = {}
    for weight in args.cost_weights:
        provider = InMemoryContextProvider(batch["context_images"], batch["context_metas"], batch["context_valid_masks"], device=device)
        calls = []
        handle = model.encoder.register_forward_hook(lambda module, inputs, output: calls.append(tuple(inputs[0].shape)))
        with torch.no_grad():
            result = model.predict_adaptive(
                batch["local_image"], batch["local_meta"], provider, candidate_descriptors=outputs["candidate_descriptors"],
                cost_weight=weight,
            )
        handle.remove()
        entry = {}
        for kind in KINDS:
            index = torch.tensor([k == kind for k in kinds], device=device)
            entry[kind] = {
                "local_accuracy": object_class_accuracy(result["local_logits"][index], torch.cat([row["local_label"] for row in rows])[index]),
                "final_accuracy": object_class_accuracy(result["logits"][index], torch.cat([row["local_label"] for row in rows])[index]),
                "context_fraction": float((result["selected_actions"][index] > 0).float().mean()),
            }
        routing = routing_metrics(result["selected_actions"].cpu(), gains[:, None], costs, cost_weight=weight)
        entry.update({
            "contexts_executed": result["executed_context_count"],
            "context_encoder_calls": result["context_encoder_calls"],
            "mean_relative_cost": result["estimated_cost"].mean().item(),
            "oracle_agreement": routing["oracle_action_agreement"].item(),
            "oracle_regret": routing["oracle_utility_regret"].item(),
        })
        table[f"{weight:g}"] = entry
        print(f"    cost_weight {weight:g}: contexts executed {entry['contexts_executed']}/{len(kinds)} in "
              f"{entry['context_encoder_calls']} encoder call(s), mean cost {entry['mean_relative_cost']:.2f}, oracle agreement "
              f"{entry['oracle_agreement']:.2f}, regret {entry['oracle_regret']:+.4f}")
        for kind in KINDS:
            print(f"      {kind.replace('_', '-'):17s} context used {entry[kind]['context_fraction']:.2f}  "
                  f"accuracy local {entry[kind]['local_accuracy']:.2f} -> final {entry[kind]['final_accuracy']:.2f}")
    return {"gain_metrics": metrics, "routing": table, **per_kind}


def train_on_synthetic_task(args, device):
    print(f"\n=== Synthetic context-dependent task ({args.marker} cue), staged training on {device} ===")
    print("Two object classes look identical inside the ROI; the class is written by a remote cue. Half of the")
    print("ROIs ('self-sufficient') have a contrast that reveals the class locally. 'local' is the accuracy of")
    print("the local prediction on the object voxels (0.5 = chance), 'candidate' the one with context.\n")
    torch.manual_seed(args.seed)
    train, test, context_shapes = build_data(args)
    channels = FULL_CHANNELS if args.channels == "full" else SMALL_CHANNELS
    model = ASCUNet3D(num_classes=NUM_CLASSES, feature_channels=channels, context_shapes=context_shapes,
                      routing=RouterConfig(mode="learned_gain"), gain=GainConfig(output_init_std=args.output_init_std),
                      residual_init_std=1e-3).to(device)
    batcher = SyntheticNestedBatcher(train, context_shapes, seed=300 + args.seed)
    gain = build_gain_data(args)
    gain_batcher = SyntheticNestedBatcher(gain, context_shapes, seed=350 + args.seed)
    criterion = ASCSupervisedLoss(LossConfig(), NUM_CLASSES)
    history = {"test": test, "context_shapes": context_shapes, "curve": []}
    for stage, steps, lr in (("A", args.steps_a, args.lr), ("B", args.steps_b, args.lr), ("C", args.steps_c, args.gain_lr)):
        if not steps:
            continue
        note = {"A": " (local U-Net)", "B": " (+ context branch)", "C": " (gain predictor, segmentation frozen)"}[stage]
        print(f"Stage {stage}: {steps} steps, lr {lr:g}" + note)
        if stage == "C" and args.gain_volumes:
            print(f"  targets measured on {args.gain_volumes} volumes that Stages A and B never used")
        stage_batcher, num_volumes = (gain_batcher, args.gain_volumes) if stage == "C" and args.gain_volumes else (batcher, args.train_volumes)
        begin = time.time()
        train_stage(model, stage, steps, lr, stage_batcher, num_volumes, test, context_shapes, criterion, args, device, history)
        print(f"  done in {time.time() - begin:.0f}s")
    final = history["curve"][-1]
    needed, sufficient = final["context_needed"], final["self_sufficient"]
    print("\nWhat this run shows (one seed of a toy task):")
    print(f"  * local-only accuracy on ROIs that need the context: {needed['local']:.2f} (chance is 0.5)")
    print(f"  * with the context branch: {needed['candidate']:.2f}, measured gain {needed['gain']:+.3f} nats/voxel")
    print(f"  * ROIs that are locally sufficient: local {sufficient['local']:.2f}, gain {sufficient['gain']:+.3f}")
    took_off = needed["candidate"] > 0.9 and needed["gain"] > 0.05
    print("  -> the context branch DID transport the remote cue in this run." if took_off else
          "  -> the context branch did NOT learn to use the cue in this run (take-off is stochastic: "
          "see the gate, try another seed or more Stage-B steps).")
    report = {"args": vars(args), "curve": history["curve"]}
    if args.steps_c:
        report.update(adaptive_inference(model, history, args, device))
        gap = report["predicted"]["context_needed"] - report["predicted"]["self_sufficient"]
        print(f"  * predicted gain of the two ROI kinds differs by {gap:+.4f} (measured difference "
              f"{report['measured']['context_needed'] - report['measured']['self_sufficient']:+.4f})")
        print("  -> the gain predictor separated the ROIs that need the context from the others."
              if gap > max(0.01, 0.25 * (report["measured"]["context_needed"] - report["measured"]["self_sufficient"])) else
              "  -> the gain predictor did NOT separate the ROIs that need the context: the gain of such an ROI is often "
              "about 0 (the local guess happens to be right), so a per-ROI regression mostly predicts 0.  "
              "That is a limit of the toy task, which the real data may not share.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="cuda:N or cpu (default: cuda:0 if available)")
    parser.add_argument("--train", action="store_true", help="also run the staged training on the synthetic task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--marker", choices=["slab", "sphere"], default="slab", help="remote class cue")
    parser.add_argument("--channels", choices=["small", "full"], default="small", help="feature channels of the U-Net")
    parser.add_argument("--train_volumes", type=int, default=96)
    parser.add_argument("--test_volumes", type=int, default=64)
    parser.add_argument("--gain_volumes", type=int, default=48,
                        help="volumes reserved for Stage C (0: measure the gain targets on the training volumes)")
    parser.add_argument("--steps_a", type=int, default=1500, help="Stage A (local U-Net) steps")
    parser.add_argument("--steps_b", type=int, default=1500, help="Stage B (context branch) steps")
    parser.add_argument("--steps_c", type=int, default=1500, help="Stage C (gain predictor) steps")
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--gain_lr", type=float, default=TrainingConfig().gain_lr,
                        help="learning rate of the gain predictor in stage C (0.01 drove the head to a constant output in a check)")
    parser.add_argument("--output_init_std", type=float, default=GainConfig().output_init_std,
                        help="initial std of the gain head's last layer (0: every prediction starts at exactly 0)")
    parser.add_argument("--cost_weights", type=float, nargs="+", default=[0.0, 0.002, 0.01],
                        help="routing cost weights tried by the adaptive inference")
    parser.add_argument("--out", default=None, help="write the measured report to this JSON file")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch default)")
    args = parser.parse_args()
    device = torch.device(args.device) if args.device else default_device()
    if args.threads:
        torch.set_num_threads(args.threads)

    api_tour(device)
    report = train_on_synthetic_task(args, device) if args.train else None
    if args.out and report is not None:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"\nreport written to {args.out}")


if __name__ == "__main__":
    main()
