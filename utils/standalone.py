"""Local paths, logging and device-independent validation for the standalone runner."""
from datetime import datetime
import logging
from pathlib import Path

import torch

from models.asc_unet.inference import local_windows, pad_volume_to_patch, unpad_volume, window_origins


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT_PATH = str(ROOT / "runs")
DEFAULT_DETERMINISTIC = "true"
DEFAULT_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DEFAULT_SEED = 2026
DATASET_CONFIGS = {
    alias: {
        "config": str(ROOT / "configs" / family / f"{alias.lower()}.yaml"),
        "base_dir": str(ROOT / "data" / alias),
        "labelnum": labelnum,
    }
    for alias, family, labelnum in (
        ("FLARE20", "flare", 20),
        ("FLARE40", "flare", 40),
        ("AMOS80", "amos", 80),
        ("AMOS120", "amos", 120),
    )
}


def count_params(model):
    return sum(parameter.numel() for parameter in model.parameters()) / 1e6


def init_log(name, level, log_file):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    formatter = logging.Formatter("[%(asctime)s][%(levelname)8s] %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def write_run_stamp(checkpoint_root, method_name, experiment, **metadata):
    run_dir = Path(metadata["cp_path"])
    path = run_dir / "run_stamp.log"
    values = {
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "method": method_name,
        "experiment": experiment,
        "checkpoint_root": checkpoint_root,
        "source_commit": "9832190",
        **metadata,
    }
    report = "\n".join(f"{key}: {value}" for key, value in values.items())
    with path.open("a", encoding="utf-8") as handle:
        handle.write(report + "\n")
    return path, report


@torch.inference_mode()
def evaluate_local_volumes(volumes, model, dataset_cfg, device, window_batch):
    """Local logits with the upstream window grid and foreground Dice aggregation."""
    model.eval()
    patch = tuple(dataset_cfg["val_patch_size"])
    nclass = int(dataset_cfg["nclass"])
    case_scores = []
    for image, label in volumes:
        label = label.to(device)
        image, before = pad_volume_to_patch(image.to(device), patch)
        shape = image.shape[-3:]
        origins = window_origins(shape, patch)
        score = torch.zeros((nclass, *shape), device=device)
        count = torch.zeros(shape, device=device)
        for start in range(0, len(origins), window_batch):
            chunk = origins[start : start + window_batch]
            windows, _ = local_windows(image, chunk, patch, before)
            probabilities = model(windows).float().softmax(dim=1)
            for probability, (d, h, w) in zip(probabilities, chunk):
                region = (slice(d, d + patch[0]), slice(h, h + patch[1]), slice(w, w + patch[2]))
                score[(slice(None), *region)] += probability
                count[region] += 1
        score /= count.clamp_min_(1)
        prediction = unpad_volume(score, before, label.shape).argmax(dim=0)
        dice = []
        for class_id in range(1, nclass):
            target = label == class_id
            predicted = prediction == class_id
            dice.append(2 * (target & predicted).sum() / (target.sum() + predicted.sum() + 1e-7))
        case_scores.append(torch.stack(dice))
    per_class = torch.stack(case_scores).mean(dim=0)
    return per_class.mean(), per_class
