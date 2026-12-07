"""Train, evaluate, and export Retina Review on the official OCTMNIST splits."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
URL = "https://zenodo.org/records/10519652/files/octmnist.npz"
CHECKSUM = "c68d92d5b585d8d81f7112f81e2d0842"
LABELS = ["Choroidal neovascularization", "Diabetic macular edema", "Drusen", "Normal"]
SHORT_LABELS = ["CNV", "DME", "Drusen", "Normal"]
TARGET = 0.90
PREFIX = "window.RETINA_REVIEW = "
COLUMNS = 32
ASSETS = ROOT / "docs" / "assets"
WEIGHTS = ROOT / "retina_cnn.pt"


class RetinaCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(32 * 3 * 3, len(LABELS)),
        )


def check_archive(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "md5").hexdigest()
    if digest != CHECKSUM:
        raise SystemExit(f"OCTMNIST checksum mismatch for {path}. Obtain a fresh copy from {URL}")


def prepare_archive(path):
    if path.exists():
        check_archive(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as file:
        temporary = Path(file.name)
    try:
        urllib.request.urlretrieve(URL, temporary)
        check_archive(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_split(path, split):
    with np.load(path, allow_pickle=False) as archive:
        images = torch.from_numpy(archive[f"{split}_images"]).unsqueeze(1)
        labels = torch.from_numpy(archive[f"{split}_labels"].ravel()).long()
    return images, labels


def pixels(images):
    return images.float().div(255)


@torch.inference_mode()
def predict(model, images):
    model.eval()
    outputs = [model(pixels(batch)).softmax(dim=1).max(dim=1) for batch in images.split(256)]
    return torch.cat([part.indices for part in outputs]), torch.cat([part.values for part in outputs])


def calibration(scores):
    # At least 90% of validation images pass. Ties at the cutoff are all accepted.
    needed = math.ceil(TARGET * len(scores))
    return scores.sort(descending=True).values[needed - 1].item()


def summarize(labels, predictions, scores, threshold):
    correct = predictions == labels
    accepted = scores >= threshold
    accepted_count = int(accepted.sum())
    size = len(LABELS)
    counts = torch.bincount(labels * size + predictions, minlength=size ** 2).reshape(size, size)
    f1 = 2 * counts.diag().double() / (counts.sum(0) + counts.sum(1)).clamp_min(1)
    return {
        "testCount": len(labels),
        "baselineAccuracy": int(correct.sum()) / len(labels),
        "macroF1": f1.mean().item(),
        "accepted": accepted_count,
        "coverage": accepted_count / len(labels),
        "acceptedAccuracy": int((correct & accepted).sum()) / accepted_count if accepted_count else None,
        "deferred": int((~accepted).sum()),
        "incorrectDeferred": int((~correct & ~accepted).sum()),
        "correctDeferred": int((correct & ~accepted).sum()),
        "byClass": [
            {"total": int((labels == i).sum()), "accepted": int(((labels == i) & accepted).sum())}
            for i in range(size)
        ],
    }


def test_report(model, path, policy):
    images, labels = load_split(path, "test")
    predictions, scores = predict(model, images)
    summary = summarize(labels, predictions, scores, policy["threshold"])
    rows = list(zip(labels.tolist(), predictions.tolist(), scores.tolist()))
    return {
        "labels": LABELS, "shortLabels": SHORT_LABELS, "policy": policy,
        "summary": summary, "rows": rows, "columns": COLUMNS,
    }, images


def make_atlas(images):
    # One offline sprite sheet with a fixed tile for each zero-based test index.
    tiles = images.squeeze(1).numpy()
    rows = math.ceil(len(tiles) / COLUMNS)
    atlas = np.zeros((rows * COLUMNS, 28, 28), dtype=np.uint8)
    atlas[:len(tiles)] = tiles
    grid = atlas.reshape(rows, COLUMNS, 28, 28).transpose(0, 2, 1, 3)
    return Image.fromarray(grid.reshape(rows * 28, COLUMNS * 28))


def read_report():
    source = (ASSETS / "results.js").read_text().strip()
    return json.loads(source.removeprefix(PREFIX).removesuffix(";"))


def verify(path):
    checkpoint = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    model = RetinaCNN()
    model.load_state_dict(checkpoint["weights"])
    policy = checkpoint["policy"]
    val_images, val_labels = load_split(path, "val")
    predicted, scores = predict(model, val_images)
    reproduced_cutoff = calibration(scores)
    if (not math.isclose(reproduced_cutoff, policy["threshold"], abs_tol=2e-6)
            or int((scores >= reproduced_cutoff).sum()) != policy["validationAccepted"]
            or int((predicted == val_labels).sum()) != policy["validationCorrect"]):
        raise SystemExit("Validation policy differs from the checkpoint.")
    actual, images = test_report(model, path, policy)
    expected = read_report()
    for key in ("labels", "shortLabels", "policy", "summary", "columns"):
        if actual[key] != expected[key]:
            raise SystemExit(f"Bundled {key} differs from the recomputed report.")
    if len(actual["rows"]) != len(expected["rows"]):
        raise SystemExit("Bundled test set has a different length.")
    for i, (current, saved) in enumerate(zip(actual["rows"], expected["rows"])):
        if tuple(saved[:2]) != current[:2] or not math.isclose(current[2], saved[2], abs_tol=2e-6):
            raise SystemExit(f"Bundled prediction differs at test index {i}.")
    with Image.open(ASSETS / "test-atlas.png") as saved_atlas:
        if not np.array_equal(np.asarray(make_atlas(images)), np.asarray(saved_atlas)):
            raise SystemExit("Bundled atlas does not match the test images.")
    print(json.dumps(actual["summary"], indent=2))
    print("Verified the validation threshold, full test results, and offline assets.")


def train(path, epochs, train_size, seed):
    torch.manual_seed(seed)
    images, labels = load_split(path, "train")
    val_images, val_labels = load_split(path, "val")
    indices = torch.randperm(len(labels))[:train_size]
    loader = DataLoader(TensorDataset(images[indices], labels[indices]), batch_size=128, shuffle=True)
    model = RetinaCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(pixels(batch)), targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(targets)
        schedule.step()
        predictions, _ = predict(model, val_images)
        correct = int((predictions == val_labels).sum())
        history.append(correct / len(val_labels))
        if best is None or correct > best["correct"]:
            best = {"epoch": epoch, "correct": correct,
                    "weights": {name: value.clone() for name, value in model.state_dict().items()}}
        print(f"Epoch {epoch:2d}  loss {loss_sum / len(indices):.4f}  validation {history[-1]:.2%}", flush=True)

    model.load_state_dict(best["weights"])
    _, scores = predict(model, val_images)
    threshold = calibration(scores)
    policy = {
        "threshold": threshold, "targetCoverage": TARGET,
        "validationAccepted": int((scores >= threshold).sum()), "validationCount": len(val_labels),
        "validationCorrect": best["correct"], "bestEpoch": best["epoch"], "history": history,
        "seed": seed, "trainCount": len(indices), "trainAvailable": len(labels),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    # Save the selected weights and frozen validation policy before reading test labels or images.
    torch.save({"weights": best["weights"], "policy": policy}, WEIGHTS)
    print(f"Frozen validation threshold: {threshold:.8f}", flush=True)
    report, test_images = test_report(model, path, policy)
    ASSETS.mkdir(parents=True, exist_ok=True)
    make_atlas(test_images).save(ASSETS / "test-atlas.png")
    (ASSETS / "results.js").write_text(PREFIX + json.dumps(report, separators=(",", ":")) + ";\n")
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "octmnist.npz")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train-size", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.train_size, args.threads) < 1:
        parser.error("epochs, train-size, and threads must be positive")
    torch.set_num_threads(args.threads)
    prepare_archive(args.data)
    if args.verify:
        verify(args.data)
    else:
        train(args.data, args.epochs, args.train_size, args.seed)


if __name__ == "__main__":
    main()
