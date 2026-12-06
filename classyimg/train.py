"""Fit feature gains on 80 CIFAR-100 classes and evaluate 20 disjoint classes."""
import argparse
import io
import json
import os
import random
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image

from .model import BACKBONE, REVISION, ClassyImg

DATASET = "uoft-cs/cifar100"
DATA_REV = "aadb3af77e9048adbea6b47c21a81e47dd092ae5"
SEED = 714


def dataset(split):
    path = hf_hub_download(DATASET, f"cifar100/{split}-00000-of-00001.parquet",
                           repo_type="dataset", revision=DATA_REV)
    return pq.read_table(path, columns=["img", "fine_label"])


def examples(table, classes, count, seed):
    groups = {c: [] for c in classes}
    for i, label in enumerate(table["fine_label"].to_pylist()):
        if label in groups:
            groups[label].append(i)
    rng = random.Random(seed)
    rows = [(i, j) for j, c in enumerate(classes) for i in rng.sample(groups[c], count)]
    rng.shuffle(rows)
    return rows


def encode(model, table, rows, batch_size):
    chunks = []
    for start in range(0, len(rows), batch_size):
        images = []
        for i, _ in rows[start:start+batch_size]:
            data = table["img"][i].as_py()["bytes"]
            with Image.open(io.BytesIO(data)) as img:
                images.append(img.convert("RGB"))
        chunks.append(model.images(images))
        if start % (10 * batch_size) == 0:
            print(f"Encoded {min(start+batch_size, len(rows))}/{len(rows)} images", flush=True)
    return torch.cat(chunks), torch.tensor([label for _, label in rows], device=model.device)


def accuracy(logits, targets):
    order = logits.topk(5, dim=1).indices
    total = targets.numel()
    return {"top1": (order[:, 0] == targets).sum().item() / total,
            "top5": (order == targets[:, None]).any(dim=1).sum().item() / total}


def train(train_per_class=32, test_per_class=32, batch_size=32, device=None):
    if not (1 <= train_per_class <= 500 and 1 <= test_per_class <= 100 and batch_size > 0):
        raise ValueError("Check CIFAR-100 sample counts and batch size")
    torch.manual_seed(SEED)
    model = ClassyImg(device=device)
    training = dataset("train")
    features = json.loads(training.schema.metadata[b"huggingface"])["info"]["features"]
    names = [s.replace("_", " ") for s in features["fine_label"]["names"]]
    classes = list(range(len(names)))
    random.Random(SEED).shuffle(classes)
    seen, unseen = sorted(classes[:80]), sorted(classes[80:])
    x, y = encode(model, training, examples(training, seen, train_per_class, SEED), batch_size)
    train_labels = model.labels([names[i] for i in seen])
    delta = torch.nn.Parameter(torch.zeros_like(model.gain))
    optimizer = torch.optim.Adam([delta], lr=0.035)
    for _ in range(60):
        # Bound the gain in each visual feature direction to preserve pretrained geometry.
        gain = 1 + 0.25 * delta.tanh()
        logits = F.normalize(x * gain) @ train_labels.T * model.scale
        loss = F.cross_entropy(logits, y) + 0.1 * (gain - 1).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    gain = (1 + 0.25 * delta.detach().tanh())
    test = dataset("test")
    xx, yy = encode(model, test, examples(test, unseen, test_per_class, SEED + 1), batch_size)
    test_labels = model.labels([names[i] for i in unseen])
    metrics = {"baseline": accuracy(xx @ test_labels.T, yy),
               "classyimg": accuracy(F.normalize(xx * gain) @ test_labels.T, yy)}
    return {"format": 1, "name": "ClassyImg", "backbone": BACKBONE, "revision": REVISION,
            "gain": gain.cpu().tolist(), "dataset": DATASET, "dataset_revision": DATA_REV,
            "seed": SEED, "device": str(model.device),
            "fit_classes": [names[i] for i in seen], "eval_classes": [names[i] for i in unseen],
            "train_images": len(y), "eval_images": len(yy), "metrics": metrics}


def save(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    os.replace(out.name, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-per-class", type=int, default=32)
    parser.add_argument("--test-per-class", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device")
    parser.add_argument("--output", type=Path, default=Path("weights/classyimg.json"))
    args = parser.parse_args()
    result = train(args.train_per_class, args.test_per_class, args.batch_size, args.device)
    save(result, args.output)
    print(json.dumps(result["metrics"], indent=2))
