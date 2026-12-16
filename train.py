"""Cross-validate, then save the final model in model.pt.    Run: python train.py"""
import random
import time

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2

from model import CLASSES, build_model, eval_transform, predict, save_model

# Your settings: change ONE at a time, and write down what each change gives.
MODEL = "efficientnet_b0"
FOLDS = 5
HEAD_EPOCHS = 5           # stage 1: only the new head learns
FINE_EPOCHS = 20          # stage 2: the whole network learns
BATCH_SIZE = 32
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
WEIGHT_DECAY = 0.05
MIXUP = 0.0               # experiment: try 0.2
ENSEMBLE = True           # True: model.pt = the 5 fold models. False: one model trained on all images
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

train_transform = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(0.2),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])


def make_folds(targets, k=FOLDS, seed=2):
    """Split the image numbers into k groups with the same number of each class."""
    rng, folds = random.Random(seed), [[] for _ in range(k)]
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(targets) if y == c]
        rng.shuffle(ids)
        for f in range(k):
            folds[f] += ids[f::k]
    return folds


def train_one_epoch(model, loader, optimizer, loss_fn, head=None, mix=None):
    """One pass over the training images. Return the average loss.
    head: if given, only this part is in training mode (the rest is frozen)."""
    model.train(head is None)
    if head is not None:
        head.train()
    total, count = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        if mix is not None:
            images, labels = mix(images, labels)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        correct += (model(images).argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)


def fit(train_ids, seed):
    """Train one model on these images, in two stages."""
    torch.manual_seed(seed)
    data = ImageFolder("data/train", transform=train_transform)
    loader = DataLoader(Subset(data, train_ids), BATCH_SIZE, shuffle=True, drop_last=True, num_workers=0)
    model = build_model(MODEL).to(DEVICE)
    head = model.fc if MODEL == "resnet18" else model.classifier
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    mix = v2.MixUp(alpha=MIXUP, num_classes=len(CLASSES)) if MIXUP else None

    for p in backbone:
        p.requires_grad = False
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    for epoch in range(1, HEAD_EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, loader, optimizer, loss_fn, head=head)
        print(f"   head {epoch}/{HEAD_EPOCHS}  loss {loss:.3f}  ({time.time() - start:.0f} s)", flush=True)

    for p in backbone:
        p.requires_grad = True
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": BACKBONE_LR},
                                   {"params": head.parameters(), "lr": HEAD_LR}], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, FINE_EPOCHS)
    for epoch in range(1, FINE_EPOCHS + 1):
        loss = train_one_epoch(model, loader, optimizer, loss_fn, mix=mix)
        scheduler.step()
        if epoch % 5 == 0:
            print(f"   fine {epoch}/{FINE_EPOCHS}  loss {loss:.3f}", flush=True)
    return model.eval()


def main():
    data = ImageFolder("data/train")
    assert data.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    folds = make_folds(data.targets)
    confusion = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.int)
    models, scores = [], []

    for f, val_ids in enumerate(folds):
        start = time.time()
        train_ids = [i for g, fold in enumerate(folds) if g != f for i in fold]
        model = fit(train_ids, seed=f)
        # We keep the LAST epoch: picking the best one on 100 images would flatter the score.
        images = [Image.open(data.samples[i][0]).convert("RGB") for i in val_ids]
        guesses = predict(model, images).argmax(dim=1).tolist()
        for i, g in zip(val_ids, guesses):
            confusion[data.targets[i], g] += 1
        scores.append(sum(data.targets[i] == g for i, g in zip(val_ids, guesses)) / len(val_ids))
        models.append(model.cpu())
        print(f"fold {f + 1}/{FOLDS}  accuracy {scores[-1]:.1%}  ({time.time() - start:.0f} s)")

    print(f"\nCross-validation accuracy: {sum(scores) / len(scores):.1%}")
    print("Confusion matrix (row = true class, column = prediction):")
    print(" " * 10 + "".join(f"{c[:6]:>8}" for c in CLASSES))
    for c, row in zip(CLASSES, confusion.tolist()):
        print(f"{c:10}" + "".join(f"{n:8}" for n in row))

    if ENSEMBLE:
        save_model(models, MODEL)
    else:
        save_model(fit(list(range(len(data))), seed=0), MODEL)
    print("Saved model.pt")


if __name__ == "__main__":
    main()