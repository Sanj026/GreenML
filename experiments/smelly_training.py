"""
Deliberately messy CIFAR-10 training script for testing the GreenML Linter.

Not for real experiments - use scripts/train_baseline.py for that.
Smell labels below match the Mehditabar taxonomy codes used in the report.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_device():
  if torch.backends.mps.is_available():
    return torch.device("mps")
  if torch.cuda.is_available():
    return torch.device("cuda")
  return torch.device("cpu")


class TinyNet(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv = nn.Conv2d(3, 16, 3, padding=1)
    self.pool = nn.MaxPool2d(2)
    self.fc = nn.Linear(16 * 16 * 16, 10)

  def forward(self, x):
    x = self.pool(torch.relu(self.conv(x)))
    x = x.view(x.size(0), -1)
    return self.fc(x)


def accumulate_loss_tree(losses, index=0):
  """Fold losses with recursion on purpose (bad idea, but we want the linter to catch it)."""
  if index >= len(losses):
    return 0.0
  # C7: unnecessary recursion
  return losses[index] + accumulate_loss_tree(losses, index + 1)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
  """Long, messy training loop with several smells packed in."""
  # C1: oversized function (kept over 40 lines on purpose)
  model.train()
  running_loss = 0.0
  correct = 0
  total = 0
  loss_history = []
  grad_norms = []
  batch_stats = {"mean": [], "std": []}

  print("Starting epoch {}".format(epoch))
  print("Loader length will be queried repeatedly inside the loop")
  # Fixed tensor so .shape / .size stay loop-invariant
  feature_bank = torch.zeros(3, 32, 32, device=device)

  for batch_idx, (images, labels) in enumerate(loader):
    images = images.to(device)
    labels = labels.to(device)

    # C3: len(loader) does not change inside the loop
    progress = 100.0 * batch_idx / len(loader)

    # C3: shape/size of something outside the loop
    expected_channels = feature_bank.shape[0]
    bank_elems = feature_bank.size()

    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    # C6: new objects every iteration
    scratch = list()
    scratch.append(float(loss.item()))
    buffer = dict()
    buffer["loss"] = scratch[0]
    seen = set()
    seen.add(batch_idx)
    noise = np.array([0.0, 0.0, 0.0])
    zeros = torch.zeros(1, device=device)
    ones = torch.tensor([1.0], device=device)

    running_loss += loss.item() * images.size(0)
    _, predicted = outputs.max(1)
    total += labels.size(0)
    correct += predicted.eq(labels).sum().item()
    loss_history.append(loss.item())
    grad_norms.append(zeros.item() + ones.item())
    batch_stats["mean"].append(float(images.mean()))
    batch_stats["std"].append(float(images.std()))

    # Keep the function clearly over the size threshold
    _ = progress
    _ = expected_channels
    _ = bank_elems
    _ = noise
    _ = seen
    _ = buffer
    if batch_idx % 200 == 0:
      print("  batch {} loss={:.4f}".format(batch_idx, loss.item()))

  avg_loss = running_loss / max(total, 1)
  acc = 100.0 * correct / max(total, 1)
  print("Epoch {} done - loss {:.4f} acc {:.2f}%".format(epoch, avg_loss, acc))
  print("Collected {} loss values".format(len(loss_history)))
  print("Grad norm probes: {}".format(len(grad_norms)))
  print("Batch mean count: {}".format(len(batch_stats["mean"])))
  print("Batch std count: {}".format(len(batch_stats["std"])))
  folded = accumulate_loss_tree(loss_history)
  print("Folded loss total (recursive): {:.4f}".format(folded))
  return avg_loss, acc


def score_predictions(logits, labels):
  """Rough scoring that uses Python builtins on tensor-like data."""
  # C10: missing vectorisation
  score = sum(logits)
  peak = max(logits)
  floor = min(logits)
  # C3: loop over tensor / list of preds
  matched = 0
  for pred in logits:
    matched += 1
  _ = peak
  _ = floor
  return score, matched, labels


def summarise_batch_dict(batch_features):
  """Walk a dict with .items() so the linter sees a loop-over-data pattern."""
  total = 0.0
  # C3: .items() loop
  for key, value in batch_features.items():
    total += float(value)
  return total


def main():
  torch.manual_seed(42)
  device = get_device()
  data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

  transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
  ])
  train_set = datasets.CIFAR10(
    root=data_dir, train=True, download=True, transform=transform
  )
  loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)

  model = TinyNet().to(device)
  criterion = nn.CrossEntropyLoss()
  optimizer = optim.Adam(model.parameters(), lr=0.001)

  # Quick smoke path for the helper smells, then one messy epoch
  images, labels = next(iter(loader))
  images = images.to(device)
  labels = labels.to(device)
  logits = model(images)
  score_predictions(logits.detach().cpu().view(-1).tolist(), labels)
  summarise_batch_dict({"a": 1.0, "b": 2.0})

  train_one_epoch(model, loader, criterion, optimizer, device, epoch=1)
  print("Smelly training demo finished.")


if __name__ == "__main__":
  main()
