"""Train SimpleCNN on CIFAR-10 and log energy with CodeCarbon (baseline run)."""

import json
import os
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from models.simple_cnn import SimpleCNN

try:
  from codecarbon import EmissionsTracker
except ImportError:
  EmissionsTracker = None

EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
SEED = 42

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def get_device():
  if torch.backends.mps.is_available():
    return torch.device("mps")
  if torch.cuda.is_available():
    return torch.device("cuda")
  return torch.device("cpu")


def set_seed(seed):
  torch.manual_seed(seed)
  torch.backends.cudnn.deterministic = True


def get_data_loaders(data_dir):
  train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
  ])
  test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
  ])

  train_dataset = datasets.CIFAR10(
    root=data_dir, train=True, download=True, transform=train_transform
  )
  test_dataset = datasets.CIFAR10(
    root=data_dir, train=False, download=True, transform=test_transform
  )

  train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
  )
  test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
  )
  return train_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device):
  model.train()
  running_loss = 0.0
  correct = 0
  total = 0

  for images, labels in loader:
    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    running_loss += loss.item() * images.size(0)
    _, predicted = outputs.max(1)
    total += labels.size(0)
    correct += predicted.eq(labels).sum().item()

  return running_loss / total, 100.0 * correct / total


def evaluate(model, loader, criterion, device):
  model.eval()
  running_loss = 0.0
  correct = 0
  total = 0

  with torch.no_grad():
    for images, labels in loader:
      images = images.to(device)
      labels = labels.to(device)

      outputs = model(images)
      loss = criterion(outputs, labels)

      running_loss += loss.item() * images.size(0)
      _, predicted = outputs.max(1)
      total += labels.size(0)
      correct += predicted.eq(labels).sum().item()

  return running_loss / total, 100.0 * correct / total


def main():
  if EmissionsTracker is None:
    raise RuntimeError("codecarbon is required. Install with: pip install codecarbon")

  set_seed(SEED)

  device = get_device()
  if device.type != "mps":
    raise RuntimeError(f"MPS device required but got: {device.type}")

  data_dir = os.path.join(PROJECT_ROOT, "data")
  results_dir = os.path.join(PROJECT_ROOT, "results")
  emissions_dir = os.path.join(PROJECT_ROOT, "emissions")
  os.makedirs(data_dir, exist_ok=True)
  os.makedirs(results_dir, exist_ok=True)
  os.makedirs(emissions_dir, exist_ok=True)

  train_loader, test_loader = get_data_loaders(data_dir)

  model = SimpleCNN(num_classes=10).to(device)
  criterion = nn.CrossEntropyLoss()
  optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

  history = []
  final_test_acc = 0.0

  tracker = EmissionsTracker(
    project_name="greenml",
    output_dir=emissions_dir,
    log_level="warning",
  )

  wall_start = time.time()
  tracker.start()

  for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_one_epoch(
      model, train_loader, criterion, optimizer, device
    )
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    final_test_acc = test_acc

    history.append({
      "epoch": epoch,
      "train_loss": round(train_loss, 4),
      "train_acc": round(train_acc, 2),
      "test_loss": round(test_loss, 4),
      "test_acc": round(test_acc, 2),
    })

    print(
      f"Epoch {epoch}/{EPOCHS} - loss: {train_loss:.4f} - acc: {test_acc:.2f}%"
    )

  emissions_kg = tracker.stop()
  wall_time_sec = time.time() - wall_start

  energy_kwh = tracker.final_emissions_data.energy_consumed

  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  results = {
    "experiment": "baseline",
    "timestamp": timestamp,
    "config": {
      "epochs": EPOCHS,
      "batch_size": BATCH_SIZE,
      "optimizer": "adam",
      "lr": LEARNING_RATE,
      "precision": "fp32",
      "architecture": "SimpleCNN",
    },
    "device": device.type,
    "wall_time_sec": round(wall_time_sec, 2),
    "energy_kwh": round(energy_kwh, 6),
    "emissions_kg": round(emissions_kg, 8),
    "final_test_acc": round(final_test_acc, 2),
    "history": history,
  }

  results_path = os.path.join(results_dir, f"baseline_{timestamp}.json")
  with open(results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

  print(f"Results saved to {results_path}")


if __name__ == "__main__":
  main()
