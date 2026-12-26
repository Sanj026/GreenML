"""Run Phase 2 configs one change at a time and track energy with CodeCarbon."""

import json
import os
import statistics
import sys
import time
import traceback
from contextlib import nullcontext
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from models.simple_cnn import SimpleCNN

try:
  from codecarbon import EmissionsTracker
except ImportError:
  EmissionsTracker = None

EPOCHS = 10
SEED = 42
RUNS_PER_CONFIG = 3

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# Defaults when a config does not override a field
BASELINE = {
  "batch_size": 64,
  "optimizer": "adam",
  "lr": 0.001,
  "precision": "fp32",
  "architecture": "SimpleCNN",
}

EXPERIMENTS = [
  # batch size
  {
    "name": "batch_32",
    "batch_size": 32,
    "optimizer": "adam",
    "lr": 0.001,
    "precision": "fp32",
    "architecture": "SimpleCNN",
  },
  {
    "name": "batch_64",
    "batch_size": 64,
    "optimizer": "adam",
    "lr": 0.001,
    "precision": "fp32",
    "architecture": "SimpleCNN",
    "is_baseline": True,
  },
  {
    "name": "batch_128",
    "batch_size": 128,
    "optimizer": "adam",
    "lr": 0.001,
    "precision": "fp32",
    "architecture": "SimpleCNN",
  },
  {
    "name": "batch_256",
    "batch_size": 256,
    "optimizer": "adam",
    "lr": 0.001,
    "precision": "fp32",
    "architecture": "SimpleCNN",
  },
  # optimiser
  {
    "name": "optimiser_sgd",
    "batch_size": 64,
    "optimizer": "sgd",
    "lr": 0.01,
    "precision": "fp32",
    "architecture": "SimpleCNN",
  },
  {
    "name": "optimiser_rmsprop",
    "batch_size": 64,
    "optimizer": "rmsprop",
    "lr": 0.001,
    "precision": "fp32",
    "architecture": "SimpleCNN",
  },
  # precision
  {
    "name": "precision_fp16",
    "batch_size": 64,
    "optimizer": "adam",
    "lr": 0.001,
    "precision": "fp16",
    "architecture": "SimpleCNN",
  },
  # architecture
  {
    "name": "architecture_resnet18",
    "batch_size": 64,
    "optimizer": "adam",
    "lr": 0.001,
    "precision": "fp32",
    "architecture": "ResNet18",
  },
]


def get_device():
  if torch.backends.mps.is_available():
    return torch.device("mps")
  if torch.cuda.is_available():
    return torch.device("cuda")
  return torch.device("cpu")


def set_seed(seed):
  torch.manual_seed(seed)
  torch.backends.cudnn.deterministic = True


def get_data_loaders(data_dir, batch_size):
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
    train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
  )
  test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
  )
  return train_loader, test_loader


def build_model(architecture, num_classes=10):
  if architecture == "SimpleCNN":
    return SimpleCNN(num_classes=num_classes)
  if architecture == "ResNet18":
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
  raise ValueError("Unknown architecture: {}".format(architecture))


def build_optimizer(name, params, lr):
  name = name.lower()
  if name == "adam":
    return optim.Adam(params, lr=lr)
  if name == "sgd":
    return optim.SGD(params, lr=lr, momentum=0.9)
  if name == "rmsprop":
    return optim.RMSprop(params, lr=lr)
  raise ValueError("Unknown optimizer: {}".format(name))


_AUTOCAST_DEVICE = None  # set once after we know whether MPS autocast works


def resolve_autocast_device(device, precision):
  """Pick autocast device for FP16. Prefer MPS; fall back to CPU if needed."""
  global _AUTOCAST_DEVICE
  if precision != "fp16":
    return None
  if _AUTOCAST_DEVICE is not None:
    return _AUTOCAST_DEVICE

  if device.type == "mps":
    try:
      with torch.autocast(device_type="mps", dtype=torch.float16):
        _ = torch.randn(2, 2, device=device) @ torch.randn(2, 2, device=device)
      _AUTOCAST_DEVICE = "mps"
      print("  Using torch.autocast(device_type='mps') for FP16")
    except Exception:
      _AUTOCAST_DEVICE = "cpu"
      print("  MPS autocast unsupported, falling back to torch.autocast('cpu')")
  elif device.type == "cuda":
    _AUTOCAST_DEVICE = "cuda"
  else:
    _AUTOCAST_DEVICE = "cpu"
  return _AUTOCAST_DEVICE


def get_autocast_context(device, precision):
  """Return an autocast context for FP16, or a no-op for FP32."""
  autocast_device = resolve_autocast_device(device, precision)
  if autocast_device is None:
    return nullcontext()
  return torch.autocast(device_type=autocast_device, dtype=torch.float16)


def train_one_epoch(model, loader, criterion, optimizer, device, precision):
  model.train()
  running_loss = 0.0
  correct = 0
  total = 0
  autocast_ctx = get_autocast_context(device, precision)

  for images, labels in loader:
    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    with autocast_ctx:
      outputs = model(images)
      loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    running_loss += loss.item() * images.size(0)
    _, predicted = outputs.max(1)
    total += labels.size(0)
    correct += predicted.eq(labels).sum().item()

  return running_loss / total, 100.0 * correct / total


def evaluate(model, loader, criterion, device, precision):
  model.eval()
  running_loss = 0.0
  correct = 0
  total = 0
  autocast_ctx = get_autocast_context(device, precision)

  with torch.no_grad():
    for images, labels in loader:
      images = images.to(device)
      labels = labels.to(device)

      with autocast_ctx:
        outputs = model(images)
        loss = criterion(outputs, labels)

      running_loss += loss.item() * images.size(0)
      _, predicted = outputs.max(1)
      total += labels.size(0)
      correct += predicted.eq(labels).sum().item()

  return running_loss / total, 100.0 * correct / total


def count_existing_results(results_dir, experiment_name):
  """How many result JSONs we already have for this experiment.

  batch_64 also counts files saved as experiment='baseline'.
  """
  count = 0
  if not os.path.isdir(results_dir):
    return 0
  for filename in os.listdir(results_dir):
    if not filename.endswith(".json"):
      continue
    path = os.path.join(results_dir, filename)
    try:
      with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
      name = data.get("experiment", "")
      if name == experiment_name:
        count += 1
      elif experiment_name == "batch_64" and name == "baseline":
        count += 1
    except (json.JSONDecodeError, OSError):
      continue
  return count


def load_existing_run_metrics(results_dir, experiment_name):
  """Pull accuracy/energy from existing JSONs (used for the summary table)."""
  metrics = []
  if not os.path.isdir(results_dir):
    return metrics
  entries = []
  for filename in os.listdir(results_dir):
    if not filename.endswith(".json"):
      continue
    path = os.path.join(results_dir, filename)
    try:
      with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
      name = data.get("experiment", "")
      match = name == experiment_name
      if experiment_name == "batch_64" and name == "baseline":
        match = True
      if match:
        entries.append((
          data.get("timestamp", filename),
          {
            "final_test_acc": data["final_test_acc"],
            "energy_kwh": data["energy_kwh"],
          },
        ))
    except (json.JSONDecodeError, OSError, KeyError):
      continue
  entries.sort(key=lambda x: x[0])
  return [m for _, m in entries]


def run_single_training(config, device, data_dir, results_dir, emissions_dir):
  """One full training run for a config. Returns the results dict."""
  set_seed(SEED)

  train_loader, test_loader = get_data_loaders(data_dir, config["batch_size"])
  model = build_model(config["architecture"]).to(device)
  criterion = nn.CrossEntropyLoss()
  optimizer = build_optimizer(config["optimizer"], model.parameters(), config["lr"])

  history = []
  final_test_acc = 0.0
  precision = config["precision"]

  tracker = EmissionsTracker(
    project_name="greenml",
    output_dir=emissions_dir,
    log_level="warning",
    allow_multiple_runs=True,
  )

  wall_start = time.time()
  tracker.start()

  for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_one_epoch(
      model, train_loader, criterion, optimizer, device, precision
    )
    test_loss, test_acc = evaluate(
      model, test_loader, criterion, device, precision
    )
    final_test_acc = test_acc

    history.append({
      "epoch": epoch,
      "train_loss": round(train_loss, 4),
      "train_acc": round(train_acc, 2),
      "test_loss": round(test_loss, 4),
      "test_acc": round(test_acc, 2),
    })

    print(
      "  Epoch {}/{} - loss: {:.4f} - acc: {:.2f}%".format(
        epoch, EPOCHS, train_loss, test_acc
      )
    )

  emissions_kg = tracker.stop()
  wall_time_sec = time.time() - wall_start
  energy_kwh = tracker.final_emissions_data.energy_consumed

  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  results = {
    "experiment": config["name"],
    "timestamp": timestamp,
    "config": {
      "epochs": EPOCHS,
      "batch_size": config["batch_size"],
      "optimizer": config["optimizer"],
      "lr": config["lr"],
      "precision": config["precision"],
      "architecture": config["architecture"],
    },
    "device": device.type,
    "wall_time_sec": round(wall_time_sec, 2),
    "energy_kwh": round(energy_kwh, 6),
    "emissions_kg": round(emissions_kg, 8) if emissions_kg is not None else 0.0,
    "final_test_acc": round(final_test_acc, 2),
    "history": history,
  }

  results_path = os.path.join(
    results_dir, "{}_{}.json".format(config["name"], timestamp)
  )
  with open(results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

  print("  Results saved to {}".format(results_path))
  return results


def print_summary(summary_rows):
  print("\n" + "=" * 72)
  print("EXPERIMENT SUMMARY (mean across runs)")
  print("=" * 72)
  header = "{:<28} {:>8} {:>14} {:>14} {:>6}".format(
    "Experiment", "Runs", "Mean Acc %", "Mean Energy kWh", "Status"
  )
  print(header)
  print("-" * 72)

  for row in summary_rows:
    if row["status"] == "ok" and row["n"] > 0:
      line = "{:<28} {:>8} {:>14.2f} {:>14.6f} {:>6}".format(
        row["name"],
        row["n"],
        row["mean_acc"],
        row["mean_energy"],
        "OK",
      )
    else:
      line = "{:<28} {:>8} {:>14} {:>14} {:>6}".format(
        row["name"],
        row["n"],
        "-",
        "-",
        row["status"].upper(),
      )
    print(line)

  print("=" * 72)


def main():
  if EmissionsTracker is None:
    raise RuntimeError("codecarbon is required. Install with: pip install codecarbon")

  # Stop CodeCarbon from prompting for sudo (powermetrics)
  if "SUDO_ASKPASS" not in os.environ:
    os.environ["SUDO_ASKPASS"] = "/usr/bin/false"

  set_seed(SEED)
  device = get_device()
  print("Device: {}".format(device))
  if device.type != "mps":
    print("WARNING: expected MPS on Apple Silicon, got {}".format(device.type))

  data_dir = os.path.join(PROJECT_ROOT, "data")
  results_dir = os.path.join(PROJECT_ROOT, "results")
  emissions_dir = os.path.join(PROJECT_ROOT, "emissions")
  os.makedirs(data_dir, exist_ok=True)
  os.makedirs(results_dir, exist_ok=True)
  os.makedirs(emissions_dir, exist_ok=True)

  all_metrics = {}
  summary_rows = []

  for config in EXPERIMENTS:
    name = config["name"]
    print("\n" + "#" * 72)
    print("EXPERIMENT: {}".format(name))
    print(
      "  batch={}  optimizer={}  lr={}  precision={}  arch={}".format(
        config["batch_size"],
        config["optimizer"],
        config["lr"],
        config["precision"],
        config["architecture"],
      )
    )
    print("#" * 72)

    # Skip if we already have enough runs on disk
    existing_metrics = load_existing_run_metrics(results_dir, name)
    run_metrics = existing_metrics[:RUNS_PER_CONFIG]
    already = len(run_metrics)

    if already >= RUNS_PER_CONFIG:
      label = "baseline/batch_64" if config.get("is_baseline") else name
      print(
        "  Skipping {} - {} existing results found.".format(label, already)
      )
      all_metrics[name] = run_metrics
      mean_acc = statistics.mean([m["final_test_acc"] for m in run_metrics])
      mean_energy = statistics.mean([m["energy_kwh"] for m in run_metrics])
      summary_rows.append({
        "name": name,
        "n": len(run_metrics),
        "mean_acc": mean_acc,
        "mean_energy": mean_energy,
        "status": "ok",
      })
      continue

    failed = False
    for run_idx in range(already + 1, RUNS_PER_CONFIG + 1):
      print("\n>>> {} - run {}/{}".format(name, run_idx, RUNS_PER_CONFIG))
      try:
        result = run_single_training(
          config, device, data_dir, results_dir, emissions_dir
        )
        run_metrics.append({
          "final_test_acc": result["final_test_acc"],
          "energy_kwh": result["energy_kwh"],
        })
      except Exception as exc:
        failed = True
        print("ERROR in {} run {}/{}: {}".format(name, run_idx, RUNS_PER_CONFIG, exc))
        traceback.print_exc()
        print("Continuing to next run/experiment...")

    all_metrics[name] = run_metrics

    if run_metrics:
      mean_acc = statistics.mean([m["final_test_acc"] for m in run_metrics])
      mean_energy = statistics.mean([m["energy_kwh"] for m in run_metrics])
      summary_rows.append({
        "name": name,
        "n": len(run_metrics),
        "mean_acc": mean_acc,
        "mean_energy": mean_energy,
        "status": "ok" if not failed else "partial",
      })
    else:
      summary_rows.append({
        "name": name,
        "n": 0,
        "mean_acc": None,
        "mean_energy": None,
        "status": "failed",
      })

  print_summary(summary_rows)


if __name__ == "__main__":
  main()
