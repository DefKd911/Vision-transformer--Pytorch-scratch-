import json
from collections import Counter
from data_loader import get_datasets

with open('Human emotion Detection/config.json') as f:
    config = json.load(f)


def summarize_dataset():
    train_dataset, val_dataset = get_datasets()
    train_counts = Counter([label for _, label in train_dataset.samples])
    val_counts = Counter([label for _, label in val_dataset.samples])
    print("Classes:", train_dataset.classes)
    print(f"Train size: {len(train_dataset)} | Val size: {len(val_dataset)}")
    print("Train per-class counts:", {train_dataset.classes[k]: v for k, v in train_counts.items()})
    print("Val per-class counts:", {val_dataset.classes[k]: v for k, v in val_counts.items()})


if __name__ == "__main__":
    summarize_dataset()