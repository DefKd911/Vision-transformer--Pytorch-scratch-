import json
import os
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import ViTModel
from data_loader import get_dataloaders
from model import ViTClassifier


with open('Human emotion Detection/config.json') as f:
    config = json.load(f)


 


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Use all available CPU threads for better throughput on CPU-only systems
    if device.type == "cpu":
        try:
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        except Exception:
            pass
    print(f"Using device: {device}")
    train_loader, val_loader, class_names = get_dataloaders()

    model = ViTClassifier(
        num_classes=config["NUM_CLASSES"],
        freeze_backbone=config.get("FREEZE_BACKBONE", True),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=config["N_EPOCHS"], eta_min=1e-6)

    best_val_acc = 0.0
    save_path = Path('Human emotion Detection/best_model.pt')

    for epoch in range(1, config["N_EPOCHS"] + 1):
        model.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        start_time = time.time()

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_acc += accuracy_from_logits(logits.detach(), labels)

        scheduler.step()
        epoch_loss /= len(train_loader)
        epoch_acc /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()
                val_acc += accuracy_from_logits(logits, labels)

        val_loss /= len(val_loader)
        val_acc /= len(val_loader)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch:02d}/{config['N_EPOCHS']} | "
              f"train_loss={epoch_loss:.4f} train_acc={epoch_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
              f"{elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"Saved new best model to {save_path} (val_acc={best_val_acc:.4f})")

    print(f"Training complete. Best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    train()
