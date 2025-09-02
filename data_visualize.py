import json
import matplotlib.pyplot as plt
import torch
from data_loader import get_dataloaders

with open('Human emotion Detection/config.json') as f:
    config = json.load(f)


def unnormalize(tensor: torch.Tensor):
    mean = torch.tensor([0.5, 0.5, 0.5])[:, None, None]
    std = torch.tensor([0.5, 0.5, 0.5])[:, None, None]
    return tensor.cpu() * std + mean


def show_grid(images, labels, class_names, max_items: int = 16):
    plt.figure(figsize=(12, 12))
    for i in range(min(max_items, images.size(0))):
        ax = plt.subplot(4, 4, i + 1)
        img = unnormalize(images[i]).permute(1, 2, 0).numpy()
        plt.imshow(img)
        plt.title(class_names[labels[i].item()])
        plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    train_loader, _, class_names = get_dataloaders()
    images, labels = next(iter(train_loader))
    show_grid(images, labels, class_names)