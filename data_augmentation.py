import json
from torchvision import transforms

with open('Human emotion Detection/config.json') as f:
    config = json.load(f)


def build_train_transform():
    return transforms.Compose([
        transforms.Resize((config["IM_SIZE"], config["IM_SIZE"])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def build_val_transform():
    return transforms.Compose([
        transforms.Resize((config["IM_SIZE"], config["IM_SIZE"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

