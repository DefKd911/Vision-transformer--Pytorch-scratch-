import json
from pathlib import Path
import torch
import torch.nn as nn
from transformers import ViTModel


with open('Human emotion Detection/config.json') as f:
    config = json.load(f)


class ViTClassifier(nn.Module):
    def __init__(self, num_classes: int, freeze_backbone: bool = False):
        super().__init__()
        local_model_dir = Path('hf_cache/models/google/vit-base-patch16-224')
        if local_model_dir.exists():
            self.vit = ViTModel.from_pretrained(str(local_model_dir))
        else:
            self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224")

        
        try:
            num_layers = int(config.get("VIT_NUM_LAYERS", 0))
        except Exception:
            num_layers = 0
        if num_layers and num_layers > 0:
            try:
                self.vit.encoder.layer = nn.ModuleList(list(self.vit.encoder.layer)[:num_layers])
            except Exception:
                pass

        self.classifier = nn.Linear(self.vit.config.hidden_size, num_classes)
        self.freeze_backbone = freeze_backbone

        if self.freeze_backbone:
            for param in self.vit.parameters():
                param.requires_grad = False
            self.vit.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                outputs = self.vit(x)
        else:
            outputs = self.vit(x)
        cls_token = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_token)


__all__ = ["ViTClassifier"]
