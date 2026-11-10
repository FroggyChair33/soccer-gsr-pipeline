"""Trains the ResNet-18 keypoint-heatmap model on 2fps-subsampled train frames."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gsr.calibration.dataset import PitchKeypointDataset
from gsr.calibration.heatmap_model import KeypointHeatmapModel


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """mask (B, K): 0 for keypoints absent from that frame's GT, so a channel
    the model can't possibly learn anything about for that sample doesn't
    pull its weights toward "predict nothing here" -- see heatmap_targets.py."""
    per_channel = ((pred - target) ** 2).mean(dim=(2, 3))  # (B, K)
    masked = per_channel * mask
    denom = mask.sum().clamp(min=1.0)
    return masked.sum() / denom


def train(sequence_dirs: list[str], epochs: int, batch_size: int, lr: float, device: str, checkpoint_path: str):
    dataset = PitchKeypointDataset(sequence_dirs, sample_fps=2.0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    model = KeypointHeatmapModel(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, targets, masks in loader:
            images, targets, masks = images.to(device), targets.to(device), masks.to(device)
            preds = model(images)
            loss = masked_mse_loss(preds, targets, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)

        print(f"epoch {epoch + 1}/{epochs}  mean loss {total_loss / len(dataset):.5f}")

    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", nargs="+", required=True, help="training sequence directories")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", default="outputs/calibration/keypoint_model.pt")
    args = parser.parse_args()
    train(args.sequences, args.epochs, args.batch_size, args.lr, args.device, args.checkpoint)
