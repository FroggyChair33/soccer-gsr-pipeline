"""Trains the ResNet-18 keypoint-heatmap model on 2fps-subsampled train frames."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gsr.calibration.dataset import PitchKeypointDataset
from gsr.calibration.heatmap_model import KeypointHeatmapModel


def focal_heatmap_loss(
    pred: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0,
) -> torch.Tensor:
    """CornerNet/CenterNet-style penalty-reduced focal loss (Law & Deng, 2018).

    Replaces a plain masked MSE that excluded invisible keypoints from the loss
    entirely -- which gave the model zero gradient signal against confidently
    predicting a keypoint that isn't actually in frame (the measured root cause
    of a 56% "phantom keypoint" rate corrupting homography fits downstream).
    `target` is already all-zero for an invisible keypoint (see
    heatmap_targets.py), so no separate mask is needed: every pixel away from
    the one true peak (target == 1) is treated as negative, weighted by
    pred**alpha so a prediction that's already near zero costs almost nothing,
    while a confident wrong one is penalized heavily -- exactly the asymmetry
    that stops phantoms without collapsing the model into predicting nothing
    everywhere (see the sigma=3 comment in dataset.py for why that collapse is
    a real risk here, not a hypothetical one).
    """
    pred = pred.clamp(min=1e-4, max=1 - 1e-4)
    pos_mask = (target == 1).float()
    neg_mask = 1.0 - pos_mask

    pos_loss = pos_mask * (1 - pred).pow(alpha) * pred.log()
    neg_loss = neg_mask * (1 - target).pow(beta) * pred.pow(alpha) * (1 - pred).log()

    num_pos = pos_mask.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def train(
    sequence_dirs: list[str], epochs: int, batch_size: int, lr: float, device: str, checkpoint_path: str,
    resume_from: str | None = None,
):
    dataset = PitchKeypointDataset(sequence_dirs, sample_fps=2.0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    model = KeypointHeatmapModel(pretrained=True).to(device)
    if resume_from is not None:
        # loss was still dropping steadily at epoch 40 with no sign of plateau --
        # continuing from those weights is cheaper than retraining from scratch
        # for more total epochs.
        model.load_state_dict(torch.load(resume_from, map_location=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, targets, _masks in loader:
            images, targets = images.to(device), targets.to(device)
            preds = model(images)
            loss = focal_heatmap_loss(preds, targets)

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
    parser.add_argument("--resume-from", default=None, help="checkpoint to continue training from")
    args = parser.parse_args()
    train(args.sequences, args.epochs, args.batch_size, args.lr, args.device, args.checkpoint, args.resume_from)
