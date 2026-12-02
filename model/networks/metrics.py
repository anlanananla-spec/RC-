"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import math


import torch


from loss import ColumnMoments, point_loss


def finite_average(values):
    valid = [v for v in values if math.isfinite(v)]
    return sum(valid) / len(valid) if valid else float("nan")


class TaskMetrics:
    def __init__(self, width, device):
        self.labels = ColumnMoments(width, device)
        self.absolute = torch.zeros_like(self.labels.mean)
        self.squared = torch.zeros_like(self.labels.mean)
        self.loss = torch.zeros_like(self.labels.mean)

    def update(self, predictions, targets, mask, kind):
        self.labels.update(targets, mask)
        error = torch.where(mask, predictions.double() - targets, 0)
        self.absolute += error.abs().sum(dim=0)
        self.squared += error.square().sum(dim=0)
        self.loss += point_loss(error, kind).sum(dim=0)

    def merge(self, other):
        self.labels.combine(other.labels.count, other.labels.mean, other.labels.m2)
        self.absolute += other.absolute
        self.squared += other.squared
        self.loss += other.loss

    def summarize(self, scale):
        counts = self.labels.count
        denom = counts.clamp_min(1)
        valid = counts > 0
        r2_defined = (counts > 1) & (self.labels.m2 > 0)
        mse = self.squared / denom
        mae = self.absolute / denom
        r2 = torch.where(r2_defined, 1 - self.squared / self.labels.m2, float("nan"))
        normalized_loss = torch.where(valid, self.loss / denom, float("nan"))
        normalized_mae = torch.where(valid, mae, float("nan"))
        normalized_mse = torch.where(valid, mse, float("nan"))
        rows = {
            "n": counts.tolist(),
            "loss": normalized_loss.tolist(),
            "mae": normalized_mae.tolist(),
            "mse": normalized_mse.tolist(),
            "rmse": normalized_mse.sqrt().tolist(),
            "r2": r2.tolist(),
        }
        normalized = {key: finite_average(values) for key, values in rows.items() if key != "n"}
        physical = {
            "n": rows["n"],
            "mae": (normalized_mae * scale).tolist(),
            "mse": (normalized_mse * scale.square()).tolist(),
            "rmse": (normalized_mse.sqrt() * scale).tolist(),
            "r2": rows["r2"],
        }
        return normalized, physical
