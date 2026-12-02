"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from dataset import task_targets


class ColumnMoments:
    """Mergeable population moments, using centered sums for small-unit labels."""

    def __init__(self, width, device):
        self.count = torch.zeros(width, dtype=torch.int64, device=device)
        self.mean = torch.zeros(width, dtype=torch.float64, device=device)
        self.m2 = torch.zeros_like(self.mean)

    def update(self, values, mask):
        if values.size(0) == 0:
            return
        values = values.double()
        count = mask.sum(dim=0)
        first_valid = mask.long().argmax(dim=0, keepdim=True)
        anchor = torch.where(mask, values, 0).gather(0, first_valid).squeeze(0)
        offsets = torch.where(mask, values - anchor, 0)
        mean_offset = offsets.sum(dim=0) / count.clamp_min(1)
        centered = torch.where(mask, offsets - mean_offset, 0)
        self.combine(count, anchor + mean_offset, centered.square().sum(dim=0))

    def combine(self, count, mean, m2):
        total = self.count + count
        delta = mean - self.mean
        right_weight = count / total.clamp_min(1).double()
        self.m2 += m2 + delta.square() * self.count * right_weight
        self.mean += delta * right_weight
        self.count = total


class TargetScaler:
    def __init__(self, stats):
        self.stats = stats

    @classmethod
    def fit(cls, dataset, targets):
        stats = {}
        for task, spec in targets.items():
            columns = spec[3]
            moments = ColumnMoments(len(columns), "cpu")
            for graph in dataset:
                values, mask = task_targets(graph, spec)
                moments.update(values, mask)
            missing = [name for name, count in zip(columns, moments.count.tolist()) if count == 0]
            if missing:
                raise ValueError(f"Train split has no valid targets for {task}: {', '.join(missing)}")
            scale = (moments.m2 / moments.count).sqrt()
            constant_scale = torch.where(moments.mean != 0, moments.mean.abs(), 1.0)
            scale = torch.where(scale > 0, scale, constant_scale)
            stats[task] = (moments.mean, scale)
        return cls(stats)

    def to(self, device):
        return TargetScaler({
            task: (mean.to(device), scale.to(device))
            for task, (mean, scale) in self.stats.items()
        })

    def target(self, task, values, mask):
        mean, scale = self.stats[task]
        return (torch.where(mask, values, mean) - mean) / scale


def point_loss(error, kind):
    if kind == "mse":
        return error.square()
    absolute = error.abs()
    if kind == "mae":
        return absolute
    quadratic = absolute.clamp(max=1.0)
    return 0.5 * quadratic.square() + absolute - quadratic


def loss_for_batch(graph, predictions, specs, scaler, kind):
    task_losses = []
    present = []
    for name, spec in specs.items():
        values, mask = task_targets(graph, spec)
        target = scaler.target(name, values, mask)
        error = torch.where(mask, predictions[name] - target, 0)
        counts = mask.sum(dim=0)
        column_loss = point_loss(error, kind).sum(dim=0) / counts.clamp_min(1)
        observed = counts > 0
        task_losses.append(column_loss.sum() / observed.sum().clamp_min(1))
        present.append(observed.any())
    return torch.stack(task_losses).sum() / torch.stack(present).sum().clamp_min(1)
