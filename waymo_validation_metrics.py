import torch


class WaymoValidationMetrics:
    """Accumulate trajectory-level accuracy and finite differences on mean paths."""

    dt = 0.1  # Waymo Motion states are in meters and sampled at 10 Hz.

    def __init__(self):
        self.agents_with_valid_future = 0
        self.acceleration_windows = 0
        self.jerk_windows = 0
        self.min_ade_sum = 0.0
        self.min_fde_sum = 0.0
        self.acceleration_sum = 0.0
        self.jerk_sum = 0.0

    def update(self, position, pi, target, valid):
        """Update for positions [N,K,T,2], final mode weights [N,K] and mask [N,T]."""
        distances = torch.linalg.vector_norm(position - target[:, None], dim=-1)
        valid_count = valid.sum(dim=1)
        has_future = valid_count > 0
        ade = distances.masked_fill(~valid[:, None], 0).sum(dim=-1)
        ade = ade / valid_count.clamp_min(1)[:, None]
        last = torch.arange(valid.shape[1], device=valid.device).masked_fill(~valid, -1)
        last = last.amax(dim=1).clamp_min(0)
        fde = distances.gather(2, last[:, None, None].expand(-1, position.shape[1], 1))
        self.agents_with_valid_future += has_future.sum().item()
        self.min_ade_sum += ade.amin(dim=1)[has_future].sum(dtype=torch.float64).item()
        self.min_fde_sum += fde.squeeze(2).amin(dim=1)[has_future].sum(dtype=torch.float64).item()

        for order in (2, 3):
            if position.shape[2] <= order:
                continue
            valid_window = valid.unfold(1, order + 1, 1).all(dim=-1)
            differences = torch.diff(position, n=order, dim=2)
            magnitude = torch.linalg.vector_norm(differences, dim=-1) / self.dt**order
            mode_weighted = (magnitude * pi[:, :, None]).sum(dim=1)
            count = valid_window.sum().item()
            value = mode_weighted[valid_window].sum(dtype=torch.float64).item()
            if order == 2:
                self.acceleration_windows += count
                self.acceleration_sum += value
            else:
                self.jerk_windows += count
                self.jerk_sum += value

    def result(self):
        counts = {
            'agents_with_valid_future': self.agents_with_valid_future,
            'acceleration_windows': self.acceleration_windows,
            'jerk_windows': self.jerk_windows,
        }
        metrics = {
            'native_min_ade_m': self.min_ade_sum / self.agents_with_valid_future
            if self.agents_with_valid_future else None,
            'native_min_fde_m': self.min_fde_sum / self.agents_with_valid_future
            if self.agents_with_valid_future else None,
            'mean_acceleration_m_s2': self.acceleration_sum / self.acceleration_windows
            if self.acceleration_windows else None,
            'mean_jerk_m_s3': self.jerk_sum / self.jerk_windows if self.jerk_windows else None,
        }
        return counts, metrics
