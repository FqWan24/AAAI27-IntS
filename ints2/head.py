"""Shared and task-specific regularized CCA on random Fourier features."""

import math
from collections.abc import Iterable

import torch
from torch import Tensor
from torch.nn import functional as F


class RidgeCCA:
    """Accumulate paired mini-batch statistics and fit a pair of CCA projections."""

    def __init__(self, dim: int, gamma: float, eta: float, device: torch.device):
        self.gamma = gamma
        self.eta = eta
        self.n = 0
        self.mean_x = torch.zeros(dim, device=device)
        self.mean_y = torch.zeros(dim, device=device)
        self.xx = torch.zeros(dim, dim, device=device)
        self.yy = torch.zeros_like(self.xx)
        self.xy = torch.zeros_like(self.xx)

    def update(self, x: Tensor, y: Tensor) -> None:
        # Center within each mini-batch, as in the training implementation.
        mx, my = x.mean(0), y.mean(0)
        xc, yc = x - mx, y - my
        self.xx += xc.T @ xc
        self.yy += yc.T @ yc
        self.xy += xc.T @ yc

        size = len(x)
        self.mean_x = (self.mean_x * self.n + mx * size) / (self.n + size)
        self.mean_y = (self.mean_y * self.n + my * size) / (self.n + size)
        self.n += size

    def _whiten(self, cov: Tensor) -> Tensor:
        dim = cov.shape[0]
        ridge = self.gamma * (cov.trace() / dim)
        cov = cov + ridge * torch.eye(dim, device=cov.device, dtype=cov.dtype)
        values, vectors = torch.linalg.eigh(0.5 * (cov + cov.T))
        return vectors @ torch.diag(values.clamp_min(1e-5).rsqrt()) @ vectors.T

    def fit(self) -> None:
        if self.n < 2:
            raise ValueError("CCA requires at least two paired examples.")
        dof = self.n - 1
        wx = self._whiten(self.xx / dof)
        wy = self._whiten(self.yy / dof)
        u, rho, vh = torch.linalg.svd(wx @ (self.xy / dof) @ wy, full_matrices=False)

        # Retain the smallest number of directions reaching the energy threshold.
        energy = rho.square()
        cumulative = energy.cumsum(0) / (energy.sum() + 1e-12)
        rank = len(rho)
        if self.eta < 1:
            rank = min(rank, int((cumulative < self.eta).sum().item()) + 1)
        self.image_proj = (wx @ u[:, :rank]).contiguous()
        self.text_proj = (wy @ vh.T[:, :rank]).contiguous()
        self.rho = rho[:rank].contiguous()

    def encode_text(self, y: Tensor) -> Tensor:
        return F.normalize(((y - self.mean_y) @ self.text_proj) * self.rho, dim=1)

    def encode_image(self, x: Tensor) -> Tensor:
        return F.normalize(((x - self.mean_x) @ self.image_proj) * self.rho, dim=1)

    def freeze(self) -> None:
        # Each completed task only needs its image projection and cached text.
        self.xx = self.yy = self.xy = None
        self.text_proj = self.mean_y = None


def standardize(scores: Tensor) -> Tensor:
    """Standardize each example across the relevant classes."""
    return (scores - scores.mean(1, keepdim=True)) / (scores.std(1, keepdim=True) + 1e-6)


class IntS2:
    """Fit tasks sequentially and classify over all classes seen so far.

    Classes must be contiguous in arrival order. Each task adds at least two
    classes so that the task-specific sample standard deviation is defined.
    """

    MODES = ("full", "shared_only", "task_only", "no_pq")

    def __init__(
        self,
        input_dim: int = 512,
        rff_dim: int = 6144,
        gamma: float = 0.01,
        eta: float = 0.99,
        sigma: float = 1.0,
        rff_seed: int = 0,
        device: str | torch.device = "cpu",
    ):
        if (
            input_dim < 1
            or rff_dim < 1
            or not 0 < sigma < math.inf
            or not 0 < gamma < math.inf
            or not 0 < eta <= 1
        ):
            raise ValueError("Dimensions, sigma and gamma must be positive and eta in (0, 1].")
        self.device = torch.device(device)
        gen = torch.Generator(device=self.device).manual_seed(rff_seed)
        self.weight = torch.randn(input_dim, rff_dim, generator=gen, device=self.device) / sigma
        self.bias = 2 * math.pi * torch.rand(rff_dim, generator=gen, device=self.device)
        self.scale = math.sqrt(2.0 / rff_dim)
        self.shared = RidgeCCA(rff_dim, gamma, eta, self.device)
        self.tasks: list[tuple[slice, RidgeCCA, Tensor]] = []
        self.seen = 0

    def _map(self, features: Tensor) -> Tensor:
        return self.scale * torch.cos(features.to(self.weight) @ self.weight + self.bias)

    @torch.no_grad()
    def fit_task(self, batches: Iterable[tuple[Tensor, Tensor]], prototypes: Tensor) -> None:
        """Fit on normalized image features and their labels for the new task.

        prototypes has one normalized text embedding per seen class, including
        the new ones. Labels index those rows in the global class order.
        """
        start, end = self.seen, len(prototypes)
        if end - start < 2:
            raise ValueError("Each task must introduce at least two new classes.")
        if prototypes.ndim != 2 or prototypes.shape[1] != self.weight.shape[0]:
            raise ValueError("Expected a [seen classes, input_dim] prototype matrix.")
        current = RidgeCCA(len(self.bias), self.shared.gamma, self.shared.eta, self.device)
        prototypes = prototypes.to(self.weight)
        for features, labels in batches:
            if features.ndim != 2 or features.shape[1] != self.weight.shape[0]:
                raise ValueError("Expected [batch, input_dim] image features.")
            if labels.shape != (len(features),) or labels.dtype not in (torch.int32, torch.int64):
                raise ValueError("Provide one integer class index per image.")
            if not len(features) or ((labels < start) | (labels >= end)).any():
                raise ValueError(f"Expected a nonempty batch with labels in [{start}, {end}).")
            x = self._map(features)
            y = self._map(prototypes[labels.to(self.device)])
            self.shared.update(x, y)
            current.update(x, y)

        current.fit()
        columns = slice(start, end)
        task_text = current.encode_text(self._map(F.normalize(prototypes[columns], dim=1)))
        current.freeze()
        self.tasks.append((columns, current, task_text))
        self.shared.fit()
        self.shared_text = self.shared.encode_text(self._map(F.normalize(prototypes, dim=1)))
        self.seen = end

    @torch.no_grad()
    def scores(self, features: Tensor, mode: str = "full") -> Tensor:
        """Return a [batch, seen classes] score matrix without using test task IDs."""
        if not self.tasks:
            raise RuntimeError("Call fit_task before computing scores.")
        if mode not in self.MODES:
            raise ValueError(f"Unknown mode {mode!r}. Expected one of {self.MODES}.")
        x = self._map(F.normalize(features.to(self.weight), dim=1))
        shared = standardize(self.shared.encode_image(x) @ self.shared_text.T)
        if mode == "shared_only":
            return shared

        if mode == "full":
            # Log-mean-exp compensates for differences in task size.
            affinity = [
                shared[:, cols].logsumexp(1) - math.log(cols.stop - cols.start)
                for cols, _, _ in self.tasks
            ]
            weights = torch.stack(affinity, dim=1).softmax(dim=1)

        result = shared.clone()
        for k, (cols, task, text) in enumerate(self.tasks):
            specific = standardize(task.encode_image(x) @ text.T)
            if mode == "task_only":
                result[:, cols] = specific
            elif mode == "no_pq":
                result[:, cols] += specific
            else:
                result[:, cols] += weights[:, k : k + 1] * specific
        return result
