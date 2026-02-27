"""Bandit policies: LinUCB and EpsilonGreedy (SGD). Arm embeddings init from LLM."""

import numpy as np
import torch
from typing import Tuple, Union


class LinUCB:
    """LinUCB with Sherman-Morrison. Optionally warm-starts theta from LLM word embeddings."""

    def __init__(self, n_arms: int, context_dim: int, alpha: float = 1.0,
                 arm_embeddings: list = None, device=None):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.alpha = alpha
        self.device = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.dtype = torch.float32
        self.A_inv = [torch.eye(context_dim, dtype=self.dtype, device=self.device) for _ in range(n_arms)]
        self.arm_counts = np.zeros(n_arms, dtype=np.int64)

        # With A_inv=I, theta = A_inv @ b = b, so initialising b to the
        # word embedding makes the initial exploitation term h·w = LLM logit.
        if arm_embeddings is not None:
            self.b = [torch.as_tensor(arm_embeddings[a], dtype=self.dtype,
                                      device=self.device).ravel()
                       for a in range(n_arms)]
        else:
            self.b = [torch.zeros(context_dim, dtype=self.dtype, device=self.device)
                       for _ in range(n_arms)]

    def _t(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(device=self.device, dtype=self.dtype)
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def select_arm(self, context: np.ndarray, valid_arms: list = None) -> Tuple[int, np.ndarray]:
        ctx = self._t(context).ravel()
        ucb = torch.full((self.n_arms,), float("-inf"), dtype=self.dtype, device=self.device)
        arms_to_check = valid_arms if valid_arms is not None else range(self.n_arms)
        for a in arms_to_check:
            theta = self.A_inv[a] @ self.b[a]
            k = self.A_inv[a] @ ctx
            ucb[a] = (ctx @ theta).item() + self.alpha * (ctx @ k).clamp(min=0.0).sqrt().item()
        return int(ucb.argmax().item()), ucb.cpu().numpy()

    def update(self, arm: int, context: np.ndarray, reward: float):
        ctx = self._t(context).ravel()
        k = self.A_inv[arm] @ ctx
        denom = 1.0 + (ctx @ k).item()
        self.A_inv[arm] = self.A_inv[arm] - torch.outer(k, k) / denom
        self.b[arm] = self.b[arm] + reward * ctx
        self.arm_counts[arm] += 1


class EpsilonGreedy:
    """Epsilon-greedy with SGD. w_a init from arm embeddings (LLM word emb), score = context @ w_a."""

    def __init__(self, n_arms: int, context_dim: int, arm_embeddings: list, epsilon: float = 0.1, lr: float = 0.01, device=None):
        self.n_arms = n_arms
        self.context_dim = context_dim
        self.epsilon = epsilon
        self.lr = lr
        self.device = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.dtype = torch.float32
        self.arm_counts = np.zeros(n_arms, dtype=np.int64)

        # Init w_a from arm embeddings; project to context_dim if needed
        emb_dim = arm_embeddings[0].shape[0]
        if emb_dim == context_dim:
            self.W = torch.tensor(np.stack(arm_embeddings), dtype=self.dtype, device=self.device)
        else:
            proj = np.random.RandomState(42).randn(emb_dim, context_dim).astype(np.float32) / np.sqrt(context_dim)
            self.W = torch.tensor(np.stack([e @ proj for e in arm_embeddings]), dtype=self.dtype, device=self.device)

    def _t(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(device=self.device, dtype=self.dtype)
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def select_arm(self, context: np.ndarray, valid_arms: list = None) -> Tuple[int, np.ndarray]:
        ctx = self._t(context).ravel()
        all_scores = (self.W @ ctx).detach().cpu().numpy()
        if valid_arms is not None:
            mask = np.full(self.n_arms, float("-inf"))
            for a in valid_arms:
                mask[a] = 0.0
        else:
            mask = np.zeros(self.n_arms)
        if np.random.rand() < self.epsilon:
            pool = valid_arms if valid_arms is not None else list(range(self.n_arms))
            arm = int(pool[np.random.randint(len(pool))])
        else:
            masked_scores = all_scores + mask
            arm = int(np.argmax(masked_scores))
        return arm, all_scores

    def update(self, arm: int, context: np.ndarray, reward: float):
        ctx = self._t(context).ravel()
        pred = (self.W[arm] @ ctx).item()
        delta = reward - pred
        self.W[arm] = self.W[arm] + self.lr * delta * ctx
        self.arm_counts[arm] += 1
