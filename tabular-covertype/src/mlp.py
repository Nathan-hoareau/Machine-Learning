"""Small fully-connected network (PyTorch) with a scikit-learn-like interface.

Inputs are standardised inside the estimator (mean / std computed on the training set).
Training: AdamW (plain Adam when weight_decay=0) + cross-entropy, mini-batches; after each epoch the validation accuracy is
measured and the weights of the best epoch are kept (early stopping on validation).
"""

import copy

import numpy as np
import torch
from torch import nn


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MLPClassifier:
    def __init__(self, hidden=(256, 256), epochs=30, lr=1e-3, batch_size=1024, weight_decay=0.0,
                 standardize=True, seed=0):
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.standardize = standardize  # False: raw inputs (to measure the effect of preprocessing)
        self.seed = seed
        self.device = default_device()
        self.history: list[float] = []

    def _build(self, n_in: int, n_out: int) -> nn.Sequential:
        layers, width = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, n_out))
        return nn.Sequential(*layers)

    def _tensor(self, X: np.ndarray) -> torch.Tensor:
        return torch.as_tensor((X - self.mean_) / self.std_, dtype=torch.float32, device=self.device)

    def fit(self, X, y, X_val, y_val):
        torch.manual_seed(self.seed)
        if self.standardize:
            self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0) + 1e-6
        else:
            self.mean_, self.std_ = np.zeros(X.shape[1], np.float32), np.ones(X.shape[1], np.float32)
        self.n_classes_ = int(y.max()) + 1
        self.model_ = self._build(X.shape[1], self.n_classes_).to(self.device)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.CrossEntropyLoss()
        Xt = self._tensor(X)
        yt = torch.as_tensor(y, device=self.device)
        best_acc, best_state = -1.0, None
        for _ in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(len(Xt), device=self.device)
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i : i + self.batch_size]
                opt.zero_grad()
                loss_fn(self.model_(Xt[idx]), yt[idx]).backward()
                opt.step()
            sched.step()
            acc = float((self.predict(X_val) == y_val).mean())
            self.history.append(acc)
            if acc > best_acc:
                best_acc, best_state = acc, copy.deepcopy(self.model_.state_dict())
        self.model_.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, X):
        self.model_.eval()
        Xt = self._tensor(X)
        out = [self.model_(Xt[i : i + 65536]).argmax(1) for i in range(0, len(Xt), 65536)]
        return torch.cat(out).cpu().numpy()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model_.parameters())
