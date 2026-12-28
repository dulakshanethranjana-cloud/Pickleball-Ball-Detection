"""Small dependency-free Unscented Kalman Filter (numpy only).

Implements the standard scaled unscented transform:
  lambda = alpha^2 (n + kappa) - n
  Wm[0]  = lambda / (n + lambda),  Wc[0] = Wm[0] + 1 - alpha^2 + beta
  Wm[i]  = Wc[i] = 1 / (2 (n + lambda))  for i = 1..2n

Nonlinear process/measurement functions are vectorised over the (2n+1, n)
sigma-point matrix, so the same class serves the 2D per-camera tracker and
the 3D world-frame trajectory filter.
"""
from __future__ import annotations

import numpy as np


def _safe_cholesky(M: np.ndarray) -> np.ndarray:
    M = 0.5 * (M + M.T)
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        scale = float(np.trace(M)) / max(len(M), 1)
        jitter = max(scale, 1.0) * 1e-9
        for _ in range(8):
            try:
                return np.linalg.cholesky(M + np.eye(len(M)) * jitter)
            except np.linalg.LinAlgError:
                jitter *= 10.0
        # Last resort: eigenvalue clipping.
        w, v = np.linalg.eigh(M)
        w = np.clip(w, 1e-9, None)
        return np.linalg.cholesky((v * w) @ v.T + np.eye(len(M)) * 1e-9)


class UnscentedKalmanFilter:
    def __init__(self, dim_x: int, dim_z: int, fx, hx, *,
                 alpha: float = 0.1, beta: float = 2.0, kappa: float = 0.0) -> None:
        self.n = int(dim_x)
        self.m = int(dim_z)
        self.fx = fx
        self.hx = hx
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(kappa)
        lam = self.alpha ** 2 * (self.n + self.kappa) - self.n
        self.gamma = float(np.sqrt(self.n + lam))
        wm = np.full(2 * self.n + 1, 1.0 / (2.0 * (self.n + lam)))
        wc = wm.copy()
        wm[0] = lam / (self.n + lam)
        wc[0] = lam / (self.n + lam) + 1.0 - self.alpha ** 2 + self.beta
        self.wm = wm
        self.wc = wc
        self.x = np.zeros(self.n)
        self.P = np.eye(self.n)
        self.y = np.zeros(self.m)      # last measurement innovation
        self.S = np.eye(self.m)        # last innovation covariance

    def sigma_points(self, x: np.ndarray | None = None, P: np.ndarray | None = None) -> np.ndarray:
        x = self.x if x is None else x
        P = self.P if P is None else P
        L = _safe_cholesky(P)
        scaled = self.gamma * L.T  # rows are sqrt(n+lam) * columns of L
        return np.vstack([x, x + scaled, x - scaled])

    def predict(self, dt: float, Q: np.ndarray | None = None, **fx_kwargs) -> np.ndarray:
        X = self.sigma_points()
        Xp = self.fx(X, dt, **fx_kwargs)
        x = self.wm @ Xp
        diff = Xp - x
        P = (diff.T * self.wc) @ diff
        if Q is not None:
            P = P + Q
        self.P = 0.5 * (P + P.T)
        self.x = x
        return self.x.copy()

    def predict_measurement(self, R: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        X = self.sigma_points()
        Z = self.hx(X)
        z_mean = self.wm @ Z
        dz = Z - z_mean
        S = (dz.T * self.wc) @ dz
        if R is not None:
            S = S + R
        return z_mean, S

    def update(self, z: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64).reshape(self.m)
        X = self.sigma_points()
        Z = self.hx(X)
        z_mean = self.wm @ Z
        dz = Z - z_mean
        dx = X - self.x
        S = (dz.T * self.wc) @ dz
        if R is not None:
            S = S + R
        S = 0.5 * (S + S.T)
        Pxz = (dx.T * self.wc) @ dz
        K = np.linalg.solve(S, Pxz.T).T
        self.y = z - z_mean
        self.S = S
        self.x = self.x + K @ self.y
        P = self.P - K @ S @ K.T
        self.P = 0.5 * (P + P.T)
        return self.x.copy()

    def squared_mahalanobis(self, z: np.ndarray, R: np.ndarray | None = None) -> float:
        z = np.asarray(z, dtype=np.float64).reshape(self.m)
        z_mean, S = self.predict_measurement(R)
        y = z - z_mean
        try:
            d2 = float(y @ np.linalg.solve(S, y))
        except np.linalg.LinAlgError:
            d2 = float("inf")
        return d2
