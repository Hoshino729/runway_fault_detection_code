"""Re-implementations of published one-class / anomaly-detection models used as comparators.
All models expose fit(X) and score(X) (higher = more anomalous). Implementations follow the
original papers; sizes are reduced to suit few-shot personal references (tens of strides).

  ECOD   Li et al., IEEE TKDE 2022             COPOD  Li et al., ICDM 2020
  LSTM-AE  Malhotra et al., ICML-W 2016          Deep SVDD  Ruff et al., ICML 2018
  USAD   Audibert et al., KDD 2020             TranAD  Tuli et al., VLDB 2022
  Anomaly Transformer  Xu et al., ICLR 2022    TimesNet  Wu et al., ICLR 2023
  MPED-RNN  Morais et al., CVPR 2019 (single local branch)
  ST-GCN AE  backbone of GEPC, Markovitz et al., CVPR 2020
  STG-NF  Hirschorn & Avidan, ICCV 2023 (K=8 affine flow steps, ST-GCN coupling, uniform graph)
  AE+GMM  Liao, Vakanski & Xian, IEEE TNSRE 2020 (performance metric = GMM log-likelihood)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit
from scipy.stats import skew
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.mixture import GaussianMixture

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================== classical (vector input)
class _Std:
    def _fit_std(self, X):
        self.mu = np.median(X, 0)
        self.sd = 1.4826 * np.median(np.abs(X - self.mu), 0) + 0.25 * X.std(0) + 1e-9

    def _z(self, X):
        return (X - self.mu) / self.sd


class IForest(_Std):
    def fit(self, X):
        self._fit_std(X); self.m = IsolationForest(n_estimators=300, random_state=0).fit(self._z(X)); return self

    def score(self, X):
        return -self.m.score_samples(self._z(X))


class OCSVM(_Std):
    def fit(self, X):
        self._fit_std(X); self.m = OneClassSVM(nu=0.1, gamma="scale").fit(self._z(X)); return self

    def score(self, X):
        return -self.m.score_samples(self._z(X))


class LOF(_Std):
    def fit(self, X):
        self._fit_std(X)
        self.m = LocalOutlierFactor(n_neighbors=min(10, len(X) - 1), novelty=True).fit(self._z(X)); return self

    def score(self, X):
        return -self.m.score_samples(self._z(X))


class KNN(_Std):
    def fit(self, X):
        self._fit_std(X); self.m = NearestNeighbors(n_neighbors=1).fit(self._z(X)); return self

    def score(self, X):
        return self.m.kneighbors(self._z(X))[0][:, 0]


def _ecdf_tails(train, X):
    n = len(train)
    s = np.sort(train, 0)
    left = np.stack([(np.searchsorted(s[:, j], X[:, j], side="right") + 1) / (n + 2) for j in range(X.shape[1])], 1)
    right = np.stack([(n - np.searchsorted(s[:, j], X[:, j], side="left") + 1) / (n + 2) for j in range(X.shape[1])], 1)
    return left, right


class ECOD:
    """Empirical-CDF-based outlier detection: tail probabilities per dimension, skewness-corrected."""
    def fit(self, X):
        self.X = X.copy(); self.sk = np.sign(skew(X, axis=0)); return self

    def score(self, X):
        l, r = _ecdf_tails(self.X, X)
        ol, orr = -np.log(l), -np.log(r)
        oa = np.where(self.sk < 0, ol, orr)
        return np.max(np.stack([ol.sum(1), orr.sum(1), oa.sum(1)]), 0)


class COPOD(ECOD):
    """Copula-based outlier detection: empirical copula tail probabilities (left, right, skew-corrected)."""
    def score(self, X):
        l, r = _ecdf_tails(self.X, X)
        u_l, u_r = -np.log(l), -np.log(r)
        u_s = np.where(self.sk < 0, u_l, u_r)
        return np.maximum(u_s.sum(1), (u_l.sum(1) + u_r.sum(1)) / 2)


# =============================================================== distance-based (sequence list input)
@njit(cache=True)
def _dtw1(a, b):
    n, m, K = a.shape[0], b.shape[0], a.shape[1]
    D = np.full((n + 1, m + 1), np.inf)
    L = np.zeros((n + 1, m + 1))
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0.0
            for k in range(K):
                d = a[i - 1, k] - b[j - 1, k]
                c += d * d
            c = np.sqrt(c)
            best, bl = D[i - 1, j - 1], L[i - 1, j - 1]
            if D[i - 1, j] < best:
                best, bl = D[i - 1, j], L[i - 1, j]
            if D[i, j - 1] < best:
                best, bl = D[i, j - 1], L[i, j - 1]
            D[i, j] = c + best
            L[i, j] = bl + 1
    return D[n, m] / L[n, m]


@njit(cache=True)
def _softdtw(a, b, gamma):
    n, m, K = a.shape[0], b.shape[0], a.shape[1]
    R = np.full((n + 1, m + 1), np.inf)
    R[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0.0
            for k in range(K):
                d = a[i - 1, k] - b[j - 1, k]
                c += d * d
            r0, r1, r2 = -R[i - 1, j - 1] / gamma, -R[i - 1, j] / gamma, -R[i, j - 1] / gamma
            rmax = max(r0, max(r1, r2))
            s = np.exp(r0 - rmax) + np.exp(r1 - rmax) + np.exp(r2 - rmax)
            R[i, j] = c - gamma * (np.log(s) + rmax)
    return R[n, m]


def _deriv(s):
    """Keogh & Pazzani derivative estimate."""
    d = np.zeros_like(s)
    d[1:-1] = ((s[1:-1] - s[:-2]) + (s[2:] - s[:-2]) / 2) / 2
    d[0], d[-1] = d[1], d[-2]
    return d


def _shape_desc(s, w=2):
    p = np.pad(s, ((w, w), (0, 0)), mode="edge")
    return np.concatenate([p[i:i + len(s)] for i in range(2 * w + 1)], 1)


def _resample(s, T=32):
    t = np.linspace(0, len(s) - 1, T)
    return np.stack([np.interp(t, np.arange(len(s)), s[:, k]) for k in range(s.shape[1])], 1)


class NNSeq:
    """Nearest-reference sequence distance: kind in {euclid, dtw_d, dtw_i, ddtw, shapedtw, softdtw}."""
    def __init__(self, kind):
        self.kind = kind

    def _prep(self, s):
        if self.kind == "ddtw":
            return np.ascontiguousarray(_deriv(s))
        if self.kind == "shapedtw":
            return np.ascontiguousarray(_shape_desc(s))
        if self.kind == "euclid":
            return _resample(s)
        return np.ascontiguousarray(s)

    def fit(self, seqs):
        self.R = [self._prep(s) for s in seqs]
        if self.kind == "softdtw":
            self.self_r = np.array([_softdtw(r, r, 0.1) for r in self.R])
        return self

    def _d(self, a, b, j):
        if self.kind == "euclid":
            return np.sqrt(((a - b) ** 2).sum(1)).mean()
        if self.kind == "dtw_i":
            return sum(_dtw1(np.ascontiguousarray(a[:, k:k + 1]), np.ascontiguousarray(b[:, k:k + 1]))
                       for k in range(a.shape[1]))
        if self.kind == "softdtw":   # soft-DTW divergence (Blondel et al. 2021)
            return _softdtw(a, b, 0.1) - 0.5 * (self.self_a + self.self_r[j])
        return _dtw1(a, b)

    def score(self, seqs):
        out = []
        for s in seqs:
            a = self._prep(s)
            if self.kind == "softdtw":
                self.self_a = _softdtw(a, a, 0.1)
            out.append(min(self._d(a, b, j) for j, b in enumerate(self.R)))
        return np.array(out)


# =============================================================== deep sequence models (N, C, T)
def _t(x):
    return torch.tensor(x, dtype=torch.float32, device=DEV)


class _DeepBase:
    epochs, lr = 300, 1e-3

    def __init__(self, seed=0):
        self.seed = seed

    def _norm_fit(self, X):
        self.mu = X.mean((0, 2), keepdims=True); self.sd = X.std((0, 2), keepdims=True) + 1e-6

    def _n(self, X):
        return _t((X - self.mu) / self.sd)


class ConvAE(_DeepBase):
    def fit(self, X):
        torch.manual_seed(self.seed); self._norm_fit(X); x = self._n(X); C = X.shape[1]
        self.m = nn.Sequential(nn.Conv1d(C, 32, 5, padding=2), nn.LeakyReLU(0.1), nn.Conv1d(32, 16, 5, 2, 2),
                               nn.LeakyReLU(0.1), nn.Conv1d(16, 8, 5, 2, 2), nn.ConvTranspose1d(8, 16, 4, 2, 1),
                               nn.LeakyReLU(0.1), nn.ConvTranspose1d(16, 32, 4, 2, 1), nn.LeakyReLU(0.1),
                               nn.Conv1d(32, C, 5, padding=2)).to(DEV)
        opt = torch.optim.Adam(self.m.parameters(), self.lr, weight_decay=1e-5)
        for _ in range(self.epochs):
            opt.zero_grad(); l = ((self.m(x) - x) ** 2).mean(); l.backward(); opt.step()
        self.m.eval(); return self

    def score(self, X):
        x = self._n(X)
        with torch.no_grad():
            return ((self.m(x) - x) ** 2).flatten(1).mean(1).cpu().numpy()


class DeepSVDD(_DeepBase):
    def fit(self, X):
        torch.manual_seed(self.seed); self._norm_fit(X); x = self._n(X); C = X.shape[1]
        self.m = nn.Sequential(nn.Conv1d(C, 32, 5, padding=2, bias=False), nn.LeakyReLU(0.1),
                               nn.Conv1d(32, 16, 5, 2, 2, bias=False), nn.LeakyReLU(0.1),
                               nn.Conv1d(16, 8, 5, 2, 2, bias=False), nn.Flatten()).to(DEV)
        with torch.no_grad():
            self.c = self.m(x).mean(0, keepdim=True)
        opt = torch.optim.Adam(self.m.parameters(), self.lr, weight_decay=1e-5)
        for _ in range(self.epochs):
            opt.zero_grad(); l = ((self.m(x) - self.c) ** 2).mean(); l.backward(); opt.step()
        self.m.eval(); return self

    def score(self, X):
        with torch.no_grad():
            return ((self.m(self._n(X)) - self.c) ** 2).mean(1).cpu().numpy()


class LSTMAE(_DeepBase):
    class Net(nn.Module):
        def __init__(self, C, H=32):
            super().__init__()
            self.enc = nn.LSTM(C, H, batch_first=True); self.dec = nn.LSTM(C, H, batch_first=True); self.out = nn.Linear(H, C)

        def forward(self, x):                      # x: (N, T, C); decoder reconstructs in reverse order
            _, (h, c) = self.enc(x)
            xr = torch.flip(x, [1])
            dec_in = torch.cat([torch.zeros_like(xr[:, :1]), xr[:, :-1]], 1)   # teacher forcing
            y, _ = self.dec(dec_in, (h, c))
            return torch.flip(self.out(y), [1])

    def fit(self, X):
        torch.manual_seed(self.seed); self._norm_fit(X); x = self._n(X).transpose(1, 2)
        self.m = self.Net(X.shape[1]).to(DEV)
        opt = torch.optim.Adam(self.m.parameters(), self.lr)
        for _ in range(self.epochs):
            opt.zero_grad(); l = ((self.m(x) - x) ** 2).mean(); l.backward(); opt.step()
        self.m.eval(); return self

    def score(self, X):
        x = self._n(X).transpose(1, 2)
        with torch.no_grad():
            return ((self.m(x) - x) ** 2).flatten(1).mean(1).cpu().numpy()


class USAD(_DeepBase):
    def __init__(self, seed=0, epochs=300, alpha=0.5, beta=0.5):
        super().__init__(seed); self.epochs, self.alpha, self.beta = epochs, alpha, beta

    def fit(self, X):
        torch.manual_seed(self.seed); self._norm_fit(X); w = self._n(X).flatten(1); D = w.shape[1]; Z = 16
        mk = lambda a, b: nn.Sequential(nn.Linear(a, D // 2), nn.ReLU(), nn.Linear(D // 2, D // 4), nn.ReLU(), nn.Linear(D // 4, b))
        self.E, self.D1, self.D2 = mk(D, Z).to(DEV), mk(Z, D).to(DEV), mk(Z, D).to(DEV)
        o1 = torch.optim.Adam(list(self.E.parameters()) + list(self.D1.parameters()), self.lr)
        o2 = torch.optim.Adam(list(self.E.parameters()) + list(self.D2.parameters()), self.lr)
        for n in range(1, self.epochs + 1):
            z = self.E(w); w1 = self.D1(z); w2 = self.D2(z); w3 = self.D2(self.E(w1))
            l1 = 1 / n * ((w - w1) ** 2).mean() + (1 - 1 / n) * ((w - w3) ** 2).mean()
            o1.zero_grad(); l1.backward(); o1.step()
            z = self.E(w); w1 = self.D1(z); w2 = self.D2(z); w3 = self.D2(self.E(w1))
            l2 = 1 / n * ((w - w2) ** 2).mean() - (1 - 1 / n) * ((w - w3) ** 2).mean()
            o2.zero_grad(); l2.backward(); o2.step()
        return self

    def score(self, X):
        w = self._n(X).flatten(1)
        with torch.no_grad():
            w1 = self.D1(self.E(w)); w3 = self.D2(self.E(w1))
            return (self.alpha * ((w - w1) ** 2).mean(1) + self.beta * ((w - w3) ** 2).mean(1)).cpu().numpy()


class TranAD(_DeepBase):
    class Net(nn.Module):
        def __init__(self, C, T):
            super().__init__()
            d = 2 * C
            self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 1, 16, 0.1, batch_first=True), 1)
            self.dec1 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 1, 16, 0.1, batch_first=True), 1)
            self.dec2 = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 1, 16, 0.1, batch_first=True), 1)
            self.f1 = nn.Sequential(nn.Linear(d, C), nn.Sigmoid()); self.f2 = nn.Sequential(nn.Linear(d, C), nn.Sigmoid())

        def forward(self, w, focus):
            h = self.enc(torch.cat([w, focus], -1) + self.pos)
            return self.f1(self.dec1(h)), self.f2(self.dec2(h))

    def fit(self, X):
        torch.manual_seed(self.seed)
        self.lo, self.hi = X.min((0, 2), keepdims=True), X.max((0, 2), keepdims=True) + 1e-6
        w = _t((X - self.lo) / (self.hi - self.lo)).transpose(1, 2)        # TranAD uses min-max scaling
        self.m = self.Net(X.shape[1], X.shape[2]).to(DEV)
        opt = torch.optim.AdamW(self.m.parameters(), self.lr, weight_decay=1e-5)
        for n in range(1, self.epochs + 1):
            o1, o2 = self.m(w, torch.zeros_like(w))
            o2h, _ = self.m(w, (o1 - w) ** 2)
            eps = 1 / n
            l = eps * ((o1 - w) ** 2).mean() + (1 - eps) * ((o2h - w) ** 2).mean() \
                + eps * ((o2 - w) ** 2).mean() - (1 - eps) * ((o2h - w) ** 2).mean()
            opt.zero_grad(); l.backward(); opt.step()
        self.m.eval(); return self

    def score(self, X):
        w = _t((X - self.lo) / (self.hi - self.lo)).transpose(1, 2)
        with torch.no_grad():
            o1, _ = self.m(w, torch.zeros_like(w))
            o2h, _ = self.m(w, (o1 - w) ** 2)
            return (0.5 * ((o1 - w) ** 2) + 0.5 * ((o2h - w) ** 2)).flatten(1).mean(1).cpu().numpy()


class AnomalyTransformer(_DeepBase):
    class Layer(nn.Module):
        def __init__(self, d, T):
            super().__init__()
            self.q, self.k, self.v, self.s = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 1)
            self.o = nn.Linear(d, d); self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            idx = torch.arange(T).float()
            self.register_buffer("dist", (idx[:, None] - idx[None, :]).abs())

        def forward(self, x):
            d = x.shape[-1]
            S = torch.softmax(self.q(x) @ self.k(x).transpose(1, 2) / math.sqrt(d), -1)   # series association
            sig = torch.sigmoid(self.s(x) * 5) + 1e-5
            sig = torch.pow(3, sig) - 1
            P = torch.exp(-self.dist[None] ** 2 / (2 * sig ** 2)) / (math.sqrt(2 * math.pi) * sig)   # prior association
            P = P / P.sum(-1, keepdim=True)
            x = self.n1(x + self.o(S @ self.v(x)))
            return self.n2(x + self.ff(x)), P, S

    @staticmethod
    def _kl(p, q):
        return (p * (torch.log(p + 1e-4) - torch.log(q + 1e-4))).sum(-1)

    def fit(self, X):
        torch.manual_seed(self.seed); self._norm_fit(X); x = self._n(X).transpose(1, 2); C, T = X.shape[1], X.shape[2]
        d = 32
        self.emb, self.L, self.out = nn.Linear(C, d).to(DEV), self.Layer(d, T).to(DEV), nn.Linear(d, C).to(DEV)
        self.pos = nn.Parameter(torch.randn(1, T, d, device=DEV) * 0.02)
        params = list(self.emb.parameters()) + list(self.L.parameters()) + list(self.out.parameters()) + [self.pos]
        opt = torch.optim.Adam(params, self.lr)
        lam = 3.0
        for _ in range(self.epochs):
            h, P, S = self.L(self.emb(x) + self.pos)
            rec = ((self.out(h) - x) ** 2).mean()
            dis_s = (self._kl(P.detach(), S) + self._kl(S, P.detach())).mean()
            dis_p = (self._kl(P, S.detach()) + self._kl(S.detach(), P)).mean()
            loss1, loss2 = rec - lam * dis_s, rec + lam * dis_p          # minimax strategy
            opt.zero_grad(); loss1.backward(retain_graph=True); loss2.backward(); opt.step()
        return self

    def score(self, X):
        x = self._n(X).transpose(1, 2)
        with torch.no_grad():
            h, P, S = self.L(self.emb(x) + self.pos)
            err = ((self.out(h) - x) ** 2).mean(-1)
            ad = self._kl(P, S) + self._kl(S, P)
            return (torch.softmax(-ad, -1) * err).sum(-1).cpu().numpy()


class TimesNet(_DeepBase):
    class Inception(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.k = nn.ModuleList([nn.Conv2d(a, b, 2 * i + 1, padding=i) for i in range(3)])

        def forward(self, x):
            return torch.stack([k(x) for k in self.k], -1).mean(-1)

    class Block(nn.Module):
        def __init__(self, d, top_k=2):
            super().__init__()
            self.k = top_k
            self.conv = nn.Sequential(TimesNet.Inception(d, 2 * d), nn.GELU(), TimesNet.Inception(2 * d, d))

        def forward(self, x):                                   # x: (N, T, d)
            N, T, d = x.shape
            xf = torch.fft.rfft(x, dim=1)
            amp = xf.abs().mean(0).mean(-1); amp[0] = 0
            top = torch.topk(amp, self.k).indices.clamp(min=1).tolist()
            w = xf.abs().mean(-1)[:, top]
            res = []
            for f in top:
                p = max(1, T // f)
                L = math.ceil(T / p) * p
                xx = F.pad(x, (0, 0, 0, L - T)) if L > T else x
                xx = xx.reshape(N, L // p, p, d).permute(0, 3, 1, 2)
                y = self.conv(xx).permute(0, 2, 3, 1).reshape(N, L, d)[:, :T]
                res.append(y)
            res = torch.stack(res, -1)
            return x + (res * torch.softmax(w, 1)[:, None, None, :]).sum(-1)

    def fit(self, X):
        torch.manual_seed(self.seed); self._norm_fit(X); x = self._n(X).transpose(1, 2); C = X.shape[1]
        d = 16
        self.m = nn.Sequential(nn.Linear(C, d), self.Block(d), nn.LayerNorm(d), nn.Linear(d, C)).to(DEV)
        opt = torch.optim.Adam(self.m.parameters(), self.lr)
        for _ in range(self.epochs):
            opt.zero_grad(); l = ((self.m(x) - x) ** 2).mean(); l.backward(); opt.step()
        self.m.eval(); return self

    def score(self, X):
        x = self._n(X).transpose(1, 2)
        with torch.no_grad():
            return ((self.m(x) - x) ** 2).flatten(1).mean(1).cpu().numpy()


class AEGMM(_DeepBase):
    """Liao et al. 2020: autoencoder dimensionality reduction + GMM log-likelihood performance metric."""
    def fit(self, X):
        self.ae = ConvAE(self.seed).fit(X)
        Z = self._enc(X)
        self.g = GaussianMixture(n_components=min(3, max(1, len(Z) // 8)), covariance_type="diag",
                                 reg_covar=1e-3, random_state=0).fit(Z)
        return self

    def _enc(self, X):
        x = self.ae._n(X)
        with torch.no_grad():
            return self.ae.m[:5](x).flatten(1).cpu().numpy()

    def score(self, X):
        return -self.g.score_samples(self._enc(X))


# =============================================================== skeleton models (N, 2, T, V=17)
COCO_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
              (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def uniform_adjacency(V=17, edges=COCO_EDGES, max_hop=8):
    A = np.eye(V)
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    reach = [np.linalg.matrix_power(A, d) > 0 for d in range(max_hop + 1)]
    adj = (reach[max_hop]).astype(float)
    Dl = adj.sum(0)
    return torch.tensor((adj / Dl[None, :])[None], dtype=torch.float32)       # normalize_digraph, K=1


class STGCN(nn.Module):
    def __init__(self, cin, cout, tk, residual=True):
        super().__init__()
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(), nn.Conv2d(cout, cout, (tk, 1), padding=((tk - 1) // 2, 0)),
                                 nn.BatchNorm2d(cout))
        self.res = (lambda x: 0) if not residual else (nn.Sequential(nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout))
                                                       if cin != cout else (lambda x: x))

    def forward(self, x, A):
        r = self.res(x)
        x = torch.einsum("nctv,vw->nctw", self.gcn(x), A[0])
        return F.relu(self.tcn(x) + r)


class STGNF(_DeepBase):
    """STG-NF: Glow-style flow (ActNorm, channel reversal, affine coupling with an ST-GCN), K=8."""
    epochs, lr = 200, 5e-4

    class Step(nn.Module):
        def __init__(self, tk, first):
            super().__init__()
            self.logs = nn.Parameter(torch.zeros(1, 2, 1, 1)); self.bias = nn.Parameter(torch.zeros(1, 2, 1, 1))
            self.inited = False
            self.g = STGCN(1, 2, tk, residual=not first)

        def forward(self, z, logdet, A):
            if not self.inited and self.training:
                with torch.no_grad():
                    b = -z.mean((0, 2, 3), keepdim=True); v = ((z + b) ** 2).mean((0, 2, 3), keepdim=True)
                    self.bias.data.copy_(b); self.logs.data.copy_(torch.log(1 / (v.sqrt() + 1e-6)))
                self.inited = True
            z = (z + self.bias) * torch.exp(self.logs)
            logdet = logdet + self.logs.sum() * z.shape[2] * z.shape[3]
            z = torch.flip(z, [1])                                         # 'permute' (reverse) permutation
            z1, z2 = z[:, :1], z[:, 1:]
            h = self.g(z1, A)
            shift, scale = h[:, 0::2], h[:, 1::2]                          # 'cross' split
            scale = torch.sigmoid(scale + 2.0) + 1e-6
            z2 = (z2 + shift) * scale
            logdet = logdet + torch.log(scale).sum((1, 2, 3))
            return torch.cat([z1, z2], 1), logdet

    def fit(self, X):
        torch.manual_seed(self.seed)
        self.A = uniform_adjacency().to(DEV)
        x = _t(X); T = X.shape[2]; tk = T // 2 + 1 if (T // 2 + 1) % 2 == 1 else T // 2
        self.steps = nn.ModuleList([self.Step(tk, k == 0) for k in range(8)]).to(DEV)
        opt = torch.optim.Adam(self.steps.parameters(), self.lr)
        self.steps.train()
        for _ in range(self.epochs):
            opt.zero_grad(); l = self._nll(x).mean(); l.backward(); opt.step()
        self.steps.eval(); return self

    def _nll(self, x):
        logdet = torch.zeros(x.shape[0], device=DEV)
        z = x
        for s in self.steps:
            z, logdet = s(z, logdet, self.A)
        logp = (-0.5 * (z ** 2 + math.log(2 * math.pi))).sum((1, 2, 3))
        return -(logp + logdet) / (math.log(2.0) * x[0].numel())

    def score(self, X):
        with torch.no_grad():
            return self._nll(_t(X)).cpu().numpy()


class STGCNAE(_DeepBase):
    """ST-GCN autoencoder (the GEPC backbone); score = reconstruction error."""
    class Net(nn.Module):
        def __init__(self, tk):
            super().__init__()
            self.e = nn.ModuleList([STGCN(2, 16, tk, False), STGCN(16, 8, tk)])
            self.d = nn.ModuleList([STGCN(8, 16, tk), STGCN(16, 16, tk)])
            self.out = nn.Conv2d(16, 2, 1)

        def forward(self, x, A):
            for l in self.e:
                x = l(x, A)
            for l in self.d:
                x = l(x, A)
            return self.out(x)

    def fit(self, X):
        torch.manual_seed(self.seed); self.A = uniform_adjacency(max_hop=1).to(DEV); x = _t(X)
        self.m = self.Net(5).to(DEV)
        opt = torch.optim.Adam(self.m.parameters(), self.lr)
        self.m.train()
        for _ in range(self.epochs):
            opt.zero_grad(); l = ((self.m(x, self.A) - x) ** 2).mean(); l.backward(); opt.step()
        self.m.eval(); return self

    def score(self, X):
        x = _t(X)
        with torch.no_grad():
            return ((self.m(x, self.A) - x) ** 2).flatten(1).mean(1).cpu().numpy()


class MPEDRNN(_DeepBase):
    """MPED-RNN (local branch): GRU encoder, reconstruction decoder and prediction decoder."""
    class Net(nn.Module):
        def __init__(self, D, H=64):
            super().__init__()
            self.enc = nn.GRU(D, H, batch_first=True); self.rec = nn.GRU(D, H, batch_first=True)
            self.pre = nn.GRU(D, H, batch_first=True); self.o1, self.o2 = nn.Linear(H, D), nn.Linear(H, D)

        def forward(self, x, n_in):
            xi, xo = x[:, :n_in], x[:, n_in:]
            _, h = self.enc(xi)
            r_in = torch.cat([torch.zeros_like(xi[:, :1]), torch.flip(xi, [1])[:, :-1]], 1)
            rec = torch.flip(self.o1(self.rec(r_in, h)[0]), [1])
            p_in = torch.cat([xi[:, -1:], xo[:, :-1]], 1)
            pre = self.o2(self.pre(p_in, h)[0])
            return rec, pre

    def fit(self, X):
        torch.manual_seed(self.seed); x = _t(X).permute(0, 2, 1, 3).flatten(2)      # (N, T, 2V)
        self.n_in = int(x.shape[1] * 2 / 3)
        self.m = self.Net(x.shape[2]).to(DEV)
        opt = torch.optim.Adam(self.m.parameters(), self.lr)
        for _ in range(self.epochs):
            rec, pre = self.m(x, self.n_in)
            l = ((rec - x[:, :self.n_in]) ** 2).mean() + ((pre - x[:, self.n_in:]) ** 2).mean()
            opt.zero_grad(); l.backward(); opt.step()
        self.m.eval(); return self

    def score(self, X):
        x = _t(X).permute(0, 2, 1, 3).flatten(2)
        with torch.no_grad():
            rec, pre = self.m(x, self.n_in)
            return (((rec - x[:, :self.n_in]) ** 2).flatten(1).mean(1) + ((pre - x[:, self.n_in:]) ** 2).flatten(1).mean(1)).cpu().numpy()
