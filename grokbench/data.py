"""Datasets used in grokking experiments.

* algo      : binary operations mod p, tokenised as [x, op, y, =] -> z
              (same format and size as Grokfast / Power et al.; p=97, x in [0,p),
              y in [1,p) gives 9,312 examples, 4,656 per split at 50%).
* algo_onehot: same operations, one-hot [x; y] input for MLPs.
* sparse_parity: parity of k bits among k + noise bits.
* mnist     : Omnigrok/Grokfast setting, a small training subset (default 1,000)
              trained with MSE + large initialisation to induce grokking.
* qm9       : Omnigrok/Grokfast setting, a small subset of QM9 molecules,
              graph regression of one target with MSE.

MNIST and QM9 are downloaded on first use (torchvision / torch_geometric).
``--synthetic`` replaces them with random data of the same shape so the whole
pipeline can be tested offline.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch

# Binary operations
def _inv(y: int, p: int) -> int:
    return pow(y, -1, p)  # modular inverse, p must be prime


OPERATIONS: dict[str, Callable[[int, int, int], int]] = {
    "add": lambda x, y, p: (x + y) % p,
    "sub": lambda x, y, p: (x - y) % p,
    "mul": lambda x, y, p: (x * y) % p,
    "div": lambda x, y, p: (x * _inv(y, p)) % p,      # x / y mod p (y != 0)
    "x2y2": lambda x, y, p: (x * x + y * y) % p,
    "x3xy": lambda x, y, p: (x ** 3 + x * y) % p,
}
# Grokfast/Power et al. use y in [1, p) for every operation (needed for div)
Y_FROM_ONE = {"add": True, "sub": True, "mul": True, "div": True, "x2y2": True, "x3xy": True}


@dataclass
class TensorTask:
    """Classification / regression task stored as dense tensors."""
    name: str
    kind: str                     # "classification" | "regression"
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    num_outputs: int
    input_dim: int
    is_tokens: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def n_train(self) -> int:
        return len(self.y_train)


@dataclass
class GraphTask:
    """Graph regression task: each item is (x[N,F], edge_index[2,E], y[1])."""
    name: str
    kind: str
    train: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    val: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    num_outputs: int
    input_dim: int
    meta: dict = field(default_factory=dict)

    @property
    def n_train(self) -> int:
        return len(self.train)


def _split(n: int, frac: float, gen: torch.Generator):
    perm = torch.randperm(n, generator=gen)
    k = int(round(frac * n))
    return perm[:k], perm[k:]


# Algorithmic datasets
def algo_task(op: str = "mul", p: int = 97, train_frac: float = 0.5, seed: int = 0,
              onehot: bool = False) -> TensorTask:
    if op not in OPERATIONS:
        raise ValueError(f"op must be one of {list(OPERATIONS)}")
    f = OPERATIONS[op]
    y0 = 1 if Y_FROM_ONE[op] else 0
    xs, ys, zs = [], [], []
    for x in range(p):
        for y in range(y0, p):
            xs.append(x); ys.append(y); zs.append(f(x, y, p))
    x = torch.tensor(xs); y = torch.tensor(ys); z = torch.tensor(zs)
    if onehot:
        inp = torch.cat([torch.nn.functional.one_hot(x, p), torch.nn.functional.one_hot(y, p)], 1).float()
        input_dim, is_tokens = 2 * p, False
    else:
        op_tok, eq_tok = p, p + 1
        inp = torch.stack([x, torch.full_like(x, op_tok), y, torch.full_like(x, eq_tok)], 1)
        input_dim, is_tokens = p + 2, True   # vocabulary size
    gen = torch.Generator().manual_seed(seed)
    tr, va = _split(len(z), train_frac, gen)
    return TensorTask(f"{op}_mod{p}", "classification", inp[tr], z[tr], inp[va], z[va],
                      num_outputs=p, input_dim=input_dim, is_tokens=is_tokens,
                      meta={"p": p, "op": op, "n_total": len(z)})


def sparse_parity_task(k: int = 3, n_noise: int = 40, n_samples: int = 2000,
                       train_frac: float = 0.5, seed: int = 0) -> TensorTask:
    gen = torch.Generator().manual_seed(seed)
    n_bits = k + n_noise
    n_samples = min(n_samples, 2 ** n_bits)
    seen, rows = set(), []
    while len(rows) < n_samples:
        r = tuple(torch.randint(0, 2, (n_bits,), generator=gen).tolist())
        if r not in seen:
            seen.add(r); rows.append(r)
    X = torch.tensor(rows, dtype=torch.float32)
    Y = (X[:, :k].sum(1) % 2).long()
    tr, va = _split(n_samples, train_frac, gen)
    return TensorTask(f"parity{k}_{n_noise}", "classification", X[tr], Y[tr], X[va], Y[va],
                      num_outputs=2, input_dim=n_bits)


# MNIST (Omnigrok / Grokfast setting)
def mnist_task(root: str = "./data", n_train: int = 1000, n_val: Optional[int] = None,
               seed: int = 0, synthetic: bool = False, subset: str = "first") -> TensorTask:
    """subset="first": the first n_train training images (Grokfast main_mnist.py, Omnigrok);
    subset="random": a seeded random subset."""
    gen = torch.Generator().manual_seed(seed)
    if synthetic:
        n_val = n_val or 2000
        centers = torch.rand(10, 784, generator=gen)
        def make(n):
            y = torch.randint(0, 10, (n,), generator=gen)
            x = (centers[y] + 0.35 * torch.randn(n, 784, generator=gen)).clamp(0, 1)
            return x, y
        xtr, ytr = make(n_train); xva, yva = make(n_val)
        return TensorTask("mnist_synthetic", "classification", xtr, ytr, xva, yva, 10, 784,
                          meta={"synthetic": True})
    from torchvision import datasets
    tr = datasets.MNIST(root, train=True, download=True)
    te = datasets.MNIST(root, train=False, download=True)
    xtr_all = tr.data.float().div(255.0).reshape(-1, 784)
    xte = te.data.float().div(255.0).reshape(-1, 784)
    idx = (torch.arange(n_train) if subset == "first"
           else torch.randperm(len(xtr_all), generator=gen)[:n_train])
    xtr, ytr = xtr_all[idx], tr.targets[idx]
    yte = te.targets
    if n_val is not None and n_val < len(xte):
        j = torch.randperm(len(xte), generator=gen)[:n_val]
        xte, yte = xte[j], yte[j]
    return TensorTask("mnist", "classification", xtr, ytr, xte, yte, 10, 784,
                      meta={"n_train": n_train, "subset": subset})


# QM9 (Omnigrok / Grokfast setting)
def _synthetic_graph(gen: torch.Generator, n_feat: int):
    n = int(torch.randint(5, 20, (1,), generator=gen))
    x = torch.zeros(n, n_feat)
    atom = torch.randint(0, 5, (n,), generator=gen)
    x[torch.arange(n), atom] = 1.0
    x[:, 5:] = torch.rand(n, n_feat - 5, generator=gen)
    # random tree + a few extra bonds
    src = [i for i in range(1, n)]
    dst = [int(torch.randint(0, i, (1,), generator=gen)) for i in range(1, n)]
    ei = torch.tensor([src + dst, dst + src])
    deg = torch.bincount(ei[0], minlength=n).float()
    y = (x[:, :5] * torch.tensor([1.0, -0.5, 2.0, 0.3, -1.0])).sum() / n + 0.1 * deg.max()
    bt = torch.randint(0, 4, (n - 1,), generator=gen).repeat(2)
    ea = torch.nn.functional.one_hot(bt, 4).float()
    return x, ei, y.reshape(1), ea


# PyG QM9 target order (first 12 targets; energies in eV in both PyG and the DimeNet file)
QM9_TARGETS = ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "U0", "U", "H", "G", "Cv"]
_ATOM_TYPES = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4}   # H, C, N, O, F


def _graph_from_xyz(z, pos):
    """Molecular graph from atomic numbers and 3-D coordinates with PyG-style node features
    [one-hot H,C,N,O,F | atomic number | aromatic | sp | sp2 | sp3 | num_hs] (11 dims).
    Bonds are inferred with RDKit (DetermineBonds; connectivity only if bond orders fail)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D
    RDLogger.DisableLog("rdApp.*")
    rw = Chem.RWMol()
    for a in z:
        rw.AddAtom(Chem.Atom(int(a)))
    conf = Chem.Conformer(len(z))
    for i, (x, y, w) in enumerate(pos):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(w)))
    rw.AddConformer(conf, assignId=True)
    mol = rw.GetMol()
    ok = True
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=0)
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001
        ok = False
        mol = rw.GetMol()
        rdDetermineBonds.DetermineConnectivity(mol)
        mol.UpdatePropertyCache(strict=False)
        Chem.SetHybridization(mol)
    HT = Chem.rdchem.HybridizationType
    x = torch.zeros(len(z), 11)
    for i, atom in enumerate(mol.GetAtoms()):
        x[i, _ATOM_TYPES[atom.GetAtomicNum()]] = 1.0
        x[i, 5] = atom.GetAtomicNum()
        x[i, 6] = float(atom.GetIsAromatic())
        hyb = atom.GetHybridization()
        x[i, 7], x[i, 8], x[i, 9] = float(hyb == HT.SP), float(hyb == HT.SP2), float(hyb == HT.SP3)
        x[i, 10] = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1)
    BT = Chem.rdchem.BondType
    bt_index = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}
    src, dst, et = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        k = bt_index.get(b.GetBondType(), 0)
        src += [i, j]; dst += [j, i]; et += [k, k]
    ei = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros(2, 0, dtype=torch.long)
    ea = torch.nn.functional.one_hot(torch.tensor(et, dtype=torch.long), 4).float() if et else torch.zeros(0, 4)
    return x, ei, ok, ea


def _qm9_from_npz(path, ids, target):
    """QM9 from the DimeNet release (github.com/gasteigerjo/dimenet, data/qm9_eV.npz)."""
    import numpy as np
    d = np.load(path, allow_pickle=False)   # untrusted file: no pickled objects
    N, Z, R = d["N"], d["Z"], d["R"]
    y = d[QM9_TARGETS[target]]
    off = np.concatenate([[0], np.cumsum(N)])
    out, n_fallback = [], 0
    for i in ids:
        a, b = off[i], off[i + 1]
        x, ei, ok, ea = _graph_from_xyz(Z[a:b], R[a:b])
        n_fallback += int(not ok)
        out.append((x, ei, torch.tensor([float(y[i])]), ea))
    return out, n_fallback


def qm9_task(root: str = "./data/QM9", n_train: int = 100, n_val: int = 1000,
             target: Optional[int] = None, seed: int = 0, synthetic: bool = False,
             npz: Optional[str] = None, protocol: str = "grokfast", size: int = 100,
             norm: str = "none") -> GraphTask:
    """QM9 graph regression.

    protocol="grokfast" (Grokfast main_qm9.py / Omnigrok): the first ``size`` (=100) molecules,
        random 50/50 train/test split, target 1 (isotropic polarisability alpha) in its raw units
        (no standardisation). Use with the NNConv model (--arch nnconv) and init scale 3.
    protocol="subset": ``n_train`` / ``n_val`` random molecules from the whole set, standardised target.

    Source: torch_geometric's QM9, or the DimeNet ``qm9_eV.npz`` (same 130,831 molecules in the same
    order) when ``npz`` is given or ``<root>/qm9_eV.npz`` exists; graphs are then built with RDKit.
    Each graph is (x[N,11], edge_index[2,E], y[1], edge_attr[E,4] bond type).
    """
    import os
    if target is None:
        target = 1 if protocol == "grokfast" else 0
    gen = torch.Generator().manual_seed(seed)
    if synthetic:
        n_tr, n_va = (size // 2, size - size // 2) if protocol == "grokfast" else (n_train, n_val)
        tr = [_synthetic_graph(gen, 11) for _ in range(n_tr)]
        va = [_synthetic_graph(gen, 11) for _ in range(n_va)]
        name, src, n_fb = "qm9_synthetic", "synthetic", 0
    else:
        npz = npz or (os.path.join(root, "qm9_eV.npz") if os.path.exists(os.path.join(root, "qm9_eV.npz")) else None)
        if npz is not None:
            import numpy as np
            n_mol = len(np.load(npz, allow_pickle=False)["N"])
            load = lambda ids: _qm9_from_npz(npz, ids, target)
            src = "dimenet_npz"
        else:
            from torch_geometric.datasets import QM9
            ds = QM9(root); n_mol = len(ds)
            def load(ids):
                out = []
                for i in ids:
                    d = ds[i]
                    out.append((d.x.float(), d.edge_index.long(), d.y[0, target].reshape(1).float(),
                                d.edge_attr.float()))
                return out, 0
            src = "torch_geometric"
        if protocol == "grokfast":
            perm = torch.randperm(size, generator=gen).tolist()        # random_split of dset[:size]
            ids_tr, ids_va = perm[:size // 2], perm[size // 2:]
        else:
            perm = torch.randperm(n_mol, generator=gen).tolist()
            ids_tr, ids_va = perm[:n_train], perm[n_train:n_train + n_val]
        (tr, f1), (va, f2) = load(ids_tr), load(ids_va)
        n_fb = f1 + f2
        name = f"qm9_{protocol}_t{target}"
    ys = torch.cat([g[2] for g in tr])
    if protocol == "grokfast" and norm == "none":
        mu, sd = torch.tensor(0.0), torch.tensor(1.0)                 # raw target
    else:
        mu, sd = ys.mean(), ys.std().clamp_min(1e-8)
    norm = lambda gs: [(x, e, (y - mu) / sd, ea) for x, e, y, ea in gs]
    return GraphTask(name, "regression", norm(tr), norm(va), num_outputs=1, input_dim=11,
                     meta={"target": target, "target_name": QM9_TARGETS[target], "y_mean": float(mu),
                           "y_std": float(sd), "synthetic": synthetic, "source": src, "protocol": protocol,
                           "bond_order_fallback": n_fb, "edge_dim": 4,
                           "train_target_mean": float(ys.mean()), "train_target_std": float(ys.std())})


def collate_graphs(items):
    """-> x, edge_index, batch, y, edge_attr"""
    xs, eis, ys, batch, eas = [], [], [], [], []
    offset = 0
    for b, (x, ei, y, ea) in enumerate(items):
        xs.append(x); eis.append(ei + offset); ys.append(y); eas.append(ea)
        batch.append(torch.full((x.shape[0],), b, dtype=torch.long))
        offset += x.shape[0]
    return torch.cat(xs), torch.cat(eis, 1), torch.cat(batch), torch.cat(ys), torch.cat(eas)


# Batch sampling
class Sampler:
    """Epoch-wise shuffled mini-batches (batch_size <= 0 means full batch)."""

    def __init__(self, n: int, batch_size: int, seed: int = 0):
        self.n = n
        self.bs = n if batch_size <= 0 or batch_size >= n else batch_size
        self.gen = torch.Generator().manual_seed(seed)
        self._perm, self._pos = None, n

    def next(self) -> torch.Tensor:
        if self._pos + self.bs > self.n:
            self._perm, self._pos = torch.randperm(self.n, generator=self.gen), 0
        idx = self._perm[self._pos:self._pos + self.bs]
        self._pos += self.bs
        return idx


def build_task(args):
    if args.task in ("algo", "algo_onehot"):
        return algo_task(args.op, args.p, args.train_frac, args.data_seed,
                         onehot=(args.task == "algo_onehot"))
    if args.task == "sparse_parity":
        return sparse_parity_task(args.parity_k, args.parity_noise, args.parity_samples,
                                  args.train_frac, args.data_seed)
    if args.task == "mnist":
        return mnist_task(args.data_root, args.n_train or 1000, args.n_val, args.data_seed,
                          args.synthetic, getattr(args, "mnist_subset", "first"))
    if args.task == "qm9":
        return qm9_task(f"{args.data_root}/QM9", args.n_train or 100, args.n_val or 1000,
                        args.qm9_target, args.data_seed, args.synthetic, getattr(args, "qm9_npz", None),
                        getattr(args, "qm9_protocol", "grokfast"), getattr(args, "qm9_size", 100),
                        getattr(args, "qm9_norm", "none"))
    raise ValueError(f"Unknown task {args.task}")
