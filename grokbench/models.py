"""Models: Grokfast decoder Transformer, MLP, pure-PyTorch GCN and NNConv (QM9)."""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


# Decoder-only Transformer (same architecture as Grokfast / Power et al.)
class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln_2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        T = x.shape[1]
        mask = torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype).triu(1)
        a = self.ln_1(x)
        a, _ = self.attn(a, a, a, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln_2(x))


class DecoderTransformer(nn.Module):
    def __init__(self, vocab: int, dim: int = 128, num_layers: int = 2, num_heads: int = 4,
                 seq_len: int = 4, dropout: float = 0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.layers = nn.ModuleList([Block(dim, num_heads, dropout) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x):                      # x: (B, T) token ids
        pos = torch.arange(x.shape[1], device=x.device)
        h = self.tok(x) + self.pos(pos)[None]
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln_f(h))[:, -1]  # logits at the "=" position


# MLP (Omnigrok MNIST setting: 784-200-200-10, ReLU)
class MLP(nn.Module):
    def __init__(self, sizes: List[int], bias: bool = True, act=nn.ReLU):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(nn.Linear(a, b, bias=bias))
            if i < len(sizes) - 2:
                layers.append(act())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


# GCN for QM9 (no torch_geometric needed at model level)
class GCNLayer(nn.Module):
    """H' = D^-1/2 (A + I) D^-1/2 H W  (Kipf & Welling)."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x, edge_index):
        n = x.shape[0]
        loops = torch.arange(n, device=x.device)
        src = torch.cat([edge_index[0], loops]); dst = torch.cat([edge_index[1], loops])
        deg = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        w = deg[src].rsqrt() * deg[dst].rsqrt()
        h = self.lin(x)
        return torch.zeros_like(h).index_add_(0, dst, h[src] * w[:, None])


class GCN(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, num_layers: int = 2, d_out: int = 1):
        super().__init__()
        dims = [d_in] + [hidden] * num_layers
        self.convs = nn.ModuleList([GCNLayer(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, d_out))
        self.act = nn.ReLU()

    def forward(self, x, edge_index, batch, edge_attr=None):
        for conv in self.convs:
            x = self.act(conv(x, edge_index))
        n_graphs = int(batch.max()) + 1
        pooled = torch.zeros(n_graphs, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, batch, x)
        counts = torch.bincount(batch, minlength=n_graphs).clamp_min(1).to(x.dtype)
        return self.head(pooled / counts[:, None])


# NNConv (edge-conditioned convolution, Gilmer et al. 2017), same as PyG NNConv with
# aggr="add", root_weight=True, bias=True, as in the Grokfast/Omnigrok QM9 network
class NNConv(nn.Module):
    def __init__(self, d_in: int, d_out: int, edge_net: nn.Module):
        super().__init__()
        self.d_in, self.d_out, self.edge_net = d_in, d_out, edge_net
        self.root = nn.Linear(d_in, d_out, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_out))
        nn.init.uniform_(self.bias, -1 / d_in ** 0.5, 1 / d_in ** 0.5)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        W = self.edge_net(edge_attr).view(-1, self.d_in, self.d_out)       # (E, in, out)
        msg = torch.bmm(x[src].unsqueeze(1), W).squeeze(1)                 # (E, out)
        agg = torch.zeros(x.shape[0], self.d_out, device=x.device, dtype=x.dtype).index_add_(0, dst, msg)
        return agg + self.root(x) + self.bias


class QM9Net(nn.Module):
    """Grokfast QM9 network: graph conv 11->32, graph conv 32->16, global pooling, MLP 16-32-1.
    Grokfast Appendix B.3 states global average pooling (pool="mean"); pool="add" sums node features.
    Pooling is a sum ("add"), as in main_qm9.py."""

    def __init__(self, d_node: int = 11, d_edge: int = 4, pool: str = "add"):
        super().__init__()
        if pool not in ("add", "mean"):
            raise ValueError("pool must be 'add' or 'mean'")
        self.pool = pool
        self.conv1 = NNConv(d_node, 32, nn.Sequential(nn.Linear(d_edge, 32), nn.ReLU(), nn.Linear(32, d_node * 32)))
        self.conv2 = NNConv(32, 16, nn.Sequential(nn.Linear(d_edge, 32), nn.ReLU(), nn.Linear(32, 32 * 16)))
        self.head = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, edge_index, batch, edge_attr):
        x = torch.relu(self.conv1(x, edge_index, edge_attr))
        x = torch.relu(self.conv2(x, edge_index, edge_attr))
        n_graphs = int(batch.max()) + 1
        pooled = torch.zeros(n_graphs, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, batch, x)
        if self.pool == "mean":
            cnt = torch.zeros(n_graphs, device=x.device, dtype=x.dtype).index_add_(
                0, batch, torch.ones_like(batch, dtype=x.dtype))
            pooled = pooled / cnt.clamp_min(1)[:, None]
        return self.head(pooled)


def build_model(args, task) -> nn.Module:
    if task.name.startswith("qm9"):
        arch = args.arch
        if arch == "auto":
            arch = "nnconv" if task.meta.get("protocol") == "grokfast" else "gcn"
        if arch not in ("gcn", "nnconv"):
            raise ValueError(f"--arch {args.arch} is not valid for QM9 (nnconv or gcn)")
        if arch == "gcn":
            model = GCN(task.input_dim, args.gnn_hidden, args.gnn_layers, 1)
        else:
            model = QM9Net(task.input_dim, task.meta.get("edge_dim", 4), getattr(args, "qm9_pool", "add"))
    elif getattr(task, "is_tokens", False):
        if args.arch not in ("transformer", "auto"):
            raise ValueError("token inputs need --arch transformer (use --task algo_onehot for an MLP)")
        model = DecoderTransformer(task.input_dim, args.dim, args.num_layers, args.num_heads,
                                   seq_len=task.x_train.shape[1], dropout=args.dropout)
    else:
        sizes = [task.input_dim] + list(args.hidden) + [task.num_outputs]
        arch = "mlp" if args.arch == "auto" else args.arch
        if arch == "mlp":
            model = MLP(sizes, bias=not args.no_bias)
        else:
            raise ValueError(f"--arch {arch} is not valid for task {task.name}")
    if args.init_scale != 1.0:   # Omnigrok: large initialisation induces grokking
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(args.init_scale)
    return model
