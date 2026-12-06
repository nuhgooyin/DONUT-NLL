# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Drop-in replacements for torch_cluster.radius / radius_graph.

torch_cluster only ships CUDA/Linux wheels for this project, so on other
platforms (e.g. Apple Silicon / MPS) we fall back to a pure-PyTorch version.
Semantics follow torch_cluster: for every point in `y`, up to
`max_num_neighbors` points in `x` (same batch, distance <= r) are returned,
taken in index order. Output row 0 indexes `y`, row 1 indexes `x`.
"""
from typing import Optional

import torch

try:
    from torch_cluster import radius as _tc_radius
    from torch_cluster import radius_graph as _tc_radius_graph
except ImportError:
    _tc_radius = None
    _tc_radius_graph = None

# max number of pairwise distances evaluated at once
_CHUNK_ELEMS = 1 << 24


def _radius_torch(x, y, r, batch_x, batch_y, max_num_neighbors, exclude_self=False):
    device = x.device
    if batch_x is None:
        batch_x = x.new_zeros(x.size(0), dtype=torch.long)
    if batch_y is None:
        batch_y = y.new_zeros(y.size(0), dtype=torch.long)
    batch_x = batch_x.long()
    batch_y = batch_y.long()

    rows, cols = [], []
    if x.numel() == 0 or y.numel() == 0:
        return torch.empty(2, 0, dtype=torch.long, device=device)

    # Group by batch; works for sorted or unsorted batch vectors.
    order_x = torch.argsort(batch_x, stable=True)
    order_y = torch.argsort(batch_y, stable=True)
    num_b = int(max(batch_x.max().item(), batch_y.max().item())) + 1
    ptr_x = torch.zeros(num_b + 1, dtype=torch.long, device=device)
    ptr_y = torch.zeros(num_b + 1, dtype=torch.long, device=device)
    count_x = torch.bincount(batch_x, minlength=num_b)
    count_y = torch.bincount(batch_y, minlength=num_b)
    ptr_x[1:] = torch.cumsum(count_x, 0)
    ptr_y[1:] = torch.cumsum(count_y, 0)
    r2 = r * r

    max_nx, max_ny = int(count_x.max().item()), int(count_y.max().item())
    if num_b * max_nx * max_ny <= _CHUNK_ELEMS:
        # many small batches (e.g. social attention): one padded dense pass,
        # avoiding a Python loop of tiny kernels (slow on GPU/MPS)
        def dense_index(order, batch, ptr, max_n):
            b_sorted = batch[order]
            slot = torch.arange(order.numel(), device=device) - ptr[b_sorted]
            idx = torch.full((num_b, max_n), -1, dtype=torch.long, device=device)
            idx[b_sorted, slot] = order
            return idx

        idx_x = dense_index(order_x, batch_x, ptr_x, max_nx)
        idx_y = dense_index(order_y, batch_y, ptr_y, max_ny)
        pos_x = x[idx_x.clamp(min=0)]
        pos_y = y[idx_y.clamp(min=0)]
        d2 = (pos_y[:, :, None, :] - pos_x[:, None, :, :]).pow(2).sum(-1)
        within = (d2 <= r2) & (idx_y[:, :, None] >= 0) & (idx_x[:, None, :] >= 0)
        if exclude_self:
            within &= idx_y[:, :, None] != idx_x[:, None, :]
        within &= torch.cumsum(within.int(), dim=2) <= max_num_neighbors
        b, iy, ix = within.nonzero(as_tuple=True)
        return torch.stack([idx_y[b, iy], idx_x[b, ix]], dim=0)

    ptr_x, ptr_y = ptr_x.tolist(), ptr_y.tolist()
    for b in range(num_b):
        xs, xe, ys, ye = ptr_x[b], ptr_x[b + 1], ptr_y[b], ptr_y[b + 1]
        if xe == xs or ye == ys:
            continue
        idx_x = order_x[xs:xe]
        pos_x = x[idx_x]
        step = max(1, _CHUNK_ELEMS // (xe - xs))
        for c in range(ys, ye, step):
            idx_y = order_y[c:min(c + step, ye)]
            d2 = (y[idx_y, None, :] - pos_x[None, :, :]).pow(2).sum(-1)
            within = d2 <= r2
            if exclude_self:
                within &= idx_y[:, None] != idx_x[None, :]
            # keep the first max_num_neighbors hits per y (in index order)
            within &= torch.cumsum(within.int(), dim=1) <= max_num_neighbors
            iy, ix = within.nonzero(as_tuple=True)
            rows.append(idx_y[iy])
            cols.append(idx_x[ix])

    if not rows:
        return torch.empty(2, 0, dtype=torch.long, device=device)
    return torch.stack([torch.cat(rows), torch.cat(cols)], dim=0)


def radius(x: torch.Tensor, y: torch.Tensor, r: float,
           batch_x: Optional[torch.Tensor] = None,
           batch_y: Optional[torch.Tensor] = None,
           max_num_neighbors: int = 32) -> torch.Tensor:
    if _tc_radius is not None and x.device.type in ('cpu', 'cuda'):
        return _tc_radius(x=x, y=y, r=r, batch_x=batch_x, batch_y=batch_y,
                          max_num_neighbors=max_num_neighbors)
    return _radius_torch(x, y, r, batch_x, batch_y, max_num_neighbors)


def radius_graph(x: torch.Tensor, r: float,
                 batch: Optional[torch.Tensor] = None,
                 loop: bool = False,
                 max_num_neighbors: int = 32) -> torch.Tensor:
    if _tc_radius_graph is not None and x.device.type in ('cpu', 'cuda'):
        return _tc_radius_graph(x=x, r=r, batch=batch, loop=loop,
                                max_num_neighbors=max_num_neighbors)
    # torch_cluster (flow='source_to_target') returns [source(nbr), target(center)]
    edges = _radius_torch(x, x, r, batch, batch, max_num_neighbors, exclude_self=not loop)
    return edges.flip(0)
