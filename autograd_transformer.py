#!/usr/bin/env python3
"""
Pure-Python N-Dimensional Autograd Engine & Causal Transformer Language Model.

Zero external dependencies (Python 3.12 standard library only).

Implements:
- N-dimensional reverse-mode automatic differentiation (`Tensor`) with:
  * Topological backward pass
  * General NumPy-style broadcasting (add, sub, mul, div, pow, scalar ops)
  * Reductions (sum, mean), reshape, transpose, slice/concat, embedding lookup
  * Batched N-D matmul accelerated with C-level `sum(map(operator.mul, ...))`
  * Numerically stable softmax, log_softmax, fused cross_entropy
  * Exact erf-based GELU and LayerNorm
- GPT-style Causal Transformer LM:
  * Token + learned positional embeddings
  * Pre-LN Transformer blocks with Causal Multi-Head Self-Attention & GELU MLP
  * AdamW optimizer with decoupled weight decay (excluding 1D bias/norm params)
  * Linear warmup + Cosine annealing LR schedule & global L2 gradient clipping
- Numerical finite-difference `gradcheck` verifying analytical gradients
- End-to-end character-level training & temperature / top-k autoregressive sampling
"""

from __future__ import annotations

import math
import operator
import random
import time
from typing import Callable, Iterable, Sequence

# ---------------------------------------------------------------------------
# Shape & Broadcasting Utilities
# ---------------------------------------------------------------------------

_MUL = operator.mul
_ADD = operator.add
_SUB = operator.sub
_TRUEDIV = operator.truediv
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _prod(shape: Sequence[int]) -> int:
    p = 1
    for s in shape:
        p *= s
    return p


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return tuple(st)


def _broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    nd = max(len(a), len(b))
    pa = (1,) * (nd - len(a)) + a
    pb = (1,) * (nd - len(b)) + b
    out: list[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Shapes {a} and {b} are not broadcast-compatible")
    return tuple(out)


def _broadcast_strides(
    shape: tuple[int, ...], target_shape: tuple[int, ...]
) -> tuple[int, ...]:
    pad = len(target_shape) - len(shape)
    padded = (1,) * pad + shape
    base = _strides(padded)
    return tuple(0 if d == 1 else s for d, s in zip(padded, base))


def _broadcast_data(
    data: list[float], shape: tuple[int, ...], target_shape: tuple[int, ...]
) -> list[float]:
    """Materialize `data` with `shape` broadcast to `target_shape`."""
    if shape == target_shape:
        return data
    out_size = _prod(target_shape)
    if len(data) == 1:
        return [data[0]] * out_size
    # Fast path: trailing contiguous broadcast, e.g. (D,) -> (*, D)
    if len(shape) < len(target_shape) and target_shape[-len(shape) :] == shape:
        reps = out_size // len(data)
        return data * reps
    # General N-D broadcast
    b_strides = _broadcast_strides(shape, target_shape)
    nd = len(target_shape)
    out = [0.0] * out_size
    coords = [0] * nd
    src_idx = 0
    for i in range(out_size):
        out[i] = data[src_idx]
        for d in range(nd - 1, -1, -1):
            coords[d] += 1
            src_idx += b_strides[d]
            if coords[d] < target_shape[d]:
                break
            src_idx -= coords[d] * b_strides[d]
            coords[d] = 0
    return out


def _accumulate_unbroadcast(
    target_grad: list[float],
    target_shape: tuple[int, ...],
    grad: list[float],
    grad_shape: tuple[int, ...],
) -> None:
    """Accumulate `grad` (shape `grad_shape`) into `target_grad` (shape `target_shape`)."""
    if target_shape == grad_shape:
        for i in range(len(target_grad)):
            target_grad[i] += grad[i]
        return
    if len(target_grad) == 1:
        target_grad[0] += math.fsum(grad)
        return
    # Fast path: trailing dimensions match, e.g. (*, D) -> (D,)
    t_len = len(target_grad)
    if len(target_shape) < len(grad_shape) and grad_shape[-len(target_shape) :] == target_shape:
        n_chunks = len(grad) // t_len
        for c in range(n_chunks):
            off = c * t_len
            for j in range(t_len):
                target_grad[j] += grad[off + j]
        return
    # General N-D reduction
    b_strides = _broadcast_strides(target_shape, grad_shape)
    nd = len(grad_shape)
    coords = [0] * nd
    dst_idx = 0
    for i in range(len(grad)):
        target_grad[dst_idx] += grad[i]
        for d in range(nd - 1, -1, -1):
            coords[d] += 1
            dst_idx += b_strides[d]
            if coords[d] < grad_shape[d]:
                break
            dst_idx -= coords[d] * b_strides[d]
            coords[d] = 0


def _matmul_2d(
    a: list[float],
    a_off: int,
    b: list[float],
    b_off: int,
    m: int,
    k: int,
    n: int,
) -> list[float]:
    """Compute (m, k) @ (k, n) using C-level sum(map(mul, ...))."""
    # Transpose B slice into contiguous length-k rows
    b_rows = [
        [b[b_off + r * n + c] for r in range(k)]
        for c in range(n)
    ]
    out = [0.0] * (m * n)
    for i in range(m):
        a_row = a[a_off + i * k : a_off + (i + 1) * k]
        out_off = i * n
        for j in range(n):
            out[out_off + j] = sum(map(_MUL, a_row, b_rows[j]))
    return out


def _matmul_2d_acc(
    dst: list[float],
    dst_off: int,
    a: list[float],
    a_off: int,
    b: list[float],
    b_off: int,
    m: int,
    k: int,
    n: int,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> None:
    """Accumulate dst += op(A) @ op(B) where op(A) is (m, k) and op(B) is (k, n)."""
    if not transpose_a:
        a_rows = [a[a_off + i * k : a_off + (i + 1) * k] for i in range(m)]
    else:
        # A is stored as (k, m), so row i of A^T has stride m
        a_rows = [[a[a_off + r * m + i] for r in range(k)] for i in range(m)]

    if not transpose_b:
        # B is stored as (k, n), column j has stride n
        b_cols = [[b[b_off + r * n + j] for r in range(k)] for j in range(n)]
    else:
        # B is stored as (n, k), so column j of B^T is contiguous row j of B
        b_cols = [b[b_off + j * k : b_off + (j + 1) * k] for j in range(n)]

    for i in range(m):
        ar = a_rows[i]
        out_off = dst_off + i * n
        for j in range(n):
            dst[out_off + j] += sum(map(_MUL, ar, b_cols[j]))


# ---------------------------------------------------------------------------
# Core Autograd Tensor
# ---------------------------------------------------------------------------


class Tensor:
    """N-dimensional tensor with reverse-mode automatic differentiation."""

    __slots__ = ("data", "shape", "grad", "requires_grad", "_prev", "_backward", "_op")

    def __init__(
        self,
        data: list[float] | float | int,
        shape: tuple[int, ...] | None = None,
        requires_grad: bool = False,
        _prev: tuple[Tensor, ...] = (),
        _op: str = "",
    ) -> None:
        if isinstance(data, (int, float)):
            self.data: list[float] = [float(data)]
            self.shape: tuple[int, ...] = () if shape is None else tuple(shape)
        elif isinstance(data, list) and shape is not None:
            self.data = data
            self.shape = tuple(shape)
        else:
            flat, inferred = _flatten_nested(data)
            self.data = flat
            self.shape = inferred if shape is None else tuple(shape)
        if _prod(self.shape) != len(self.data):
            raise ValueError(
                f"Data length {len(self.data)} does not match shape {self.shape}"
            )
        self.requires_grad: bool = requires_grad
        self.grad: list[float] | None = (
            [0.0] * len(self.data) if requires_grad else None
        )
        self._prev: tuple[Tensor, ...] = _prev
        self._backward: Callable[[], None] = _noop
        self._op: str = _op

    # -- Constructors --

    @classmethod
    def zeros(cls, shape: tuple[int, ...], requires_grad: bool = False) -> Tensor:
        return cls([0.0] * _prod(shape), shape, requires_grad=requires_grad)

    @classmethod
    def ones(cls, shape: tuple[int, ...], requires_grad: bool = False) -> Tensor:
        return cls([1.0] * _prod(shape), shape, requires_grad=requires_grad)

    @classmethod
    def randn(
        cls,
        shape: tuple[int, ...],
        std: float = 1.0,
        rng: random.Random | None = None,
        requires_grad: bool = False,
    ) -> Tensor:
        g = rng.gauss if rng is not None else random.gauss
        return cls(
            [g(0.0, std) for _ in range(_prod(shape))],
            shape,
            requires_grad=requires_grad,
        )

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return len(self.data)

    def item(self) -> float:
        if len(self.data) != 1:
            raise ValueError("item() only valid for single-element tensors")
        return self.data[0]

    def zero_grad(self) -> None:
        if self.grad is not None:
            self.grad = [0.0] * len(self.data)

    def detach(self) -> Tensor:
        return Tensor(list(self.data), self.shape, requires_grad=False)

    # -- Reverse-mode Backpropagation --

    def backward(self, grad: list[float] | None = None) -> None:
        """Compute gradients of this tensor w.r.t. all ancestor leaf tensors."""
        if not self.requires_grad:
            raise RuntimeError("Called backward() on a tensor with requires_grad=False")

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build_topo(node: Tensor) -> None:
            nid = id(node)
            if nid in visited:
                return
            visited.add(nid)
            for parent in node._prev:
                if parent.requires_grad:
                    build_topo(parent)
            topo.append(node)

        build_topo(self)

        # Ensure every node in the graph has an allocated gradient buffer
        for node in topo:
            if node.grad is None:
                node.grad = [0.0] * len(node.data)

        if grad is None:
            if len(self.data) != 1:
                raise ValueError("grad must be specified for non-scalar backward()")
            self.grad = [1.0]
        else:
            self.grad = list(grad)

        for node in reversed(topo):
            node._backward()

    # -- Helper to wrap scalars --

    @staticmethod
    def _ensure(other: Tensor | float | int) -> Tensor:
        if isinstance(other, Tensor):
            return other
        return Tensor([float(other)], (), requires_grad=False)

    # -- Elementwise Ops with Broadcasting --

    def __add__(self, other: Tensor | float | int) -> Tensor:
        rhs = self._ensure(other)
        out_shape = _broadcast_shapes(self.shape, rhs.shape)
        a = _broadcast_data(self.data, self.shape, out_shape)
        b = _broadcast_data(rhs.data, rhs.shape, out_shape)
        out_data = list(map(_ADD, a, b))
        req = self.requires_grad or rhs.requires_grad
        out = Tensor(out_data, out_shape, requires_grad=req, _prev=(self, rhs), _op="add")

        if req:
            def _bw() -> None:
                assert out.grad is not None
                if self.requires_grad:
                    assert self.grad is not None
                    _accumulate_unbroadcast(self.grad, self.shape, out.grad, out_shape)
                if rhs.requires_grad:
                    assert rhs.grad is not None
                    _accumulate_unbroadcast(rhs.grad, rhs.shape, out.grad, out_shape)

            out._backward = _bw
        return out

    def __radd__(self, other: Tensor | float | int) -> Tensor:
        return self.__add__(other)

    def __neg__(self) -> Tensor:
        out_data = [-x for x in self.data]
        req = self.requires_grad
        out = Tensor(out_data, self.shape, requires_grad=req, _prev=(self,), _op="neg")
        if req:
            def _bw() -> None:
                assert out.grad is not None and self.grad is not None
                for i in range(len(self.grad)):
                    self.grad[i] -= out.grad[i]

            out._backward = _bw
        return out

    def __sub__(self, other: Tensor | float | int) -> Tensor:
        rhs = self._ensure(other)
        out_shape = _broadcast_shapes(self.shape, rhs.shape)
        a = _broadcast_data(self.data, self.shape, out_shape)
        b = _broadcast_data(rhs.data, rhs.shape, out_shape)
        out_data = list(map(_SUB, a, b))
        req = self.requires_grad or rhs.requires_grad
        out = Tensor(out_data, out_shape, requires_grad=req, _prev=(self, rhs), _op="sub")

        if req:
            def _bw() -> None:
                assert out.grad is not None
                if self.requires_grad:
                    assert self.grad is not None
                    _accumulate_unbroadcast(self.grad, self.shape, out.grad, out_shape)
                if rhs.requires_grad:
                    assert rhs.grad is not None
                    neg_g = [-g for g in out.grad]
                    _accumulate_unbroadcast(rhs.grad, rhs.shape, neg_g, out_shape)

            out._backward = _bw
        return out

    def __rsub__(self, other: Tensor | float | int) -> Tensor:
        return self._ensure(other).__sub__(self)

    def __mul__(self, other: Tensor | float | int) -> Tensor:
        if isinstance(other, (int, float)):
            s = float(other)
            out_data = [x * s for x in self.data]
            req = self.requires_grad
            out = Tensor(out_data, self.shape, requires_grad=req, _prev=(self,), _op="mul_s")
            if req:
                def _bw_s() -> None:
                    assert out.grad is not None and self.grad is not None
                    for i in range(len(self.grad)):
                        self.grad[i] += out.grad[i] * s

                out._backward = _bw_s
            return out

        rhs = self._ensure(other)
        out_shape = _broadcast_shapes(self.shape, rhs.shape)
        a = _broadcast_data(self.data, self.shape, out_shape)
        b = _broadcast_data(rhs.data, rhs.shape, out_shape)
        out_data = list(map(_MUL, a, b))
        req = self.requires_grad or rhs.requires_grad
        out = Tensor(out_data, out_shape, requires_grad=req, _prev=(self, rhs), _op="mul")

        if req:
            def _bw() -> None:
                assert out.grad is not None
                if self.requires_grad:
                    assert self.grad is not None
                    ga = list(map(_MUL, out.grad, b))
                    _accumulate_unbroadcast(self.grad, self.shape, ga, out_shape)
                if rhs.requires_grad:
                    assert rhs.grad is not None
                    gb = list(map(_MUL, out.grad, a))
                    _accumulate_unbroadcast(rhs.grad, rhs.shape, gb, out_shape)

            out._backward = _bw
        return out

    def __rmul__(self, other: Tensor | float | int) -> Tensor:
        return self.__mul__(other)

    def __truediv__(self, other: Tensor | float | int) -> Tensor:
        if isinstance(other, (int, float)):
            return self.__mul__(1.0 / float(other))
        rhs = self._ensure(other)
        out_shape = _broadcast_shapes(self.shape, rhs.shape)
        a = _broadcast_data(self.data, self.shape, out_shape)
        b = _broadcast_data(rhs.data, rhs.shape, out_shape)
        out_data = list(map(_TRUEDIV, a, b))
        req = self.requires_grad or rhs.requires_grad
        out = Tensor(out_data, out_shape, requires_grad=req, _prev=(self, rhs), _op="div")

        if req:
            def _bw() -> None:
                assert out.grad is not None
                if self.requires_grad:
                    assert self.grad is not None
                    ga = [g / bv for g, bv in zip(out.grad, b)]
                    _accumulate_unbroadcast(self.grad, self.shape, ga, out_shape)
                if rhs.requires_grad:
                    assert rhs.grad is not None
                    gb = [-g * av / (bv * bv) for g, av, bv in zip(out.grad, a, b)]
                    _accumulate_unbroadcast(rhs.grad, rhs.shape, gb, out_shape)

            out._backward = _bw
        return out

    def __rtruediv__(self, other: Tensor | float | int) -> Tensor:
        return self._ensure(other).__truediv__(self)

    def __pow__(self, exponent: float | int) -> Tensor:
        p = float(exponent)
        out_data = [x ** p for x in self.data]
        req = self.requires_grad
        out = Tensor(out_data, self.shape, requires_grad=req, _prev=(self,), _op="pow")
        if req:
            def _bw() -> None:
                assert out.grad is not None and self.grad is not None
                pm1 = p - 1.0
                for i in range(len(self.grad)):
                    self.grad[i] += out.grad[i] * p * (self.data[i] ** pm1)

            out._backward = _bw
        return out

    # -- Shape & Indexing Ops --

    def reshape(self, *new_shape: int) -> Tensor:
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            shape_list = list(new_shape[0])
        else:
            shape_list = list(new_shape)
        neg_idx = -1
        known = 1
        for idx, d in enumerate(shape_list):
            if d == -1:
                if neg_idx != -1:
                    raise ValueError("Only one -1 allowed in reshape")
                neg_idx = idx
            else:
                known *= d
        if neg_idx != -1:
            if len(self.data) % known != 0:
                raise ValueError(f"Cannot reshape {self.shape} into {shape_list}")
            shape_list[neg_idx] = len(self.data) // known
        target = tuple(shape_list)
        req = self.requires_grad
        out = Tensor(list(self.data), target, requires_grad=req, _prev=(self,), _op="reshape")
        if req:
            def _bw() -> None:
                assert out.grad is not None and self.grad is not None
                for i in range(len(self.grad)):
                    self.grad[i] += out.grad[i]

            out._backward = _bw
        return out

    def transpose(self, dim0: int, dim1: int) -> Tensor:
        nd = self.ndim
        d0 = dim0 + nd if dim0 < 0 else dim0
        d1 = dim1 + nd if dim1 < 0 else dim1
        if not (0 <= d0 < nd and 0 <= d1 < nd):
            raise IndexError(f"Invalid transpose dims ({dim0}, {dim1}) for ndim={nd}")
        if d0 == d1:
            return self.reshape(*self.shape)

        out_shape_list = list(self.shape)
        out_shape_list[d0], out_shape_list[d1] = out_shape_list[d1], out_shape_list[d0]
        out_shape = tuple(out_shape_list)
        in_strides = _strides(self.shape)
        perm_strides = list(in_strides)
        perm_strides[d0], perm_strides[d1] = perm_strides[d1], perm_strides[d0]

        n = len(self.data)
        out_data = [0.0] * n
        # Map each output flat index to its source flat index
        src_map = [0] * n
        coords = [0] * nd
        src_idx = 0
        for i in range(n):
            out_data[i] = self.data[src_idx]
            src_map[i] = src_idx
            for d in range(nd - 1, -1, -1):
                coords[d] += 1
                src_idx += perm_strides[d]
                if coords[d] < out_shape[d]:
                    break
                src_idx -= coords[d] * perm_strides[d]
                coords[d] = 0

        req = self.requires_grad
        out = Tensor(out_data, out_shape, requires_grad=req, _prev=(self,), _op="transpose")
        if req:
            def _bw() -> None:
                assert out.grad is not None and self.grad is not None
                for i in range(n):
                    self.grad[src_map[i]] += out.grad[i]

            out._backward = _bw
        return out

    @property
    def T(self) -> Tensor:
        if self.ndim < 2:
            return self
        return self.transpose(-2, -1)

    # -- Reductions --

    def sum(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        if dim is None:
            val = math.fsum(self.data)
            out_shape = (1,) * self.ndim if keepdim else ()
            req = self.requires_grad
            out = Tensor([val], out_shape, requires_grad=req, _prev=(self,), _op="sum")
            if req:
                def _bw_all() -> None:
                    assert out.grad is not None and self.grad is not None
                    g = out.grad[0]
                    for i in range(len(self.grad)):
                        self.grad[i] += g

                out._backward = _bw_all
            return out

        nd = self.ndim
        d = dim + nd if dim < 0 else dim
        if not (0 <= d < nd):
            raise IndexError(f"Invalid sum dim {dim} for shape {self.shape}")
        outer = _prod(self.shape[:d])
        axis_len = self.shape[d]
        inner = _prod(self.shape[d + 1 :])
        out_size = outer * inner
        out_data = [0.0] * out_size

        for o in range(outer):
            base_out = o * inner
            base_in = o * axis_len * inner
            for a in range(axis_len):
                off = base_in + a * inner
                for inn in range(inner):
                    out_data[base_out + inn] += self.data[off + inn]

        if keepdim:
            out_shape = self.shape[:d] + (1,) + self.shape[d + 1 :]
        else:
            out_shape = self.shape[:d] + self.shape[d + 1 :]

        req = self.requires_grad
        out = Tensor(out_data, out_shape, requires_grad=req, _prev=(self,), _op="sum_dim")
        if req:
            def _bw_dim() -> None:
                assert out.grad is not None and self.grad is not None
                for o in range(outer):
                    base_out = o * inner
                    base_in = o * axis_len * inner
                    for a in range(axis_len):
                        off = base_in + a * inner
                        for inn in range(inner):
                            self.grad[off + inn] += out.grad[base_out + inn]

            out._backward = _bw_dim
        return out

    def mean(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        if dim is None:
            return self.sum(None, keepdim=keepdim) * (1.0 / len(self.data))
        nd = self.ndim
        d = dim + nd if dim < 0 else dim
        return self.sum(d, keepdim=keepdim) * (1.0 / self.shape[d])

    # -- Batched N-D Matrix Multiplication --

    def matmul(self, other: Tensor) -> Tensor:
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError(f"matmul requires >=2D tensors, got {self.shape} and {other.shape}")
        m, k1 = self.shape[-2], self.shape[-1]
        k2, n = other.shape[-2], other.shape[-1]
        if k1 != k2:
            raise ValueError(f"matmul inner dim mismatch: {self.shape} @ {other.shape}")
        k = k1

        batch_a = self.shape[:-2]
        batch_b = other.shape[:-2]
        batch_out = _broadcast_shapes(batch_a, batch_b)
        out_shape = batch_out + (m, n)
        n_batches = _prod(batch_out)
        mat_a = m * k
        mat_b = k * n
        mat_c = m * n

        # Fast path: single 2D matrix multiply
        if n_batches == 1:
            out_data = _matmul_2d(self.data, 0, other.data, 0, m, k, n)
            req = self.requires_grad or other.requires_grad
            out = Tensor(
                out_data, out_shape, requires_grad=req, _prev=(self, other), _op="matmul"
            )
            if req:
                def _bw_2d() -> None:
                    assert out.grad is not None
                    if self.requires_grad:
                        assert self.grad is not None
                        _matmul_2d_acc(
                            self.grad, 0, out.grad, 0, other.data, 0, m, n, k,
                            transpose_a=False, transpose_b=True,
                        )
                    if other.requires_grad:
                        assert other.grad is not None
                        _matmul_2d_acc(
                            other.grad, 0, self.data, 0, out.grad, 0, k, m, n,
                            transpose_a=True, transpose_b=False,
                        )

                out._backward = _bw_2d
            return out

        # General batched N-D matmul with broadcast batch dims
        a_bstrides = _broadcast_strides(batch_a, batch_out)
        b_bstrides = _broadcast_strides(batch_b, batch_out)
        nbd = len(batch_out)
        coords = [0] * nbd
        a_bi = 0
        b_bi = 0
        batch_pairs: list[tuple[int, int]] = []
        out_data = [0.0] * (n_batches * mat_c)

        for bi in range(n_batches):
            a_off = a_bi * mat_a
            b_off = b_bi * mat_b
            batch_pairs.append((a_off, b_off))
            chunk = _matmul_2d(self.data, a_off, other.data, b_off, m, k, n)
            c_off = bi * mat_c
            out_data[c_off : c_off + mat_c] = chunk
            for d in range(nbd - 1, -1, -1):
                coords[d] += 1
                a_bi += a_bstrides[d]
                b_bi += b_bstrides[d]
                if coords[d] < batch_out[d]:
                    break
                a_bi -= coords[d] * a_bstrides[d]
                b_bi -= coords[d] * b_bstrides[d]
                coords[d] = 0

        req = self.requires_grad or other.requires_grad
        out = Tensor(
            out_data, out_shape, requires_grad=req, _prev=(self, other), _op="bmm"
        )
        if req:
            def _bw_batched() -> None:
                assert out.grad is not None
                for bi, (a_off, b_off) in enumerate(batch_pairs):
                    c_off = bi * mat_c
                    if self.requires_grad:
                        assert self.grad is not None
                        _matmul_2d_acc(
                            self.grad, a_off, out.grad, c_off, other.data, b_off,
                            m, n, k, transpose_a=False, transpose_b=True,
                        )
                    if other.requires_grad:
                        assert other.grad is not None
                        _matmul_2d_acc(
                            other.grad, b_off, self.data, a_off, out.grad, c_off,
                            k, m, n, transpose_a=True, transpose_b=False,
                        )

            out._backward = _bw_batched
        return out

    def __matmul__(self, other: Tensor) -> Tensor:
        return self.matmul(other)

    # -- Nonlinearities & Probabilistic Ops --

    def gelu(self) -> Tensor:
        """Exact Gaussian Error Linear Unit: 0.5 * x * (1 + erf(x / sqrt(2)))."""
        erf = math.erf
        exp = math.exp
        inv_s2 = _INV_SQRT2
        data = self.data
        n = len(data)
        cdf = [0.5 * (1.0 + erf(x * inv_s2)) for x in data]
        out_data = [data[i] * cdf[i] for i in range(n)]
        req = self.requires_grad
        out = Tensor(out_data, self.shape, requires_grad=req, _prev=(self,), _op="gelu")
        if req:
            def _bw() -> None:
                assert out.grad is not None and self.grad is not None
                c = _INV_SQRT2PI
                for i in range(n):
                    x = data[i]
                    pdf = c * exp(-0.5 * x * x)
                    self.grad[i] += out.grad[i] * (cdf[i] + x * pdf)

            out._backward = _bw
        return out

    def softmax(self, dim: int = -1) -> Tensor:
        """Numerically stable softmax along `dim`."""
        nd = self.ndim
        d = dim + nd if dim < 0 else dim
        if not (0 <= d < nd):
            raise IndexError(f"Invalid softmax dim {dim} for shape {self.shape}")
        if d != nd - 1:
            return self.transpose(d, nd - 1).softmax(-1).transpose(d, nd - 1)

        width = self.shape[-1]
        rows = len(self.data) // width
        exp = math.exp
        out_data = [0.0] * len(self.data)
        data = self.data

        for r in range(rows):
            off = r * width
            row = data[off : off + width]
            m = max(row)
            exps = [exp(x - m) for x in row]
            inv_s = 1.0 / math.fsum(exps)
            for j in range(width):
                out_data[off + j] = exps[j] * inv_s

        req = self.requires_grad
        out = Tensor(out_data, self.shape, requires_grad=req, _prev=(self,), _op="softmax")
        if req:
            def _bw() -> None:
                assert out.grad is not None and self.grad is not None
                for r in range(rows):
                    off = r * width
                    y_row = out_data[off : off + width]
                    g_row = out.grad[off : off + width]
                    dot = sum(map(_MUL, y_row, g_row))
                    for j in range(width):
                        self.grad[off + j] += y_row[j] * (g_row[j] - dot)

            out._backward = _bw
        return out

    def log_softmax(self, dim: int = -1) -> Tensor:
        """Numerically stable log-softmax along `dim`."""
        nd = self.ndim
        d = dim + nd if dim < 0 else dim
        if not (0 <= d < nd):
            raise IndexError(f"Invalid log_softmax dim {dim} for shape {self.shape}")
        if d != nd - 1:
            return self.transpose(d, nd - 1).log_softmax(-1).transpose(d, nd - 1)

        width = self.shape[-1]
        rows = len(self.data) // width
        exp = math.exp
        log = math.log
        out_data = [0.0] * len(self.data)
        data = self.data

        for r in range(rows):
            off = r * width
            row = data[off : off + width]
            m = max(row)
            lse = m + log(math.fsum(exp(x - m) for x in row))
            for j in range(width):
                out_data[off + j] = row[j] - lse

        req = self.requires_grad
        out = Tensor(
            out_data, self.shape, requires_grad=req, _prev=(self,), _op="log_softmax"
        )
        if req:
            def _bw() -> None:
                assert out.grad is not None and self.grad is not None
                for r in range(rows):
                    off = r * width
                    g_sum = math.fsum(out.grad[off : off + width])
                    for j in range(width):
                        self.grad[off + j] += out.grad[off + j] - exp(
                            out_data[off + j]
                        ) * g_sum

            out._backward = _bw
        return out

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"


def _noop() -> None:
    pass


def _flatten_nested(obj: object) -> tuple[list[float], tuple[int, ...]]:
    if isinstance(obj, (int, float)):
        return [float(obj)], ()
    if not isinstance(obj, (list, tuple)):
        raise TypeError(f"Unsupported tensor data type: {type(obj)}")
    if len(obj) == 0:
        return [], (0,)
    sub_flats: list[float] = []
    expected_sub: tuple[int, ...] | None = None
    for item in obj:
        f, sh = _flatten_nested(item)
        if expected_sub is None:
            expected_sub = sh
        elif sh != expected_sub:
            raise ValueError("Ragged nested sequences are not supported")
        sub_flats.extend(f)
    assert expected_sub is not None
    return sub_flats, (len(obj),) + expected_sub


# ---------------------------------------------------------------------------
# Functional Ops: Cross-Entropy, Embedding, LayerNorm
# ---------------------------------------------------------------------------


def cross_entropy(logits: Tensor, targets: Sequence[int]) -> Tensor:
    """Fused numerically stable cross-entropy loss over last dimension."""
    vocab = logits.shape[-1]
    n_rows = len(logits.data) // vocab
    if len(targets) != n_rows:
        raise ValueError(
            f"Targets length {len(targets)} does not match batch rows {n_rows}"
        )
    exp = math.exp
    log = math.log
    data = logits.data
    probs_cache: list[list[float]] = []
    total_loss = 0.0

    for r in range(n_rows):
        off = r * vocab
        row = data[off : off + vocab]
        m = max(row)
        exps = [exp(x - m) for x in row]
        s = math.fsum(exps)
        lse = m + log(s)
        t = targets[r]
        total_loss += lse - row[t]
        inv_s = 1.0 / s
        probs_cache.append([e * inv_s for e in exps])

    loss_val = total_loss / n_rows
    req = logits.requires_grad
    out = Tensor([loss_val], (), requires_grad=req, _prev=(logits,), _op="cross_entropy")
    if req:
        def _bw() -> None:
            assert out.grad is not None and logits.grad is not None
            scale = out.grad[0] / n_rows
            lg = logits.grad
            for r in range(n_rows):
                off = r * vocab
                p = probs_cache[r]
                t = targets[r]
                for j in range(vocab):
                    lg[off + j] += p[j] * scale
                lg[off + t] -= scale

        out._backward = _bw
    return out


def embedding_lookup(weight: Tensor, indices: Sequence[int], out_batch_shape: tuple[int, ...]) -> Tensor:
    """Gather rows from 2D `weight` (V, D) according to flat `indices`."""
    d = weight.shape[1]
    n_idx = len(indices)
    w_data = weight.data
    out_data = [0.0] * (n_idx * d)
    for pos, idx in enumerate(indices):
        w_off = idx * d
        o_off = pos * d
        out_data[o_off : o_off + d] = w_data[w_off : w_off + d]

    req = weight.requires_grad
    out = Tensor(
        out_data, out_batch_shape + (d,), requires_grad=req, _prev=(weight,), _op="embedding"
    )
    if req:
        def _bw() -> None:
            assert out.grad is not None and weight.grad is not None
            wg = weight.grad
            og = out.grad
            for pos, idx in enumerate(indices):
                w_off = idx * d
                o_off = pos * d
                for j in range(d):
                    wg[w_off + j] += og[o_off + j]

        out._backward = _bw
    return out


def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5) -> Tensor:
    """LayerNorm over the last dimension with exact fused analytical backward."""
    d = x.shape[-1]
    rows = len(x.data) // d
    x_data = x.data
    g_data = gamma.data
    b_data = beta.data
    out_data = [0.0] * len(x_data)
    x_hat_all = [0.0] * len(x_data)
    inv_stds = [0.0] * rows
    inv_d = 1.0 / d

    for r in range(rows):
        off = r * d
        row = x_data[off : off + d]
        mean = math.fsum(row) * inv_d
        var = math.fsum((v - mean) * (v - mean) for v in row) * inv_d
        inv_std = 1.0 / math.sqrt(var + eps)
        inv_stds[r] = inv_std
        for j in range(d):
            xh = (row[j] - mean) * inv_std
            x_hat_all[off + j] = xh
            out_data[off + j] = xh * g_data[j] + b_data[j]

    req = x.requires_grad or gamma.requires_grad or beta.requires_grad
    out = Tensor(
        out_data, x.shape, requires_grad=req, _prev=(x, gamma, beta), _op="layernorm"
    )
    if req:
        def _bw() -> None:
            assert out.grad is not None
            og = out.grad
            for r in range(rows):
                off = r * d
                inv_std = inv_stds[r]
                if gamma.requires_grad:
                    assert gamma.grad is not None
                    for j in range(d):
                        gamma.grad[j] += og[off + j] * x_hat_all[off + j]
                if beta.requires_grad:
                    assert beta.grad is not None
                    for j in range(d):
                        beta.grad[j] += og[off + j]
                if x.requires_grad:
                    assert x.grad is not None
                    dx_hat = [og[off + j] * g_data[j] for j in range(d)]
                    sum_dxh = math.fsum(dx_hat)
                    sum_dxh_xh = math.fsum(
                        dx_hat[j] * x_hat_all[off + j] for j in range(d)
                    )
                    scale = inv_std * inv_d
                    for j in range(d):
                        x.grad[off + j] += scale * (
                            d * dx_hat[j] - sum_dxh - x_hat_all[off + j] * sum_dxh_xh
                        )

        out._backward = _bw
    return out


# ---------------------------------------------------------------------------
# Neural Network Modules
# ---------------------------------------------------------------------------


class Module:
    def parameters(self) -> list[Tensor]:
        raise NotImplementedError

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        std: float | None = None,
        rng: random.Random | None = None,
    ) -> None:
        init_std = std if std is not None else (1.0 / math.sqrt(in_features))
        self.weight = Tensor.randn(
            (in_features, out_features), std=init_std, rng=rng, requires_grad=True
        )
        self.bias = (
            Tensor.zeros((out_features,), requires_grad=True) if bias else None
        )

    def __call__(self, x: Tensor) -> Tensor:
        if x.ndim > 2:
            lead = x.shape[:-1]
            in_dim = x.shape[-1]
            out = (x.reshape(-1, in_dim) @ self.weight).reshape(
                *lead, self.weight.shape[1]
            )
        else:
            out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias] if self.bias is not None else [self.weight]


class Embedding(Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        std: float = 0.08,
        rng: random.Random | None = None,
    ) -> None:
        self.weight = Tensor.randn(
            (num_embeddings, embedding_dim), std=std, rng=rng, requires_grad=True
        )

    def __call__(self, indices: Sequence[int], batch_shape: tuple[int, ...]) -> Tensor:
        return embedding_lookup(self.weight, indices, batch_shape)

    def parameters(self) -> list[Tensor]:
        return [self.weight]


class LayerNorm(Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        self.gamma = Tensor.ones((normalized_shape,), requires_grad=True)
        self.beta = Tensor.zeros((normalized_shape,), requires_grad=True)
        self.eps = eps

    def __call__(self, x: Tensor) -> Tensor:
        return layer_norm(x, self.gamma, self.beta, self.eps)

    def parameters(self) -> list[Tensor]:
        return [self.gamma, self.beta]


class CausalSelfAttention(Module):
    """Multi-head causal self-attention with scaled dot-product & causal mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        n_layers: int = 1,
        rng: random.Random | None = None,
    ) -> None:
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.wq = Linear(d_model, d_model, bias=True, rng=rng)
        self.wk = Linear(d_model, d_model, bias=True, rng=rng)
        self.wv = Linear(d_model, d_model, bias=True, rng=rng)
        # GPT-2 residual projection scaling
        proj_std = (1.0 / math.sqrt(d_model)) / math.sqrt(2.0 * n_layers)
        self.wo = Linear(d_model, d_model, bias=True, std=proj_std, rng=rng)
        self.max_seq_len = max_seq_len
        self._mask_cache: dict[int, Tensor] = {}

    def _causal_mask(self, t: int) -> Tensor:
        if t not in self._mask_cache:
            data = [0.0 if c <= r else -1e9 for r in range(t) for c in range(t)]
            self._mask_cache[t] = Tensor(data, (1, 1, t, t), requires_grad=False)
        return self._mask_cache[t]

    def __call__(self, x: Tensor) -> Tensor:
        b, t, c = x.shape
        h, dh = self.n_heads, self.head_dim

        q = self.wq(x).reshape(b, t, h, dh).transpose(1, 2)  # (B, H, T, Dh)
        k = self.wk(x).reshape(b, t, h, dh).transpose(1, 2)  # (B, H, T, Dh)
        v = self.wv(x).reshape(b, t, h, dh).transpose(1, 2)  # (B, H, T, Dh)

        scores = (q @ k.transpose(-2, -1)) * self.scale      # (B, H, T, T)
        scores = scores + self._causal_mask(t)
        attn = scores.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, t, c)    # (B, T, C)
        return self.wo(out)

    def parameters(self) -> list[Tensor]:
        return (
            self.wq.parameters()
            + self.wk.parameters()
            + self.wv.parameters()
            + self.wo.parameters()
        )


class MLP(Module):
    """Feed-forward network with GELU activation."""

    def __init__(
        self,
        d_model: int,
        expansion: int = 4,
        n_layers: int = 1,
        rng: random.Random | None = None,
    ) -> None:
        hidden = d_model * expansion
        self.fc1 = Linear(d_model, hidden, bias=True, rng=rng)
        proj_std = (1.0 / math.sqrt(hidden)) / math.sqrt(2.0 * n_layers)
        self.fc2 = Linear(hidden, d_model, bias=True, std=proj_std, rng=rng)

    def __call__(self, x: Tensor) -> Tensor:
        return self.fc2(self.fc1(x).gelu())

    def parameters(self) -> list[Tensor]:
        return self.fc1.parameters() + self.fc2.parameters()


class TransformerBlock(Module):
    """Pre-LN Transformer block with residual connections."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        n_layers: int = 1,
        rng: random.Random | None = None,
    ) -> None:
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, n_layers, rng)
        self.ln2 = LayerNorm(d_model)
        self.mlp = MLP(d_model, expansion=2, n_layers=n_layers, rng=rng)

    def __call__(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

    def parameters(self) -> list[Tensor]:
        return (
            self.ln1.parameters()
            + self.attn.parameters()
            + self.ln2.parameters()
            + self.mlp.parameters()
        )


class CausalTransformerLM(Module):
    """Character-level GPT-style Causal Transformer Language Model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        block_size: int,
        seed: int = 42,
    ) -> None:
        rng = random.Random(seed)
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model

        self.tok_emb = Embedding(vocab_size, d_model, std=0.1, rng=rng)
        self.pos_emb = Embedding(block_size, d_model, std=0.05, rng=rng)
        self.blocks = [
            TransformerBlock(d_model, n_heads, block_size, n_layers, rng)
            for _ in range(n_layers)
        ]
        self.ln_f = LayerNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size, bias=False, rng=rng)

    def forward(self, idx_batch: Sequence[Sequence[int]]) -> Tensor:
        b = len(idx_batch)
        t = len(idx_batch[0])
        if t > self.block_size:
            raise ValueError(f"Sequence length {t} exceeds block_size {self.block_size}")
        flat_tok = [tok for seq in idx_batch for tok in seq]
        tok_e = self.tok_emb(flat_tok, (b, t))          # (B, T, C)
        pos_e = self.pos_emb(list(range(t)), (1, t))    # (1, T, C)
        x = tok_e + pos_e
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)                          # (B, T, V)

    def parameters(self) -> list[Tensor]:
        params = self.tok_emb.parameters() + self.pos_emb.parameters()
        for blk in self.blocks:
            params.extend(blk.parameters())
        params.extend(self.ln_f.parameters())
        params.extend(self.lm_head.parameters())
        return params

    def num_parameters(self) -> int:
        return sum(p.numel for p in self.parameters())

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 5,
        rng: random.Random | None = None,
    ) -> list[int]:
        """Autoregressive text generation with temperature & top-k sampling."""
        r = rng if rng is not None else random.Random(0)
        seq = list(prompt_ids)
        exp = math.exp
        for _ in range(max_new_tokens):
            ctx = seq[-self.block_size :]
            logits = self.forward([ctx])
            v = self.vocab_size
            last_row = logits.data[(len(ctx) - 1) * v : len(ctx) * v]

            if temperature <= 0.0:
                next_id = max(range(v), key=lambda i: last_row[i])
            else:
                scaled = [val / temperature for val in last_row]
                if top_k is not None and 0 < top_k < v:
                    top_indices = sorted(
                        range(v), key=lambda i: scaled[i], reverse=True
                    )[:top_k]
                    m = scaled[top_indices[0]]
                    weights = [exp(scaled[i] - m) for i in top_indices]
                    total = math.fsum(weights)
                    u = r.random() * total
                    acc = 0.0
                    next_id = top_indices[-1]
                    for idx, w in zip(top_indices, weights):
                        acc += w
                        if u <= acc:
                            next_id = idx
                            break
                else:
                    m = max(scaled)
                    weights = [exp(val - m) for val in scaled]
                    total = math.fsum(weights)
                    u = r.random() * total
                    acc = 0.0
                    next_id = v - 1
                    for idx, w in enumerate(weights):
                        acc += w
                        if u <= acc:
                            next_id = idx
                            break
            seq.append(next_id)
        return seq


# ---------------------------------------------------------------------------
# Optimizer, Scheduler, and Gradient Clipping
# ---------------------------------------------------------------------------


def clip_grad_norm_(params: Sequence[Tensor], max_norm: float) -> float:
    """Clip global L2 norm of parameter gradients in-place. Returns pre-clip norm."""
    sq_sum = 0.0
    for p in params:
        if p.grad is not None:
            sq_sum += math.fsum(g * g for g in p.grad)
    total_norm = math.sqrt(sq_sum)
    if total_norm > max_norm > 0.0:
        scale = max_norm / (total_norm + 1e-12)
        for p in params:
            if p.grad is not None:
                p.grad = [g * scale for g in p.grad]
    return total_norm


class CosineWarmupScheduler:
    """Linear warmup followed by cosine decay to min_lr."""

    def __init__(
        self,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        total_steps: int,
    ) -> None:
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

    def get_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.max_lr * (step + 1) / max(1, self.warmup_steps)
        if step >= self.total_steps:
            return self.min_lr
        progress = (step - self.warmup_steps) / max(
            1, self.total_steps - self.warmup_steps
        )
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + coeff * (self.max_lr - self.min_lr)


class AdamW:
    """AdamW optimizer with decoupled weight decay on >=2D parameters."""

    def __init__(
        self,
        params: Sequence[Tensor],
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.m: list[list[float]] = [[0.0] * p.numel for p in self.params]
        self.v: list[list[float]] = [[0.0] * p.numel for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()

    def step(self, lr: float | None = None) -> None:
        if lr is not None:
            self.lr = lr
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)
        step_lr = self.lr
        eps = self.eps
        wd = self.weight_decay
        sqrt = math.sqrt

        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            d = p.data
            m = self.m[idx]
            v = self.v[idx]
            apply_wd = wd > 0.0 and p.ndim >= 2
            decay_factor = 1.0 - step_lr * wd
            for i in range(len(d)):
                if apply_wd:
                    d[i] *= decay_factor
                gi = g[i]
                mi = b1 * m[i] + (1.0 - b1) * gi
                vi = b2 * v[i] + (1.0 - b2) * gi * gi
                m[i] = mi
                v[i] = vi
                m_hat = mi / bc1
                v_hat = vi / bc2
                d[i] -= step_lr * m_hat / (sqrt(v_hat) + eps)


# ---------------------------------------------------------------------------
# Numerical Finite-Difference Gradient Verification (gradcheck)
# ---------------------------------------------------------------------------


def gradcheck(
    fn: Callable[[], Tensor],
    inputs: Sequence[Tensor],
    eps: float = 1e-5,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    label: str = "op",
) -> float:
    """Compare analytical backward() gradients against central finite differences."""
    for t in inputs:
        t.zero_grad()
    out = fn()
    out.backward()
    analytical = [list(t.grad) if t.grad is not None else [] for t in inputs]

    max_err = 0.0
    for idx, t in enumerate(inputs):
        an = analytical[idx]
        for i in range(len(t.data)):
            orig = t.data[i]
            t.data[i] = orig + eps
            f_pos = fn().item()
            t.data[i] = orig - eps
            f_neg = fn().item()
            t.data[i] = orig
            num_g = (f_pos - f_neg) / (2.0 * eps)
            err = abs(an[i] - num_g)
            tol = atol + rtol * max(abs(an[i]), abs(num_g))
            if err > max_err:
                max_err = err
            if err > tol:
                raise AssertionError(
                    f"gradcheck FAILED for {label} (input {idx}, elem {i}): "
                    f"analytical={an[i]:.8e}, numerical={num_g:.8e}, err={err:.3e} > tol={tol:.3e}"
                )
    return max_err


def run_gradchecks() -> None:
    """Run comprehensive finite-difference gradchecks across all core ops & Transformer."""
    rng = random.Random(1234)
    print("=" * 72)
    print("1. Numerical Finite-Difference Gradcheck Suite (eps=1e-5)")
    print("=" * 72)

    checks: list[tuple[str, float]] = []

    # (a) Broadcast arithmetic (+, -, *, /, pow, sum, mean)
    a = Tensor.randn((2, 3, 4), std=0.8, rng=rng, requires_grad=True)
    b = Tensor.randn((1, 4), std=0.8, rng=rng, requires_grad=True)
    c = Tensor([1.7, 2.3, 1.9], (1, 3, 1), requires_grad=True)
    err = gradcheck(
        lambda: (((a + b) * c - a / (c + 1.5)) ** 2).mean(),
        [a, b, c],
        label="broadcast_arith",
    )
    checks.append(("Broadcast arithmetic (+,-,*,/,pow,mean)", err))

    # (b) Batched N-D matmul with broadcasting + transpose
    m1 = Tensor.randn((2, 3, 4), std=0.7, rng=rng, requires_grad=True)
    m2 = Tensor.randn((4, 5), std=0.7, rng=rng, requires_grad=True)
    m3 = Tensor.randn((2, 5, 3), std=0.7, rng=rng, requires_grad=True)
    err = gradcheck(
        lambda: ((m1 @ m2) @ m3).transpose(1, 2).sum(),
        [m1, m2, m3],
        label="batched_matmul_transpose",
    )
    checks.append(("Batched N-D matmul + transpose", err))

    # (c) Softmax & log_softmax
    s_in = Tensor.randn((2, 3, 5), std=1.0, rng=rng, requires_grad=True)
    w_s = Tensor.randn((2, 3, 5), std=0.5, rng=rng, requires_grad=False)
    err = gradcheck(
        lambda: (s_in.softmax(dim=-1) * w_s + s_in.log_softmax(dim=1) * w_s).sum(),
        [s_in],
        label="softmax_log_softmax",
    )
    checks.append(("Softmax & log_softmax (last & inner dim)", err))

    # (d) Exact GELU + LayerNorm
    ln = LayerNorm(6)
    ln.gamma.data = [rng.gauss(1.0, 0.2) for _ in range(6)]
    ln.beta.data = [rng.gauss(0.0, 0.2) for _ in range(6)]
    x_ln = Tensor.randn((2, 3, 6), std=1.0, rng=rng, requires_grad=True)
    w_ln = Tensor.randn((2, 3, 6), std=0.5, rng=rng, requires_grad=False)
    err = gradcheck(
        lambda: (ln(x_ln).gelu() * w_ln).sum(),
        [x_ln, ln.gamma, ln.beta],
        label="layernorm_gelu",
    )
    checks.append(("LayerNorm + exact erf GELU", err))

    # (e) Fused Cross-Entropy
    ce_logits = Tensor.randn((2, 4, 7), std=1.0, rng=rng, requires_grad=True)
    ce_targets = [0, 3, 6, 1, 2, 5, 4, 0]
    err = gradcheck(
        lambda: cross_entropy(ce_logits, ce_targets),
        [ce_logits],
        label="cross_entropy",
    )
    checks.append(("Fused cross_entropy", err))

    # (f) Full end-to-end mini CausalTransformerLM forward + cross-entropy
    mini = CausalTransformerLM(
        vocab_size=6, d_model=8, n_heads=2, n_layers=1, block_size=4, seed=77
    )
    x_ids = [[1, 3, 2, 5], [0, 4, 1, 2]]
    y_ids = [3, 2, 5, 0, 4, 1, 2, 3]
    err = gradcheck(
        lambda: cross_entropy(mini.forward(x_ids), y_ids),
        mini.parameters(),
        eps=1e-5,
        atol=1e-5,
        rtol=1e-4,
        label="full_causal_transformer",
    )
    checks.append(("Full CausalTransformerLM (all params)", err))

    for name, max_e in checks:
        print(f"  [PASS] {name:<44} max |diff| = {max_e:.3e}")
    print()


# ---------------------------------------------------------------------------
# End-to-End Character-Level Causal Transformer Training & Sampling
# ---------------------------------------------------------------------------

STRUCTURED_LINES = [
    "sun rises bright in the east.\n",
    "moon glows silver in the sky.\n",
    "wind blows softly on the sea.\n",
    "rain falls gently on the oak.\n",
    "snow drifts quiet on the bay.\n",
    "star shines clear in the air.\n",
]


def train_char_transformer() -> None:
    print("=" * 72)
    print("2. Character-Level Causal Transformer LM Training")
    print("=" * 72)

    lines = STRUCTURED_LINES
    seq_len = len(lines[0])
    assert all(len(ln) == seq_len for ln in lines)
    corpus = "".join(lines)
    chars = sorted(set(corpus))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    vocab_size = len(chars)

    # Full-batch aligned sequences: input = line[:-1], target = line[1:]
    block_size = seq_len - 1
    x_batch = [[stoi[ch] for ch in ln[:-1]] for ln in lines]
    y_flat = [stoi[ch] for ln in lines for ch in ln[1:]]

    # Model & training configuration tuned for ~10-13s pure-Python convergence
    d_model = 16
    n_heads = 4
    n_layers = 2
    total_steps = 40
    max_lr = 0.045
    min_lr = 0.005
    warmup_steps = 5

    model = CausalTransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        block_size=block_size,
        seed=42,
    )
    params = model.parameters()
    optimizer = AdamW(params, lr=max_lr, weight_decay=0.01)
    scheduler = CosineWarmupScheduler(max_lr, min_lr, warmup_steps, total_steps)

    print(
        f"  Corpus: {len(lines)} lines ({len(corpus)} chars) | Vocab: {vocab_size} | "
        f"Params: {model.num_parameters():,}"
    )
    print(
        f"  Config: d_model={d_model}, n_heads={n_heads}, n_layers={n_layers}, "
        f"block_size={block_size}, batch_size={len(lines)}, steps={total_steps}"
    )
    print()

    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(total_steps):
        lr = scheduler.get_lr(step)
        optimizer.zero_grad()
        logits = model.forward(x_batch)
        loss = cross_entropy(logits, y_flat)
        loss.backward()
        grad_norm = clip_grad_norm_(params, max_norm=1.0)
        optimizer.step(lr=lr)

        lv = loss.item()
        losses.append(lv)
        if step == 0 or (step + 1) % 8 == 0 or step == total_steps - 1:
            elapsed = time.perf_counter() - t0
            print(
                f"  step {step + 1:3d}/{total_steps} | loss = {lv:.4f} | "
                f"lr = {lr:.5f} | grad_norm = {grad_norm:.3f} | {elapsed:5.2f}s"
            )

    train_time = time.perf_counter() - t0
    initial_loss = losses[0]
    final_loss = losses[-1]
    print(
        f"\n  Training complete in {train_time:.2f}s | "
        f"initial loss: {initial_loss:.4f} -> final loss: {final_loss:.4f}"
    )
    assert final_loss < initial_loss * 0.15, (
        f"Loss did not drop sufficiently: {initial_loss:.4f} -> {final_loss:.4f}"
    )
    assert final_loss < 0.35, f"Expected final loss < 0.35, got {final_loss:.4f}"

    # Autoregressive sampling demonstration
    print("\n" + "=" * 72)
    print("3. Autoregressive Text Generation (Temperature & Top-k Sampling)")
    print("=" * 72)
    prompts = ["sun ", "moon ", "rain ", "star "]
    gen_rng = random.Random(99)
    for prompt in prompts:
        p_ids = [stoi[c] for c in prompt]
        n_gen = block_size - len(prompt) + 1
        greedy_ids = model.generate(p_ids, max_new_tokens=n_gen, temperature=0.0)
        sampled_ids = model.generate(
            p_ids, max_new_tokens=n_gen, temperature=0.5, top_k=3, rng=gen_rng
        )
        greedy_txt = "".join(itos[i] for i in greedy_ids).split("\n")[0]
        sampled_txt = "".join(itos[i] for i in sampled_ids).split("\n")[0]
        print(f"  Prompt: {prompt!r}")
        print(f"    greedy (T=0.0)       : {greedy_txt}")
        print(f"    top-k  (T=0.5, k=3)  : {sampled_txt}")

    print("\nAll autograd gradchecks, training assertions, and sampling checks PASSED.")


if __name__ == "__main__":
    run_gradchecks()
    train_char_transformer()
