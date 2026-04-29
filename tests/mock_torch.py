"""Lightweight torch mock for CPU-only test environments."""
import sys
import numpy as np

class Tensor:
    def __init__(self, data):
        if isinstance(data, np.ndarray):
            self._data = data.astype(np.float32)
        else:
            self._data = np.array(data, dtype=np.float32)

    @property
    def shape(self): return self._data.shape
    @property
    def device(self): return "cpu"

    def float(self): return Tensor(self._data)
    def norm(self, dim=-1): return Tensor(np.linalg.norm(self._data, axis=dim))
    def mean(self, dim=-1): return Tensor(np.mean(self._data, axis=dim))
    def item(self): return float(self._data.flat[0])
    def tolist(self): return self._data.tolist()
    def numel(self): return self._data.size
    def all(self): return bool(self._data.all())
    def argmin(self): return Tensor(np.array(self._data.argmin()))
    def isfinite(self): return Tensor(np.isfinite(self._data))

    def __len__(self):
        if self._data.ndim == 0: return 1
        return len(self._data)

    def __getitem__(self, idx): return Tensor(self._data[idx])
    def __setitem__(self, idx, val):
        self._data[idx] = val._data if isinstance(val, Tensor) else val

    def _unwrap(self, other):
        return other._data if isinstance(other, Tensor) else other

    def __truediv__(self, other): return Tensor(self._data / self._unwrap(other))
    def __add__(self, other): return Tensor(self._data + self._unwrap(other))
    def __mul__(self, other): return Tensor(self._data * self._unwrap(other))
    def __iadd__(self, other): self._data += self._unwrap(other); return self
    def __itruediv__(self, other): self._data /= self._unwrap(other); return self

    def __gt__(self, other):
        result = self._data > self._unwrap(other)
        if result.ndim == 0: return bool(result)
        return Tensor(result)

    def __eq__(self, other):
        o = self._unwrap(other)
        if isinstance(o, float) and np.isinf(o):
            result = np.isinf(self._data)
        else:
            result = self._data == o
        if hasattr(result, 'ndim') and result.ndim == 0:
            return bool(result)
        return Tensor(result)

    def __repr__(self): return f"Tensor({self._data})"

def randn(*shape, device="cpu"): return Tensor(np.random.randn(*shape).astype(np.float32))
def zeros(*shape, dtype=None, device="cpu"): return Tensor(np.zeros(shape, dtype=np.float32))
def ones(*shape): return Tensor(np.ones(shape, dtype=np.float32))
def tensor(data, dtype=None): return Tensor(np.array(data, dtype=np.float32))
def stack(tensors, dim=0): return Tensor(np.stack([t._data for t in tensors], axis=dim))
def cat(tensors, dim=0): return Tensor(np.concatenate([t._data for t in tensors], axis=dim))
def isfinite(t): return t.isfinite()
def allclose(a, b): return bool(np.allclose(a._data, b._data))

def topk(input_t, k, largest=True):
    arr = input_t._data
    if largest:
        idx = np.argsort(arr)[-k:][::-1]
    else:
        idx = np.argsort(arr)[:k]
    return (Tensor(arr[idx]), Tensor(idx.astype(np.float32)))

float32 = np.float32
