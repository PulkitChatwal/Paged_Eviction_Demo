"""
pytest conftest.py

If torch is not importable (CPU-only CI without CUDA libs), we inject a
lightweight numpy-backed mock so the core logic can be tested without a GPU.
"""
import sys
import os

# Try real torch first
try:
    import torch  # noqa: F401
except Exception:
    # Inject the mock
    sys.path.insert(0, os.path.dirname(__file__))
    import mock_torch as _mock_torch
    sys.modules["torch"] = _mock_torch
