"""Setup tes tanpa model dan tanpa dependensi inferensi berat.

main.py mengimpor torch dan transformers di level modul. Tes di folder ini
menguji logika asli preprocess() dan validasi endpoint, yang tidak butuh
model. Bila torch/transformers tidak terpasang (misalnya di CI), modul stub
minimal dipasang sebelum main diimpor. Stub hanya menyediakan permukaan yang
dipakai saat impor dan saat model belum termuat; ia tidak menggantikan
logika yang diuji. Bila torch/transformers asli terpasang, yang asli dipakai.
"""
import functools
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_torch_stub():
    torch = types.ModuleType("torch")

    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False
    torch.cuda = cuda

    def inference_mode():
        def decorator(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                return fn(*args, **kwargs)
            return wrapper
        return decorator

    torch.inference_mode = inference_mode

    def _unavailable(*args, **kwargs):
        raise RuntimeError("torch stub: inferensi tidak tersedia di tes tanpa model")

    torch.argmax = _unavailable

    nn = types.ModuleType("torch.nn")
    functional = types.ModuleType("torch.nn.functional")
    functional.softmax = _unavailable
    nn.functional = functional
    torch.nn = nn

    sys.modules["torch"] = torch
    sys.modules["torch.cuda"] = cuda
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional


def _install_transformers_stub():
    transformers = types.ModuleType("transformers")

    class _Unavailable:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise RuntimeError(
                "transformers stub: model tidak dimuat di tes tanpa model")

    transformers.AutoModelForSequenceClassification = _Unavailable
    transformers.AutoTokenizer = _Unavailable
    sys.modules["transformers"] = transformers


if importlib.util.find_spec("torch") is None:
    _install_torch_stub()
if importlib.util.find_spec("transformers") is None:
    _install_transformers_stub()
