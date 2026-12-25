"""Setup tes tanpa model dan tanpa dependensi inferensi berat.

main.py mengimpor torch dan transformers di level modul. Tes di folder ini
menguji logika asli preprocess() dan validasi endpoint, yang tidak butuh
model. Bila torch/transformers tidak terpasang (misalnya di CI), modul stub
minimal dipasang sebelum main diimpor. Stub hanya menyediakan permukaan yang
dipakai saat impor dan saat model belum termuat; ia tidak menggantikan
logika yang diuji. Bila torch/transformers asli terpasang, yang asli dipakai.

Atribut stub yang tidak dikenal gagal dengan AttributeError yang menyebut
nama atributnya, bukan diam-diam mengembalikan nilai karangan. Jalur tes
baru yang butuh permukaan torch lain harus menambahkannya di sini secara
sadar, lengkap dengan tesnya.
"""
import contextlib
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _StubModule(types.ModuleType):
    """Modul stub yang menolak atribut tak dikenal dengan pesan jelas."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(
            f"{self.__name__} stub: atribut {name!r} tidak disediakan stub tes; "
            "tambah permukaan stub di tests/conftest.py bila jalur tes "
            "memang membutuhkannya")


class _InferenceMode(contextlib.ContextDecorator):
    """torch.inference_mode asli bisa jadi decorator dan context manager.

    Argumen mode sama seperti torch asli: tanpa argumen atau True berarti
    aktif, False berarti tidak mengaktifkan. Stub tidak punya keadaan
    inferensi yang diubah, jadi mode hanya disimpan dan kedua bentuk
    pemakaian tetap berjalan.
    """

    def __init__(self, mode=True):
        self.mode = bool(mode)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Device:
    """Pengganti minimal torch.device: cukup type, index, dan bentuk teksnya."""

    def __init__(self, type_, index=None):
        if isinstance(type_, _Device):
            type_, bawaan = type_.type, type_.index
        elif ":" in str(type_):
            type_, _, suffix = str(type_).partition(":")
            bawaan = int(suffix)
        else:
            bawaan = None
        self.type = str(type_)
        # Index eksplisit menang atas index dari device atau teks asal.
        self.index = bawaan if index is None else index

    def _kunci(self):
        # cpu dan cpu:0 adalah device yang sama di torch asli.
        index = self.index
        if self.type == "cpu" and index is None:
            index = 0
        return (self.type, index)

    def __str__(self):
        if self.index is None:
            return self.type
        return f"{self.type}:{self.index}"

    def __repr__(self):
        return f"device(type='{self.type}', index={self.index})"

    def __eq__(self, other):
        if isinstance(other, (str, _Device)):
            try:
                lain = _Device(other)
            except (TypeError, ValueError):
                return False
            return self._kunci() == lain._kunci()
        return NotImplemented

    def __hash__(self):
        return hash(self._kunci())


def _install_torch_stub():
    torch = _StubModule("torch")
    torch.__stub__ = True

    cuda = _StubModule("torch.cuda")
    cuda.is_available = lambda: False
    torch.cuda = cuda

    torch.inference_mode = _InferenceMode
    torch.device = _Device

    def _unavailable(*args, **kwargs):
        raise RuntimeError("torch stub: inferensi tidak tersedia di tes tanpa model")

    torch.argmax = _unavailable

    nn = _StubModule("torch.nn")
    functional = _StubModule("torch.nn.functional")
    functional.softmax = _unavailable
    nn.functional = functional
    torch.nn = nn

    sys.modules["torch"] = torch
    sys.modules["torch.cuda"] = cuda
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional


def _install_transformers_stub():
    transformers = _StubModule("transformers")
    transformers.__stub__ = True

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
