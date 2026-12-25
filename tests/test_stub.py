"""Tes permukaan stub torch di conftest.

Hanya jalan bila torch asli tidak terpasang dan stub yang dipakai, seperti
di CI. Bila torch asli terpasang, tes ini dilewati karena perilaku yang
diuji adalah perilaku stub, bukan perilaku torch.
"""
import pytest

import torch

pytestmark = pytest.mark.skipif(
    not getattr(torch, "__stub__", False),
    reason="torch asli terpasang, stub conftest tidak dipakai")


def test_inference_mode_sebagai_decorator():
    @torch.inference_mode()
    def tambah(a, b):
        return a + b

    assert tambah(2, 3) == 5


def test_inference_mode_sebagai_context_manager():
    with torch.inference_mode():
        hasil = 2 + 3
    assert hasil == 5


def test_device_cpu_dan_cuda():
    assert str(torch.device("cpu")) == "cpu"
    assert torch.device("cpu").type == "cpu"
    assert torch.device("cpu").index is None
    assert str(torch.device("cuda", 0)) == "cuda:0"
    assert str(torch.device("cuda:1")) == "cuda:1"
    assert torch.device("cpu") == "cpu"


def test_atribut_tak_dikenal_gagal_jelas():
    with pytest.raises(AttributeError, match="tidak disediakan stub tes"):
        torch.atribut_yang_tidak_ada


def test_cuda_tidak_tersedia_di_stub():
    assert torch.cuda.is_available() is False
    with pytest.raises(AttributeError, match="tidak disediakan stub tes"):
        torch.cuda.atribut_yang_tidak_ada
