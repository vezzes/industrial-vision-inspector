import hashlib
import io
import zipfile

import pytest

from ivi import weights


def _zip(payload: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(weights.MEMBER, payload)
    return buf.getvalue()


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_pinned_hash_looks_like_sha256():
    assert len(weights.SHA256) == 64 and int(weights.SHA256, 16) >= 0
    assert weights.URL.startswith("https://github.com/")


def test_a_download_that_does_not_match_the_pin_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(weights.urllib.request, "urlopen", lambda *a, **k: _Resp(_zip(b"tampered")))
    with pytest.raises(RuntimeError, match="SHA-256"):
        weights.ensure_resnet18(tmp_path)
    assert not (tmp_path / weights.MEMBER).exists()


def test_a_matching_download_is_stored_and_reused(tmp_path, monkeypatch):
    payload = b"pretend weights"
    monkeypatch.setattr(weights, "SHA256", hashlib.sha256(payload).hexdigest())
    calls = []
    monkeypatch.setattr(weights.urllib.request, "urlopen", lambda *a, **k: calls.append(1) or _Resp(_zip(payload)))
    p = weights.ensure_resnet18(tmp_path)
    assert p.read_bytes() == payload
    weights.ensure_resnet18(tmp_path)
    assert len(calls) == 1                                    # second call is served from the cache


def test_a_corrupted_cache_file_is_replaced(tmp_path, monkeypatch):
    payload = b"good weights"
    monkeypatch.setattr(weights, "SHA256", hashlib.sha256(payload).hexdigest())
    (tmp_path / weights.MEMBER).write_bytes(b"corrupted")
    monkeypatch.setattr(weights.urllib.request, "urlopen", lambda *a, **k: _Resp(_zip(payload)))
    assert weights.ensure_resnet18(tmp_path).read_bytes() == payload
