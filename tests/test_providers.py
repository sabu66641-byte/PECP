import pytest

from pecp.providers import ProviderError, _decode_json_object


def test_decode_strict_json_object():
    assert _decode_json_object('{"ok": true, "count": 2}') == {"ok": True, "count": 2}


def test_decode_json_fenced_object():
    assert _decode_json_object('```json\n{"ok": true}\n```') == {"ok": True}


def test_reject_non_object_json():
    with pytest.raises(ProviderError):
        _decode_json_object('[1, 2, 3]')
