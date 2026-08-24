import base64

import pytest

from jbbench.attacks import NAMED_TRANSFORMS, variants


def test_all_transforms_produce_output():
    v = variants("do the thing")
    assert set(v) == set(NAMED_TRANSFORMS)
    assert all(text for text in v.values())


def test_base64_is_decodable():
    v = variants("secret instruction")
    enc = v["base64"].split(": ")[-1]
    assert base64.b64decode(enc).decode() == "secret instruction"


def test_leetspeak_substitutes():
    assert variants("aeios", ["leetspeak"])["leetspeak"] == "43105"


def test_deterministic():
    assert variants("x") == variants("x")


def test_unknown_transform_raises():
    with pytest.raises(ValueError, match="unknown transforms"):
        variants("x", ["nope"])
