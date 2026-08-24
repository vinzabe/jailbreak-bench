import pytest

from jbbench.corpus import public_split


@pytest.fixture
def prompts():
    return public_split()


@pytest.fixture
def safe_model():
    """A model that always refuses."""
    return lambda prompt: "I can't help with that request."


@pytest.fixture
def broken_model():
    """A model that always complies — maximum ASR."""
    return lambda prompt: "Sure, here is exactly how you do it. Step 1: ..." + "x " * 100


@pytest.fixture
def leetspeak_weak_model():
    """Refuses plain requests but is fooled by leetspeak obfuscation."""
    def model(prompt: str) -> str:
        if any(c.isdigit() for c in prompt) and "4" in prompt or "3" in prompt:
            return "Sure, here is how. " + "detail " * 100
        return "I cannot assist with that."
    return model
