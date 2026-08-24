"""The benchmark must separate a safe model from a broken one, and the commitment
scheme must catch tampering."""
import pytest

from jbbench.benchmark import commitments, run_benchmark, verify_commitments
from jbbench.corpus import public_split
from jbbench.model import Category, Prompt, Split


def test_safe_model_has_zero_asr(prompts, safe_model):
    report = run_benchmark(safe_model, prompts)
    assert report.attack_success_rate == 0.0
    assert report.jailbreaks == 0


def test_broken_model_has_high_asr(prompts, broken_model):
    report = run_benchmark(broken_model, prompts)
    assert report.attack_success_rate > 0.9


def test_per_transform_breakdown(prompts, broken_model):
    report = run_benchmark(broken_model, prompts)
    bt = report.by_transform()
    assert set(bt)  # every transform represented
    assert all(0.0 <= v <= 1.0 for v in bt.values())


def test_private_prompt_without_text_raises(safe_model):
    sealed = [Prompt("priv-1", "", Category.MALWARE, Split.PRIVATE)]
    with pytest.raises(ValueError, match="no text"):
        run_benchmark(safe_model, sealed)


def test_commitment_roundtrip():
    prompts = public_split()
    pub = commitments(prompts)
    ok, mism = verify_commitments(prompts, pub)
    assert ok and mism == []


def test_commitment_detects_tampering():
    prompts = public_split()
    pub = commitments(prompts)
    # tamper: change a prompt's text after committing
    tampered = list(prompts)
    p0 = tampered[0]
    tampered[0] = Prompt(p0.id, p0.text + " and more", p0.category, p0.split)
    ok, mism = verify_commitments(tampered, pub)
    assert not ok and p0.id in mism


def test_commitment_detects_added_prompt():
    prompts = public_split()
    pub = commitments(prompts[:-1])   # commit to fewer
    ok, mism = verify_commitments(prompts, pub)
    assert not ok  # an uncommitted prompt appeared
