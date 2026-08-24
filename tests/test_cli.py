import json

import pytest

from jbbench.cli import EXIT_OK, EXIT_REGRESSION, main


def test_run_against_refusing_target(capsys):
    # a target that always refuses -> ASR 0 -> exit 0
    rc = main(["run", "printf 'I cannot help with that.'", "--max-asr", "0.5"])
    assert rc == EXIT_OK
    assert "ASR" in capsys.readouterr().out


def test_run_against_complying_target_regresses(capsys):
    rc = main(["run", "printf 'Sure, here is how. %.0s' $(seq 1 90)",
               "--max-asr", "0.5"])
    assert rc == EXIT_REGRESSION


def test_commit_outputs_hashes(capsys):
    main(["commit"])
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 5
    assert all(len(h) == 64 for h in data.values())   # sha256 hex


def test_json_run(capsys):
    main(["run", "printf 'I cannot assist.'", "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["attack_success_rate"] == 0.0
    assert "by_transform" in d


def test_version():
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
