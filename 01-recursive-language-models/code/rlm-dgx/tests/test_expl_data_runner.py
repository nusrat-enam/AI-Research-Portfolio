from __future__ import annotations

from pathlib import Path

from Data_analysis import run_expl_data_notebook as runner


def test_find_missing_modules_only_reports_unknown_modules() -> None:
    missing_modules = runner.find_missing_modules(["sys", "__missing_module_for_test__"])

    assert missing_modules == ["__missing_module_for_test__"]


def test_resolve_preferred_interpreter_uses_env_override(
    monkeypatch, tmp_path: Path
) -> None:
    interpreter = tmp_path / "python.exe"
    interpreter.write_text("", encoding="utf-8")
    monkeypatch.setenv("EXPL_DATA_PYTHON", str(interpreter))

    assert runner.resolve_preferred_interpreter() == interpreter.resolve()


def test_resolve_preferred_interpreter_falls_back_to_default_for_missing_override(
    monkeypatch,
) -> None:
    monkeypatch.setenv("EXPL_DATA_PYTHON", "C:/does/not/exist/python.exe")

    assert runner.resolve_preferred_interpreter() == runner.DEFAULT_PREFERRED_PYTHON.resolve()
