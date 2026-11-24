"""Smoke tests for vocal register definitions and CLI."""

from vocal_analyzer.cli import format_register_table, main
from vocal_analyzer.registers import REGISTER_INFO, VocalRegister


def test_all_registers_have_metadata() -> None:
    expected = {"chest", "strong_mix", "balanced_mix", "light_mix", "head", "falsetto"}
    actual = {r.value for r in VocalRegister}
    assert actual == expected
    assert set(REGISTER_INFO.keys()) == set(VocalRegister)


def test_cli_list_registers(capsys) -> None:
    exit_code = main(["--list-registers"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "胸声" in captured.out
    assert "假声" in captured.out
    assert "头声" in captured.out
    assert "弱混" in captured.out
    assert "平衡混" in captured.out
    assert "强混" in captured.out
    assert format_register_table() in captured.out
