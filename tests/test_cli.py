from typer.testing import CliRunner

from docqa.cli import app
from docqa.config import get_settings

runner = CliRunner()


def test_ingest_reports_missing_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCQA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    get_settings.cache_clear()
    result = runner.invoke(app, ["ingest", str(tmp_path / "nope.pdf")])
    assert result.exit_code == 2
    assert "not found" in result.output


def test_ingest_explains_an_unsupported_file_and_indexes_a_supported_one(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCQA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    get_settings.cache_clear()
    (tmp_path / "foto.png").write_bytes(b"\x89PNG")
    (tmp_path / "not.txt").write_text("Ofis saat 9'da açılır.", encoding="utf-8")
    result = runner.invoke(app, ["ingest", str(tmp_path / "foto.png"), str(tmp_path / "not.txt")])
    assert result.exit_code == 0
    assert "skip  foto.png: unsupported type" in result.output
    assert "added  not.txt" in result.output
