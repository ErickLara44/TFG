import os
from pathlib import Path

import pytest

from src.paths import PROCESSED_DIR_ENV, PROJECT_ROOT, processed_dir


def test_defaults_to_repo_data_processed(monkeypatch):
    monkeypatch.delenv(PROCESSED_DIR_ENV, raising=False)
    assert processed_dir() == PROJECT_ROOT / "data" / "processed"


def test_env_override_is_honoured(monkeypatch, tmp_path):
    target = tmp_path / "externo" / "processed"
    target.parent.mkdir()
    monkeypatch.setenv(PROCESSED_DIR_ENV, str(target))
    assert processed_dir() == target
    assert target.exists(), "debe crear el directorio destino"


def test_unmounted_volume_raises_instead_of_falling_back(monkeypatch):
    """Escribir 40 GB en el disco equivocado se descubre demasiado tarde."""
    monkeypatch.setenv(PROCESSED_DIR_ENV, "/Volumes/DiscoQueNoExiste/processed")
    with pytest.raises(RuntimeError, match="montado"):
        processed_dir()


def test_does_not_import_project_modules():
    """src/paths.py debe ser importable sin arrastrar config ni datasets."""
    import ast
    src = (PROJECT_ROOT / "src" / "paths.py").read_text()
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            for a in node.names:
                imported.add(a.name.split(".")[0])
    assert "src" not in imported
