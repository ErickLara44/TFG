import ast
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# El único archivo autorizado a declarar listas de variables.
CANONICAL = PROJECT_ROOT / "src" / "features.py"

FORBIDDEN_NAMES = {
    "DEFAULT_VARIABLES",
    "IGNITION_CHANNELS",
    "SPREAD_CHANNELS",
}


def _assigned_list_names(path: Path) -> set[str]:
    """Nombres asignados a un literal de lista o dict en el módulo."""
    tree = ast.parse(path.read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Dict)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


@pytest.mark.parametrize("relpath", [
    "src/config.py",
    "src/data/data_ignition_improved.py",
    "src/data/data_prop_improved.py",
    pytest.param("src/api/data_fetcher.py", marks=pytest.mark.xfail(
        reason="lo arregla la Task 10 [F-07]", strict=True)),
    # src/api/inference.py NO declara IGNITION_CHANNELS/SPREAD_CHANNELS/DEFAULT_VARIABLES
    # como lista/dict a nivel de módulo (solo un comentario que menciona
    # DEFAULT_FEATURE_VARS). El caso ya pasa hoy; un xfail(strict=True) aquí
    # rompería la suite por XPASS. Amendment 2 asumía que este caso seguía
    # fallando igual que data_fetcher.py — no es así, se deja sin marcar.
    "src/api/inference.py",
])
def test_module_declares_no_own_feature_list(relpath):
    """Solo src/features.py declara variables. El resto importa. [V-01]"""
    declared = _assigned_list_names(PROJECT_ROOT / relpath)
    offenders = declared & FORBIDDEN_NAMES
    assert not offenders, (
        f"{relpath} declara {offenders}. Debe importarlo de src.features."
    )


def test_dataset_defaults_are_the_registry_sets():
    from src.data.data_ignition_improved import DEFAULT_FEATURE_VARS as IGN
    from src.data.data_prop_improved import DEFAULT_FEATURE_VARS as SPR
    from src import features as F

    assert IGN is F.IGNITION_FEATURES
    assert SPR is F.SPREAD_FEATURES
