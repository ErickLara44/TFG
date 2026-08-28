import ast
from pathlib import Path

import pytest

from src.features import REGISTRY

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# El único archivo autorizado a declarar listas de variables.
CANONICAL = PROJECT_ROOT / "src" / "features.py"

FORBIDDEN_NAMES = {
    "DEFAULT_VARIABLES",
    "IGNITION_CHANNELS",
    "SPREAD_CHANNELS",
}

# Cuántas entradas de un literal de lista tienen que coincidir con una clave
# de REGISTRY para considerarlo una lista de features duplicada, sea cual sea
# el nombre de la variable a la que se asigna. Por debajo de esto, una lista
# de 1-2 strings que casualmente coinciden con nombres de features no basta
# para acusar duplicación (demasiados falsos positivos). [Amendment 3]
_CONTENT_MATCH_THRESHOLD = 3


def _string_list_elements(node: ast.List) -> list[str] | None:
    """Strings literales de una ast.List. None si no son todos strings simples.

    Deliberadamente solo listas, no dicts: un dict con 2-3 claves que
    coinciden con REGISTRY puede ser perfectamente legítimo (p.ej. un cache
    `{"FWI": ..., "SWI_001": ..., "RH_min": ...}` de un par de arrays ya
    leídos, no una declaración paralela de "estas son las features del
    modelo"). Una lista de muchos nombres de variable es la forma que toma
    específicamente ese antipatrón. [Amendment 3]
    """
    values = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            values.append(elt.value)
        else:
            return None
    return values


def _assigned_list_names(path: Path) -> set[str]:
    """Nombres de variable que declaran una lista/dict de features.

    Dos formas de detección, para no depender de cómo se llame la variable
    ni de en qué ámbito viva:

    1. Por nombre: una asignación a nivel de módulo cuyo target es uno de
       FORBIDDEN_NAMES (IGNITION_CHANNELS, SPREAD_CHANNELS, ...).
    2. Por contenido: un literal de lista/dict, en CUALQUIER ámbito —
       incluidas variables locales dentro de una función, como el
       `var_names` que vivía dentro de `predict_spread()` en inference.py —
       donde varias de sus entradas son claves de REGISTRY. Eso es una
       lista de features duplicada aunque se llame de otra forma. Usar
       `ast.walk` en vez de solo `tree.body` es lo que hace visible el
       segundo caso: una asignación local dentro de una función no aparece
       en `tree.body` (eso solo enumera las sentencias de nivel de módulo),
       así que un `_assigned_list_names` que recorriera solo `tree.body`
       nunca vería un `var_names` local y el test "pasaría" sin que el
       archivo estuviera realmente limpio. [Amendment 3, V-01]
    """
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Dict))):
            continue
        target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]

        if isinstance(node.value, ast.List):
            elements = _string_list_elements(node.value)
            if elements is not None:
                matches = sum(1 for e in elements if e in REGISTRY)
                if matches >= _CONTENT_MATCH_THRESHOLD:
                    names.update(target_names)
                    continue

        for target in target_names:
            if target in FORBIDDEN_NAMES:
                names.add(target)
    return names


@pytest.mark.parametrize("relpath", [
    "src/config.py",
    "src/data/data_ignition_improved.py",
    "src/data/data_prop_improved.py",
    # Ambos quedaron limpios en la Task 10: data_fetcher.py reconstruye el
    # tensor de ignición recorriendo IGNITION_FEATURES/REGISTRY en vez de
    # declarar su propia copia de la lista de canales, e inference.py ya no
    # tiene el `var_names` local de predict_spread(). Antes uno llevaba un
    # xfail(strict=True) (Task 4) y el otro pasaba de casualidad porque el
    # detector original no veía asignaciones locales a variables de función
    # -- ver el docstring de _assigned_list_names. [F-07, Amendment 3]
    "src/api/data_fetcher.py",
    "src/api/inference.py",
    # NO exenta por omisión: se enumera aquí a propósito, con xfail(strict=True),
    # para que el detector la siga mirando. src/api/legacy_spread_config.py
    # declara SPREAD_CHANNELS/SPREAD_STATS del ConvLSTM de propagación
    # heredado (best_convlstm_v4_spread.pth, 12 canales): 9 de sus 12
    # entradas SÍ son claves de REGISTRY, así que el detector la marca, y
    # está bien que lo haga -- es, literalmente, una lista de features
    # declarada fuera de src/features.py. La razón por la que sigue viva es
    # que ese checkpoint usa canales sintéticos (hydric_stress, solar_risk,
    # fire_state) sin equivalente en REGISTRY, así que sustituir su lista
    # por SPREAD_CHANNELS del registro alimentaría al modelo con los
    # canales equivocados. A fecha de esta nota (Task 10, seguimiento) el
    # plan en docs/superpowers/plans/2026-08-26-correccion-iberfire.md NO
    # tiene todavía una tarea numerada que reentrene o migre este modelo de
    # propagación al registro -- a diferencia de IGNITION_NUM_CHANNELS en
    # inference.py, que sí apunta a la Task 14. Si se planifica esa tarea,
    # su número va aquí y este xfail se borra junto con el archivo. Si
    # este test empieza a pasar sin que eso haya ocurrido, es que alguien
    # reescribió legacy_spread_config.py de forma que el detector ya no lo
    # ve -- hay que revisar ese cambio, no borrar el xfail sin más.
    # [Amendment 3, follow-up Fix 4]
    pytest.param("src/api/legacy_spread_config.py", marks=pytest.mark.xfail(
        reason="lista de canales del ConvLSTM de propagacion heredado, "
               "deliberadamente fuera del registro -- ver comentario arriba",
        strict=True)),
])
def test_module_declares_no_own_feature_list(relpath):
    """Solo src/features.py declara variables. El resto importa. [V-01]"""
    declared = _assigned_list_names(PROJECT_ROOT / relpath)
    assert not declared, (
        f"{relpath} declara {declared}. Debe importarlo de src.features."
    )


def test_dataset_defaults_are_the_registry_sets():
    from src.data.data_ignition_improved import DEFAULT_FEATURE_VARS as IGN
    from src.data.data_prop_improved import DEFAULT_FEATURE_VARS as SPR
    from src import features as F

    assert IGN is F.IGNITION_FEATURES
    assert SPR is F.SPREAD_FEATURES
