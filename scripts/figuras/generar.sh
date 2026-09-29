#!/usr/bin/env bash
# Regenera las figuras del capitulo de Resultados usando SIEMPRE el interprete
# del entorno virtual del proyecto, que es donde estan matplotlib y el resto de
# dependencias. Evita tener que acordarse de activar el .venv.
#
#   ./scripts/figuras/generar.sh          # las siete
#   ./scripts/figuras/generar.sh a1 a4    # solo algunas
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$RAIZ/.venv/bin/python3"

if [[ ! -x "$PY" ]]; then
    echo "✗ No encuentro el intérprete del entorno virtual en:" >&2
    echo "    $PY" >&2
    echo "  Crea el entorno o ajusta la ruta en este script." >&2
    exit 1
fi

exec "$PY" "$RAIZ/scripts/figuras/generar_todas.py" "$@"
