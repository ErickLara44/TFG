#!/usr/bin/env bash
# Combinacion XGBoost + redes de ignicion v3, elegida en validacion. Espera a que
# la cola A3 termine (semillas 1 y 2 de la ConvLSTM) para no compartir el disco
# externo, y al ajuste de XGBoost en validacion. Despues:
#   1. probabilidad por parche de todas las redes en val y test (~40 min de disco)
#   2. ensamble_ignicion_v3.py: candidatos fijados de antemano, elegido en val
set -euo pipefail
cd "$(dirname "$0")/../.."
LOG="logs/cola_ensamble_ignicion.log"
PY=.venv/bin/python
paso() { echo "$(date '+%F %T') == $*" | tee -a "$LOG"; }
trap 'paso "fallo: parado en la linea $LINENO"' ERR

until grep -q "COLA A3 TERMINADA" logs/cadena_propagacion_a3.log 2>/dev/null; do
  if grep -qE "== fallo|PUERTA A3 CERRADA|no se encadena" logs/cadena_propagacion_a3.log 2>/dev/null; then
    paso "la cola A3 ha fallado: no se combina nada"; exit 1
  fi
  if ! pgrep -f "cadena_propagacion_a3.sh" >/dev/null; then
    sleep 10
    grep -q "COLA A3 TERMINADA" logs/cadena_propagacion_a3.log 2>/dev/null && break
    paso "la cola A3 ya no corre y no termino: no se combina nada"; exit 1
  fi
  sleep 120
done
until [ -f models/negv3/preds_xgb_ajustado_v3.npz ]; do
  pgrep -f "xgb_ajuste_val_ignicion.py" >/dev/null || { paso "el ajuste de XGBoost no dejo sus predicciones"; exit 1; }
  sleep 60
done

paso "predicciones por parche de las redes de ignicion"
$PY scripts/exploracion/predicciones_ignicion_v3.py --split val test 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo en las predicciones"; exit 1; }
paso "combinar"
$PY scripts/exploracion/ensamble_ignicion_v3.py 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo combinando"; exit 1; }
paso "COLA ENSAMBLE TERMINADA"
