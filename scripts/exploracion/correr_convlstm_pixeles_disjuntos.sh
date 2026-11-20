#!/bin/bash
# Opcion B de docs/diagnostico_negativos_ignicion.md: la ConvLSTM de ignicion con
# pixeles negativos disjuntos (pliegue 0), con los hiperparametros de la entregada
# (lote 16, semilla 42), y su evaluacion en val y test del mismo pliegue.
#
# Lee parches del disco externo durante horas. Sola: un entrenamiento a la vez.
# Si el disco interno baja de 2 GB libres se para el entrenamiento (la swap lo ha
# llenado otras veces); queda el parcial y se cierra con --finalizar-desde.
#
# Uso: bash scripts/exploracion/correr_convlstm_pixeles_disjuntos.sh DIRECTORIO_DE_LOGS
set -u
cd "$(dirname "$0")/../.." || exit 1
LOGS="${1:?directorio de logs}"; mkdir -p "$LOGS"
PY=/Users/erickmollinedolara/Erick/Uni/TFG/Cursor/iberfire/.venv/bin/python
D="/Volumes/Erick /fireeye/data"
M="$D/modelos_ablaciones"
PL="$D/pliegues_pixel_ignicion.npz"
K=0
ET="_pxd$K"

libre() { df -g / | awk 'NR==2{print $4}'; }
[ "$(libre)" -ge 3 ] || { echo "PARO: solo $(libre) GB libres en el interno"; exit 2; }
[ -f "$PL" ] || { echo "PARO: falta $PL (exportar_pliegues_de_pixel.py)"; exit 2; }

if [ ! -f "$M/ignition_convlstm_v2$ET.pth" ]; then
  echo "[$(date +%H:%M)] entrena convlstm, pixeles disjuntos, pliegue $K"
  caffeinate -ims $PY -m src.train --arquitectura convlstm --modelos-dir "$M" \
      --epochs 15 --paciencia 3 --semilla 42 --batch-size 16 --workers 4 \
      --pliegues-pixel "$PL" --pliegue $K --etiqueta "$ET" \
      > "$LOGS/train_convlstm$ET.log" 2>&1 &
  PID=$!
  while kill -0 $PID 2>/dev/null; do
    if [ "$(libre)" -lt 2 ]; then
      echo "[$(date +%H:%M)] PARO: $(libre) GB libres en el interno; se mata el entrenamiento"
      pkill -P $PID; kill $PID; wait $PID 2>/dev/null
      echo "queda el parcial: $M/ignition_convlstm_v2${ET}_parcial.pth"; exit 3
    fi
    sleep 60
  done
  wait $PID || { echo "FALLO entrenando (mirar el parcial)"; tr '\r' '\n' < "$LOGS/train_convlstm$ET.log" | tail -5; exit 1; }
  tr '\r' '\n' < "$LOGS/train_convlstm$ET.log" | grep -E "🎯|⏹" | tail -2
fi

for SPLIT in val test; do
  OUT="outputs/${SPLIT}_results_convlstm$ET.json"
  if [ ! -f "$OUT" ]; then
    echo "[$(date +%H:%M)] evalua $SPLIT, pliegue $K"
    $PY scripts/evaluate_ignition.py --model_path "$M/ignition_convlstm_v2$ET.pth" \
        --split $SPLIT --pliegues-pixel "$PL" --pliegue $K --out "$OUT" \
        > "$LOGS/eval_${SPLIT}_convlstm$ET.log" 2>&1 || { echo "FALLO evaluando $SPLIT"; exit 1; }
  fi
done
echo "[$(date +%H:%M)] fin"
