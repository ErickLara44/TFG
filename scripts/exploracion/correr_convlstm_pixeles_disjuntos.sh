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

COMUN=(--arquitectura convlstm --modelos-dir "$M" --batch-size 16 --workers 4
       --pliegues-pixel "$PL" --pliegue $K --etiqueta "$ET")
PARCIAL="$M/ignition_convlstm_v2${ET}_parcial.pth"

# El disco externo tiene apagones de segundos en los que deja de encontrar
# ficheros que existen; el dataset los cuenta como ilegibles y aborta al pasar
# del 1 %. El 20-11 tumbo el primer intento a los dos minutos. Por eso:
#   - si falla sin haber guardado ninguna epoca, se reintenta (hasta 3 veces);
#   - si falla con un parcial guardado, se cierra desde el parcial, que es como
#     se cerro la ConvLSTM entregada. El JSON de metricas dice `interrumpida`.
INTENTO=0
while [ ! -f "$M/ignition_convlstm_v2$ET.pth" ]; do
  INTENTO=$((INTENTO + 1))
  [ "$(libre)" -ge 3 ] || { echo "PARO: solo $(libre) GB libres en el interno"; exit 2; }
  echo "[$(date +%H:%M)] entrena convlstm, pixeles disjuntos, pliegue $K (intento $INTENTO)"
  caffeinate -ims $PY -m src.train "${COMUN[@]}" --epochs 15 --paciencia 3 --semilla 42 \
      > "$LOGS/train_convlstm${ET}_intento$INTENTO.log" 2>&1 &
  PID=$!
  while kill -0 $PID 2>/dev/null; do
    if [ "$(libre)" -lt 2 ]; then
      echo "[$(date +%H:%M)] PARO: $(libre) GB libres en el interno; se mata el entrenamiento"
      pkill -P $PID; kill $PID; wait $PID 2>/dev/null
      echo "queda el parcial, si lo hay: $PARCIAL"; exit 3
    fi
    sleep 60
  done
  if wait $PID; then
    tr '\r' '\n' < "$LOGS/train_convlstm${ET}_intento$INTENTO.log" | grep -E "🎯|⏹" | tail -2
    break
  fi
  echo "[$(date +%H:%M)] el intento $INTENTO fallo:"
  tr '\r' '\n' < "$LOGS/train_convlstm${ET}_intento$INTENTO.log" | grep -E "Error|PARO" | tail -2
  if [ -f "$PARCIAL" ]; then
    echo "[$(date +%H:%M)] hay parcial: se cierra desde el"
    $PY -m src.train "${COMUN[@]}" --epochs 15 --finalizar-desde "$PARCIAL" \
        > "$LOGS/finalizar_convlstm$ET.log" 2>&1 || { echo "FALLO al cerrar desde el parcial"; exit 1; }
    tr '\r' '\n' < "$LOGS/finalizar_convlstm$ET.log" | grep -E "🔁|🎯" | tail -2
    break
  fi
  [ $INTENTO -lt 3 ] || { echo "FALLO: tres intentos sin llegar a guardar una epoca"; exit 1; }
  sleep 120
done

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
