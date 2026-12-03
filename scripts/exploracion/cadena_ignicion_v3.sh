#!/usr/bin/env bash
# Todo lo de ignicion sobre los parches con negativos variados (FULL_v3), en
# serie y sin intervencion. Se lanza cuando regenerar_ignicion_v3.sh PASO=parches
# ha terminado bien (recuentos exactos). ~2 dias de disco externo.
#
#   1. lineas base con el train completo (y la cache tabular)       ~2 h
#   2. puerta: los negativos de test ya no estan en pixeles vistos   segundos
#   3. ConvLSTM, lote 16, aumento centrado, hasta 30 epocas          hasta ~20 h
#   4. CNN, igual                                                    hasta ~20 h
#   5. series centrales y LSTM con semillas 42, 1 y 2, lote 16       ~5 h
#
# Cada paso se salta si su salida ya existe, asi que relanzar continua por donde
# iba. Un paso que falla para la cadena (set -e). Los checkpoints van al disco
# INTERNO (pesan MB): un torch.save al externo durante una caida mataria la
# corrida. Los lectores de parches esperan al disco desmontado (ed14916).
set -euo pipefail
cd "$(dirname "$0")/../.."

D="/Volumes/Erick /fireeye/data"
OUT="$D/patches_temporal_strict_FULL_v3"
M="models/negv3"
E="_negv3"
LOG="logs/cadena_ignicion_v3.log"
# Hasta 30 epocas con parada temprana si 5 seguidas no mejoran el AUPRC de val
# (Erick, 03-12). Antes, 15 y paciencia 3.
EPOCAS="${EPOCAS:-30}"
PACIENCIA="${PACIENCIA:-5}"
PY=.venv/bin/python
mkdir -p "$M" logs

paso() { echo "$(date '+%F %T') == $*" | tee -a "$LOG"; }

# Espera a que regenerar_ignicion_v3.sh termine con los recuentos exactos. Las
# marcas son las que escribe ese guion; «Parado en AAAA-MM» de precompute_data.py
# no cuenta como final, porque el envoltorio reanuda.
until grep -q "^RECUENTOS OK" logs/precompute_v3.log 2>/dev/null; do
  if grep -qE "no es una caida\. Parado\.|caidas del disco\. Parado\.|recuentos no cuadran|No cabe\.|no se reanuda" \
       logs/precompute_v3.log logs/regenerar_v3_lanzador.log 2>/dev/null; then
    paso "la generacion de parches se ha parado sin terminar: no se encadena nada"; exit 1
  fi
  sleep 120
done

# 1. Lineas base (y cache_baselines_ignicion_v3.npz)
if [ ! -f outputs/baselines_ignicion_v3.json ]; then
  if pgrep -f "baselines_ignicion.py --data_dir" >/dev/null; then
    # Relanzada con las lineas base ya en marcha (03-12): se esperan, no se repiten.
    paso "lineas base ya en marcha: espero a que acaben"
    while pgrep -f "baselines_ignicion.py --data_dir" >/dev/null; do sleep 60; done
    [ -f outputs/baselines_ignicion_v3.json ] \
      || { paso "las lineas base acabaron sin escribir su salida"; exit 1; }
  else
    paso "lineas base"
    mkdir -p models/negv3
    PASO=lineas_base bash scripts/exploracion/regenerar_ignicion_v3.sh
  fi
fi

# 2. Puerta
paso "repeticion de pixeles negativos"
$PY scripts/exploracion/repeticion_negativos.py \
    --cache "$M/cache_baselines_ignicion_v3.npz" 2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" = 0 ] || { paso "PUERTA CERRADA: los negativos siguen repetidos"; exit 3; }

red() {  # red <arquitectura>
  local a=$1 ck="$M/ignition_$1_v2$E.pth"
  if [ ! -f "$ck" ]; then
    paso "entrenar $a"
    $PY -m src.train --arquitectura "$a" --patches "$OUT" --modelos-dir "$M" \
        --epochs "$EPOCAS" --paciencia "$PACIENCIA" --batch-size 16 --aumento-centrado \
        --etiqueta "$E" 2>&1 | tee -a "logs/train_${a}$E.log"
    [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo entrenando $a"; exit 1; }
  fi
  for s in val test; do
    local o="outputs/${s}_results_${a}$E.json"
    [ -f "$o" ] && continue
    paso "evaluar $a en $s"
    $PY scripts/evaluate_ignition.py --data_dir "$OUT" --model_path "$ck" \
        --split "$s" --out "$o" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo evaluando $a en $s"; exit 1; }
  done
}

# 3 y 4
red convlstm
red cnn

# 5. LSTM sobre la serie del pixel central
SERIES="$M/series_ignicion_v3.npz"
if [ ! -f "$SERIES" ]; then
  paso "extraer series"
  $PY scripts/extraer_series_ignicion.py --patches "$OUT" --salida "$SERIES" 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo extrayendo series"; exit 1; }
fi
for sem in 42 1 2; do
  et="${E}_s$sem"; ck="$M/ignition_lstm_v2$et.pth"
  if [ ! -f "$ck" ]; then
    paso "entrenar lstm semilla $sem"
    $PY -m src.train --arquitectura lstm --series "$SERIES" --modelos-dir "$M" \
        --epochs "$EPOCAS" --paciencia "$PACIENCIA" --batch-size 16 --semilla "$sem" \
        --etiqueta "$et" 2>&1 | tee -a "logs/train_lstm$et.log"
    [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo entrenando lstm $sem"; exit 1; }
  fi
  for s in val test; do
    o="outputs/${s}_results_lstm$et.json"
    [ -f "$o" ] && continue
    paso "evaluar lstm $sem en $s"
    $PY scripts/evaluate_ignition.py --data_dir "$OUT" --model_path "$ck" \
        --split "$s" --out "$o" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo evaluando lstm $sem en $s"; exit 1; }
  done
done

paso "CADENA TERMINADA"
