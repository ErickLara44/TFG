#!/usr/bin/env bash
# Propagacion sin las fugas de NDVI/LAI y CLC (A3, 03-12), en serie y sin
# intervencion, DESPUES de la cadena de ignicion v3. Despues van las semillas
# 1 y 2 de la ConvLSTM de ignicion v3. El orden lo decidio Erick el 04-12:
# primero propagacion, porque sus cifras de hoy no valen, y las semillas
# solo afinan una cifra que ya es valida.
#
#   0. espera a «CADENA TERMINADA» de cadena_ignicion_v3.sh: un solo trabajo
#      en el disco externo a la vez
#   1. regenera spread_firms en patches/spread_firms_a3, sin pisar spread_firms.
#      Puerta: el manifiesto lleva clc por_anyo y retardo 20, y las muestras
#      no se alejan mas de un 5 % de las 2.001 de spread_firms
#   2. lineas base de propagacion sobre spread_firms_a3
#   3. ConvLSTM, CNN y LSTM con las semillas 42/1/2/3. Mismos argumentos que
#      la corrida del 15-11 (docs/superpowers/plans/2026-11-15-propagacion-firms.md,
#      Task 5), con los checkpoints en el disco INTERNO
#   4. ConvLSTM de ignicion v3 con las semillas 1 y 2, igual que la s42
#
# Cada paso se salta si su salida ya existe: relanzar continua por donde iba.
set -euo pipefail
cd "$(dirname "$0")/../.."

D="/Volumes/Erick /fireeye/data"
SP="$D/patches/spread_firms_a3"
MS="models/spread_a3"
V="spread_firms_a3"
OUT_IGN="$D/patches_temporal_strict_FULL_v3"
M_IGN="models/negv3"
LOG="logs/cadena_propagacion_a3.log"
PY=.venv/bin/python
mkdir -p "$MS" logs

paso() { echo "$(date '+%F %T') == $*" | tee -a "$LOG"; }
# Con set -e y pipefail, un paso que falla sale antes de su «paso fallo ...»:
# que al menos quede en el log donde se paro.
trap 'paso "fallo: parado en la linea $LINENO"' ERR

# 0. La cadena de ignicion tiene que haber terminado bien
until grep -q "CADENA TERMINADA" logs/cadena_ignicion_v3.log 2>/dev/null; do
  if grep -qE "== fallo|PUERTA CERRADA|se ha parado sin terminar" logs/cadena_ignicion_v3.log 2>/dev/null; then
    paso "la cadena de ignicion v3 ha fallado: no se encadena nada"; exit 1
  fi
  if ! pgrep -f "cadena_ignicion_v3.sh" >/dev/null; then
    sleep 10   # pudo escribir «CADENA TERMINADA» y salir entre las dos comprobaciones
    grep -q "CADENA TERMINADA" logs/cadena_ignicion_v3.log 2>/dev/null && break
    paso "la cadena de ignicion v3 ya no corre y no termino: no se encadena nada"; exit 1
  fi
  sleep 120
done
paso "cadena de ignicion v3 terminada: empieza propagacion A3"

# 1. Muestras
if ! grep -q '"muestras"' "$SP/manifiesto.json" 2>/dev/null; then
  paso "regenerar spread_firms en $SP"
  $PY scripts/prepare_spread_patches.py --estado firms --salida "$SP" 2>&1 | tee -a "logs/prepare_$V.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo regenerando $V"; exit 1; }
fi
$PY - "$SP/manifiesto.json" <<'EOF' 2>&1 | tee -a "$LOG"
import json, sys
m = json.load(open(sys.argv[1]))
ok = m.get("clc") == "por_anyo" and m.get("retardo_vegetacion") == 20 and m.get("fuente_estado") == "firms"
n = m.get("muestras", 0)
print(f"manifiesto: {n} muestras {m.get('ficheros_por_split')}, clc {m.get('clc')}, "
      f"retardo {m.get('retardo_vegetacion')}, descartes {m.get('descartes_del_indice')}")
if not ok or abs(n - 2001) > 0.05 * 2001:
    print("PUERTA A3 CERRADA: contrato o recuento fuera de lo esperado"); sys.exit(2)
print("PUERTA A3 OK")
EOF
[ "${PIPESTATUS[0]}" = 0 ] || { paso "PUERTA A3 CERRADA"; exit 2; }

# 2. Lineas base
if [ ! -f "outputs/baselines_$V.json" ]; then
  paso "lineas base de propagacion"
  $PY scripts/baselines_spread.py --datos "$SP" --out "outputs/baselines_$V.json" 2>&1 | tee -a "logs/baselines_$V.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo en las lineas base de propagacion"; exit 1; }
fi

# 3. Redes de propagacion
for arq in convlstm cnn lstm; do
  for s in 42 1 2 3; do
    ck="$MS/${V}_${arq}_s$s.pth"
    res="outputs/resultados_${V}_${arq}_s$s.json"
    [ -f "$res" ] && continue
    if [ ! -f "$ck" ]; then
      paso "entrenar propagacion $arq semilla $s"
      $PY scripts/train_spread.py --arquitectura "$arq" --rasgos v2 --augmentacion espejo \
          --hidden 32 64 --epocas 40 --paciencia 8 --semilla "$s" \
          --datos "$SP" --salida "$ck" --historial "outputs/historial_${V}_${arq}_s$s.json" \
          2>&1 | tee -a "logs/train_${V}_${arq}_s$s.log"
      [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo entrenando propagacion $arq $s"; exit 1; }
    fi
    paso "evaluar propagacion $arq semilla $s"
    $PY scripts/evaluate_spread.py --checkpoint "$ck" --datos "$SP" \
        --baselines "outputs/baselines_$V.json" --out "$res" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo evaluando propagacion $arq $s"; exit 1; }
  done
done
paso "PROPAGACION A3 TERMINADA"

# 4. Semillas 1 y 2 de la ConvLSTM de ignicion v3, con los argumentos de la s42
for sem in 1 2; do
  et="_negv3_s$sem"; ck="$M_IGN/ignition_convlstm_v2$et.pth"
  if [ ! -f "$ck" ]; then
    paso "entrenar convlstm de ignicion semilla $sem"
    $PY -m src.train --arquitectura convlstm --patches "$OUT_IGN" --modelos-dir "$M_IGN" \
        --epochs 30 --paciencia 5 --batch-size 16 --aumento-centrado --semilla "$sem" \
        --etiqueta "$et" 2>&1 | tee -a "logs/train_convlstm$et.log"
    [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo entrenando convlstm $sem"; exit 1; }
  fi
  for s in val test; do
    o="outputs/${s}_results_convlstm$et.json"
    [ -f "$o" ] && continue
    paso "evaluar convlstm $sem en $s"
    $PY scripts/evaluate_ignition.py --data_dir "$OUT_IGN" --model_path "$ck" \
        --split "$s" --out "$o" 2>&1 | tee -a "$LOG"
    [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo evaluando convlstm $sem en $s"; exit 1; }
  done
done
paso "COLA A3 TERMINADA"
