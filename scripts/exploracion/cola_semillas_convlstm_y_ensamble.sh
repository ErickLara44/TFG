#!/usr/bin/env bash
# Sustituye a la cola de ensamble que no llego a correr: la cadena A3 murio el
# 06-12 a las 15:00 porque el disco externo estuvo fuera mas de una hora
# mientras entrenaba la ConvLSTM de ignicion s1. Este guion se repone solo de
# esas caidas: espera al disco y repite el paso que fallo.
#
#   1. combinacion XGBoost + redes con lo que ya hay (ConvLSTM solo s42).
#      Se guarda aparte como provisional: la regla fijada pide la media de las
#      semillas de la ConvLSTM, y esa es la cifra que se reporta (paso 3)
#   2. ConvLSTM de ignicion v3 semillas 1 y 2, mismos argumentos que la s42.
#      Sin estado del optimizador en el parcial, cada semilla empieza de cero;
#      con la semilla fija el resultado es el mismo que sin la caida
#   3. predicciones de las semillas nuevas y combinacion final
set -uo pipefail
cd "$(dirname "$0")/../.."
D="/Volumes/Erick /fireeye/data"
OUT_IGN="$D/patches_temporal_strict_FULL_v3"
M_IGN="models/negv3"
LOG="logs/cola_semillas_convlstm_ensamble.log"
PY=.venv/bin/python
MAX_INTENTOS=4
paso() { echo "$(date '+%F %T') == $*" | tee -a "$LOG"; }

esperar_disco() {
  if [ ! -d "$OUT_IGN/train" ]; then
    paso "disco fuera: espero a que vuelva"
    until [ -d "$OUT_IGN/train" ]; do sleep 30; done
    sleep 60
    paso "disco de vuelta"
  fi
}

# Repite "$@" mientras falle por el disco; un fallo con el disco presente y sin
# rastro de desmontaje en el registro es un error de verdad y para la cola.
con_reintentos() {
  local nombre="$1" registro="$2"; shift 2
  local i antes
  for i in $(seq 1 $MAX_INTENTOS); do
    esperar_disco
    paso "$nombre (intento $i)"
    antes=$(wc -c < "$registro" 2>/dev/null || echo 0)
    "$@" 2>&1 | tee -a "$registro"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    # solo lo escrito en este intento: el registro guarda caidas anteriores
    if [ -d "$OUT_IGN/train" ] && ! tail -c +$((antes + 1)) "$registro" | grep -qE \
        "no ha vuelto en|No such file or directory: '/Volumes/|Input/output error"; then
      paso "fallo en $nombre con el disco presente: paro"; exit 1
    fi
    paso "$nombre fallo por el disco: reintento"
  done
  paso "$nombre: $MAX_INTENTOS intentos fallidos, paro"; exit 1
}

combinar() {
  con_reintentos "predicciones por parche ($1)" "$LOG" \
    $PY scripts/exploracion/predicciones_ignicion_v3.py --split val test
  paso "combinar ($1)"
  $PY scripts/exploracion/ensamble_ignicion_v3.py 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] || { paso "fallo combinando ($1)"; exit 1; }
}

[ -f "$M_IGN/preds_xgb_ajustado_v3.npz" ] || { paso "faltan las predicciones de XGBoost"; exit 1; }

# 1. provisional, con la ConvLSTM s42 sola
if [ ! -f outputs/ensamble_ignicion_v3_provisional_s42.json ]; then
  combinar "provisional, ConvLSTM s42"
  cp outputs/ensamble_ignicion_v3.json outputs/ensamble_ignicion_v3_provisional_s42.json
  paso "PROVISIONAL TERMINADA"
fi

# 2. semillas 1 y 2
for sem in 1 2; do
  et="_negv3_s$sem"; ck="$M_IGN/ignition_convlstm_v2$et.pth"
  if [ ! -f "$ck" ]; then
    con_reintentos "entrenar convlstm de ignicion semilla $sem" "logs/train_convlstm$et.log" \
      $PY -m src.train --arquitectura convlstm --patches "$OUT_IGN" --modelos-dir "$M_IGN" \
        --epochs 30 --paciencia 5 --batch-size 16 --aumento-centrado --semilla "$sem" \
        --etiqueta "$et"
    [ -f "$ck" ] || { paso "el entrenamiento de la semilla $sem no dejo $ck"; exit 1; }
  fi
  for s in val test; do
    o="outputs/${s}_results_convlstm$et.json"
    [ -f "$o" ] && continue
    con_reintentos "evaluar convlstm $sem en $s" "$LOG" \
      $PY scripts/evaluate_ignition.py --data_dir "$OUT_IGN" --model_path "$ck" \
        --split "$s" --out "$o"
  done
  paso "SEMILLA $sem TERMINADA"
done

# 3. final, con las tres semillas de la ConvLSTM
combinar "final, ConvLSTM s42+s1+s2"
paso "COLA SEMILLAS Y ENSAMBLE TERMINADA"
