#!/usr/bin/env bash
# Regenera los parches de ignicion con la semilla por mes (50bd0e3) en un
# directorio NUEVO, sin tocar patches_temporal_strict_FULL, y despues ajusta las
# lineas base sobre ellos (que tambien escriben la cache que usa
# scripts/exploracion/ignicion_negativos_fijos.py para medir la repeticion).
#
# Ocupa el disco externo ~1 dia. Uno solo a la vez en todo el equipo: avisar a
# las otras sesiones antes. Reanudable: relanzar con REANUDAR=1.
#
#   bash scripts/exploracion/regenerar_ignicion_v3.sh            # todo
#   PASO=parches bash scripts/exploracion/regenerar_ignicion_v3.sh
#   PASO=lineas_base bash scripts/exploracion/regenerar_ignicion_v3.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

D="/Volumes/Erick /fireeye/data"
OUT="$D/patches_temporal_strict_FULL_v3"
PASO="${PASO:-todo}"
mkdir -p logs

# Montado de verdad y en su sitio: al caerse, macOS deja /Volumes/Erick  como
# carpeta vacia de root, y al reconectar puede montarlo como «/Volumes/Erick  1».
montado() { mount | grep -qF " on /Volumes/Erick  (" && [ -d "$D" ]; }

esperar_disco() {
  montado && return 0
  echo "$(date '+%F %T') disco externo no montado en /Volumes/Erick ; esperando..." \
    | tee -a logs/precompute_v3.log
  until montado; do sleep 30; done
  sleep 60   # que termine de montar antes de cargarle trabajo
  echo "$(date '+%F %T') disco de vuelta" | tee -a logs/precompute_v3.log
}

esperar_disco

if [ "$PASO" = todo ] || [ "$PASO" = parches ]; then
  libres_gb=$(df -g "$D" | awk 'NR==2 {print $4}')
  echo "Libres en el disco externo: ${libres_gb} GB (hacen falta ~260)"
  # Si ya hay parte generada, cuenta lo que falta, no los 260 GB enteros.
  if [ ! -d "$OUT" ] && [ "$libres_gb" -lt 260 ]; then
    echo "No cabe. Decidir que se borra antes."; exit 1
  fi

  # El disco se cae (3 veces el 20/21-11). precompute_data.py para en el primer
  # mes que falla y se reanuda desde su estado.json; aqui se espera a que el
  # disco vuelva y se relanza. Si falla CON el disco montado, el error es otro y
  # no se reintenta. Tope de reintentos por si acaso.
  intentos=0
  while :; do
    extra=()
    { [ "${REANUDAR:-0}" = 1 ] || [ -d "$OUT" ]; } && extra+=(--resume)
    # Mismo comando que el conjunto entregado (todos los incendios, 2012-2024,
    # ratio 2:1), sin test_deployment: no lo usa nadie y multiplica el tamanyo.
    set +e
    .venv/bin/python scripts/precompute_data.py \
        --split temporal_strict --all_fires \
        --start_year 2012 --end_year 2024 \
        --out_dir "$OUT" ${extra[@]+"${extra[@]}"} 2>&1 | tee -a logs/precompute_v3.log
    rc=${PIPESTATUS[0]}
    set -e
    [ "$rc" = 0 ] && break
    intentos=$((intentos + 1))
    if montado; then
      # Puede haberse caido y vuelto en menos de un minuto (pasó a las 00:11).
      # Un error de verdad se repite igual; a la tercera vez se para.
      fallos_montado=$((${fallos_montado:-0} + 1))
      if [ "$fallos_montado" -ge 3 ]; then
        echo "3 fallos con el disco montado (rc=$rc): no es una caida. Parado." | tee -a logs/precompute_v3.log
        exit "$rc"
      fi
      sleep 60
    fi
    [ "$intentos" -lt 20 ] || { echo "20 caidas del disco. Parado."; exit 1; }
    esperar_disco
  done

  # Con --all_fires los positivos no dependen de la semilla: train/val/test
  # deben salir con 94.365 / 24.309 / 13.059 muestras o muy cerca (solo los
  # negativos pueden quedarse cortos si el rechazo agota los intentos).
  # Si no cuadra exacto, se para aqui: o el comando no es el del conjunto
  # entregado (reconstruido de su estado.json: 2012-01..2024-12, sin
  # test_deployment, ratios por defecto) o algo ha fallado, y entrenar encima
  # no tiene sentido.
  esperado_train=94365; esperado_val=24309; esperado_test=13059
  ok=1
  for s in train val test; do
    n=$(find "$OUT/$s" -name 'patch_*.pt' | wc -l | tr -d ' ')
    e_var="esperado_$s"; e=${!e_var}
    echo "$s: $n parches (esperados $e)" | tee -a logs/precompute_v3.log
    [ "$n" = "$e" ] || ok=0
  done
  if [ "$ok" != 1 ]; then
    echo "Los recuentos no cuadran con el conjunto entregado. Parado antes de las lineas base." \
      | tee -a logs/precompute_v3.log
    exit 2
  fi
fi

if [ "$PASO" = todo ] || [ "$PASO" = lineas_base ]; then
  .venv/bin/python scripts/baselines_ignicion.py \
      --data_dir "$OUT" --limite_train 100000 \
      --out outputs/baselines_ignicion_v3.json \
      --cache "$D/cache_baselines_ignicion_v3.npz" \
      --guardar-modelos "$D/modelos_ablaciones/baselines_ignicion_v3" \
      2>&1 | tee -a logs/baselines_ignicion_v3.log
fi
