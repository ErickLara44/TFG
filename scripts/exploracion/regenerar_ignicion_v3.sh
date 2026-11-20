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

[ -d "$D" ] || { echo "Disco externo no montado: $D"; exit 1; }

if [ "$PASO" = todo ] || [ "$PASO" = parches ]; then
  libres_gb=$(df -g "$D" | awk 'NR==2 {print $4}')
  echo "Libres en el disco externo: ${libres_gb} GB (hacen falta ~260)"
  [ "$libres_gb" -ge 260 ] || { echo "No cabe. Decidir que se borra antes."; exit 1; }

  extra=()
  [ "${REANUDAR:-0}" = 1 ] && extra+=(--resume)
  # Mismo comando que el conjunto entregado (todos los incendios, 2012-2024,
  # ratio 2:1), sin test_deployment: no lo usa nadie y multiplica el tamanyo.
  .venv/bin/python scripts/precompute_data.py \
      --split temporal_strict --all_fires \
      --start_year 2012 --end_year 2024 \
      --out_dir "$OUT" "${extra[@]}" 2>&1 | tee -a logs/precompute_v3.log

  # Con --all_fires los positivos no dependen de la semilla: train/val/test
  # deben salir con 94.365 / 24.309 / 13.059 muestras o muy cerca (solo los
  # negativos pueden quedarse cortos si el rechazo agota los intentos).
  for s in train val test; do
    n=$(find "$OUT/$s" -name 'patch_*.pt' | wc -l | tr -d ' ')
    echo "$s: $n parches"
  done | tee -a logs/precompute_v3.log
fi

if [ "$PASO" = todo ] || [ "$PASO" = lineas_base ]; then
  .venv/bin/python scripts/baselines_ignicion.py \
      --data_dir "$OUT" --limite_train 100000 \
      --out outputs/baselines_ignicion_v3.json \
      --cache "$D/cache_baselines_ignicion_v3.npz" \
      --guardar-modelos "$D/modelos_ablaciones/baselines_ignicion_v3" \
      2>&1 | tee -a logs/baselines_ignicion_v3.log
fi
