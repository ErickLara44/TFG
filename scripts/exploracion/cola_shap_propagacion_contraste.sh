#!/bin/bash
# SHAP de propagacion A3 con objetivo "contraste" (cerca del frente - lejos),
# ConvLSTM y CNN s42, dos tandas de incendios de test (7 y 8), nsamples 200.
cd "$(dirname "$0")/../.."
for m in 7 8; do
  for a in convlstm cnn; do
    echo "== $a m$m $(date '+%H:%M')"
    .venv/bin/python scripts/exploracion/explicar_propagacion_shap_a3.py \
      --arquitectura "$a" --semilla "$m" --nsamples 200 --objetivo contraste || echo "FALLO $a m$m"
  done
done
echo "FIN $(date '+%H:%M')"
