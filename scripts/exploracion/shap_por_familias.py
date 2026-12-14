#!/usr/bin/env python3
"""Atribucion SHAP agrupada por familias de variables, y estaticas frente a dinamicas.

Solo reagrupa los `por_canal` ya calculados (no recalcula SHAP). La suma de una
familia es la suma de |SHAP| medio de sus canales, en fraccion del total del
modelo. Variables correlacionadas dentro de una familia se reparten la
atribucion entre si; sumarlas por familia es justo lo que corrige ese reparto.
Un canal que no case con ninguna familia es un error, no un «otros».

    .venv/bin/python scripts/exploracion/shap_por_familias.py
"""
import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
OUT = RAIZ / "outputs/shap_por_familias.json"

FAMILIAS = (
    ("meteorologia", r"^(FWI|LST|t2m_|RH_|wind_|total_precipitation|surface_pressure)"),
    ("humedad_del_suelo", r"^SWI_"),
    ("vegetacion", r"^(NDVI|LAI)$"),
    ("cobertura_y_combustible", r"^CLC_"),
    ("relieve_e_hidrografia", r"^(elevation|slope|aspect_|is_waterbody|dist_to_waterways)"),
    ("presencia_humana", r"^(popdens|dist_to_roads|dist_to_railways|is_natura2000)"),
    ("calendario", r"^(day_of_year|is_holiday|is_weekend)"),
    ("fuego_de_hoy", r"^fire_state$"),
)
# Estaticas: no cambian de un dia a otro (el CLC cambia por inventario, no por dia).
ESTATICAS = {"cobertura_y_combustible", "relieve_e_hidrografia", "presencia_humana"}

FUENTES = {
    "ignicion_convlstm": ("outputs/shap_ignicion_v3_m7_n200.json", ("convlstm", "por_canal")),
    "ignicion_xgboost_parche": ("outputs/shap_ignicion_v3_m7_n200.json", ("xgboost_parche", "por_canal")),
    "propagacion_convlstm_media": ("outputs/shap_propagacion_a3_convlstm_s42_m7.json", ("red", "por_canal")),
    "propagacion_cnn_media": ("outputs/shap_propagacion_a3_cnn_s42_m7.json", ("red", "por_canal")),
    "propagacion_convlstm_contraste": ("outputs/shap_propagacion_a3_convlstm_s42_m7_contraste.json", ("red", "por_canal")),
    "propagacion_cnn_contraste": ("outputs/shap_propagacion_a3_cnn_s42_m7_contraste.json", ("red", "por_canal")),
}


def familia(canal):
    for nombre, patron in FAMILIAS:
        if re.match(patron, canal):
            return nombre
    raise SystemExit(f"el canal {canal!r} no casa con ninguna familia")


def main():
    res = {"familias": {n: p for n, p in FAMILIAS}, "estaticas": sorted(ESTATICAS), "modelos": {}}
    for clave, (ruta, camino) in FUENTES.items():
        d = json.loads((RAIZ / ruta).read_text())
        for k in camino:
            d = d[k]
        total = sum(d.values())
        fam, n = {}, {}
        for canal, v in d.items():
            f = familia(canal)
            fam[f] = fam.get(f, 0.0) + v / total
            n[f] = n.get(f, 0) + 1
        fam = dict(sorted(fam.items(), key=lambda kv: -kv[1]))
        # la suma favorece a las familias con muchos canales (meteorologia 15,
        # orientacion 9): la media por canal da la otra cara
        media = {f: fam[f] / n[f] for f in fam}
        est = sum(v for f, v in fam.items() if f in ESTATICAS)
        res["modelos"][clave] = {"fuente": ruta, "por_familia": fam, "canales": n,
                                 "media_por_canal": media,
                                 "estaticas": est, "dinamicas": 1 - est}
        print(f"\n{clave}  (estaticas {est:.0%}, dinamicas {1 - est:.0%})")
        for f, v in fam.items():
            print(f"   {f:26s} {v:6.1%}   ({n[f]:2d} canales, {media[f]:5.1%} por canal)")
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\n✓ {OUT}")


if __name__ == "__main__":
    main()
