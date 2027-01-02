r"""Genera las cifras y tablas del capitulo de Resultados desde outputs/*.json.

Ningun numero del capitulo se teclea a mano (spec 2026-12-04-capitulo-resultados,
enfoque A). Este guion lee los JSON medidos y escribe:

    docs/memoria/generado/cifras.tex            macros \cif...
    docs/memoria/generado/tab_*.tex             cuerpos de tabla

Cada macro lleva al lado, en un comentario, el JSON y la clave de donde sale.
Si una clave no existe, el guion aborta: una cifra ausente es un error, no un
hueco que rellenar.

Uso:
    .venv/bin/python scripts/memoria/cifras_resultados.py

Las pocas cifras que no estan en ningun JSON de outputs/ van en CONSTANTES, con
la fuente medida que las respalda. Son recuentos del conjunto de datos, no
resultados de modelos.
"""

from __future__ import annotations

import ast
import json
import math
import statistics
from pathlib import Path

from scipy.stats import spearmanr

RAIZ = Path(__file__).resolve().parents[2]
OUT = RAIZ / "outputs"
DEST = RAIZ / "docs" / "memoria" / "generado"

# Recuentos que no viven en outputs/ (fuente entre parentesis).
CONSTANTES = {
    # manifiesto.json de patches/spread_firms_a3 en el disco externo (registro del plan, 06-12)
    "PropIncendiosTrain": 1216,
    "PropIncendiosVal": 458,
    # IgnitionDataset con RADIO_FUEGO_ACTIVO = 2 frente a 0 (registro del plan, 03-12)
    "IgnPctJuntoFuegoActivo": 24,
}

macros: list[tuple[str, str, str]] = []


# ----------------------------------------------------------------------------
# lectura y formato
# ----------------------------------------------------------------------------

_cache: dict[str, dict] = {}


def J(nombre: str) -> dict:
    if nombre not in _cache:
        _cache[nombre] = json.loads((OUT / nombre).read_text())
    return _cache[nombre]


def leer(nombre: str, *claves):
    x = J(nombre)
    for c in claves:
        try:
            x = x[c]
        except (KeyError, IndexError, TypeError) as exc:
            raise SystemExit(f"falta {nombre}:{'/'.join(map(str, claves))} ({c!r})") from exc
    return x


def dec(x: float, d: int = 3) -> str:
    """0.7445 -> 0{,}744 (coma decimal, valido en texto y en modo matematico)."""
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        return "$-$" + s[1:].replace(".", "{,}")
    return s.replace(".", "{,}")


def dec_signo(x: float, d: int = 3) -> str:
    s = f"{abs(x):.{d}f}".replace(".", "{,}")
    return ("$+$" if x >= 0 else "$-$") + s


def miles(n: float) -> str:
    n = int(round(n))
    s = f"{n:,}".replace(",", "\\,")
    return s


def pct(x: float, d: int = 0) -> str:
    """0.2697 -> 27\\,\\% """
    return dec(100 * x, d) + "\\,\\%"


def ic(par, d: int = 3) -> str:
    return f"[{dec(par[0], d)}; {dec(par[1], d)}]"


def ic_signo(par, d: int = 3) -> str:
    return f"[{dec_signo(par[0], d)}; {dec_signo(par[1], d)}]"


def cient(x: float, d: int = 1) -> str:
    """1.2997e-05 -> 1{,}3\\cdot10^{-5} en modo matematico."""
    e = math.floor(math.log10(abs(x)))
    m = x / 10**e
    return f"${dec(m, d)}\\cdot10^{{{e}}}$"


def p_valor(p: float) -> str:
    if p < 0.001:
        return "$<0{,}001$"
    return dec(p, 3)


def M(nombre: str, valor: str, fuente: str) -> None:
    assert nombre.isalpha(), nombre
    macros.append((nombre, valor, fuente))


def media_sd(valores):
    m = statistics.mean(valores)
    s = statistics.stdev(valores) if len(valores) > 1 else float("nan")
    return m, s


# ----------------------------------------------------------------------------
# IGNICION
# ----------------------------------------------------------------------------

RP = "remuestreo_pareado.json"
IGN = ("ignicion", "dia")
NOMBRES_IGN = {
    "fwi_solo": "Fwi",
    "logistica": "Log",
    "xgboost_central": "XgbCentral",
    "random_forest": "Rf",
    "xgboost_temporal": "XgbTemporal",
    "lstm": "LSTM",
    "cnn": "CNN",
    "convlstm": "ConvLSTM",
    "xgboost_parche": "XgbPublicado",
    "xgboost_parche_ajustado": "Xgb",
    "ensamble_elegido": "Ens",
}


def ignicion() -> None:
    bl = "baselines_ignicion_v3.json"
    pt = leer(bl, "logistica_pixel_central", "parches")
    M("IgnNTrain", miles(pt["train"]["usados"]), f"{bl}:logistica_pixel_central/parches/train/usados")
    M("IgnNVal", miles(pt["val"]["usados"]), f"{bl}:.../val/usados")
    M("IgnNTest", miles(leer(RP, "ignicion", "n")), f"{RP}:ignicion/n")
    M("IgnPosTest", miles(leer(RP, "ignicion", "positivos")), f"{RP}:ignicion/positivos")
    M("IgnDiasTest", miles(leer(RP, *IGN, "bloques")), f"{RP}:ignicion/dia/bloques")
    M("IgnSemanasTest", miles(leer(RP, "ignicion", "semana", "bloques")), f"{RP}:ignicion/semana/bloques")
    M("Remuestreos", miles(leer(RP, "B")), f"{RP}:B")

    for clave, nom in NOMBRES_IGN.items():
        for met in ("auprc", "auroc"):
            v = leer(RP, *IGN, "modelos", clave, met)
            Met = met.capitalize()
            M(f"Ign{nom}{Met}", dec(v["valor"]), f"{RP}:ignicion/dia/modelos/{clave}/{met}/valor")
            M(f"Ign{nom}{Met}IC", ic(v["ic95"]), f"{RP}:.../{clave}/{met}/ic95")

    # diferencias pareadas
    nombres_cmp = {
        ("ensamble_elegido", "xgboost_parche_ajustado"): "EnsXgb",
        ("xgboost_parche_ajustado", "convlstm"): "XgbConvLSTM",
        ("ensamble_elegido", "convlstm"): "EnsConvLSTM",
        ("convlstm", "cnn"): "ConvLSTMCNN",
        ("convlstm", "lstm"): "ConvLSTMLSTM",
        ("xgboost_parche", "xgboost_temporal"): "ParcheTemporal",
        ("xgboost_temporal", "xgboost_central"): "TemporalCentral",
    }
    filas = []
    sig_auprc = {}
    for met in ("auprc", "auroc"):
        for c in leer(RP, *IGN, "comparaciones", met):
            k = nombres_cmp[(c["a"], c["b"])]
            sig = c["p_holm"] < 0.05
            if met == "auprc":
                sig_auprc[k] = sig
                M(f"IgnDif{k}", dec_signo(c["diferencia"]), f"{RP}:ignicion/dia/comparaciones/auprc/{c['a']}-{c['b']}")
                M(f"IgnDif{k}IC", ic_signo(c["ic95"]), f"{RP}:.../ic95")
                M(f"IgnDif{k}P", p_valor(c["p_holm"]), f"{RP}:.../p_holm")
                filas.append((c, sig))
            else:
                # La conclusion de cada comparacion tiene que ser la misma en AUROC.
                assert sig == sig_auprc[k], f"AUROC cambia la conclusion de {k}"
    # y por semanas
    for c in leer(RP, "ignicion", "semana", "comparaciones", "auprc"):
        k = nombres_cmp[(c["a"], c["b"])]
        assert (c["p_holm"] < 0.05) == sig_auprc[k], f"la semana cambia la conclusion de {k}"

    etiquetas = {
        "ensamble_elegido": "Ensamble", "xgboost_parche_ajustado": "XGBoost parche",
        "convlstm": "ConvLSTM", "cnn": "CNN", "lstm": "LSTM",
        "xgboost_parche": "XGBoost parche", "xgboost_temporal": "XGBoost temporal",
        "xgboost_central": "XGBoost central",
    }
    lineas = []
    for c, sig in filas:
        lineas.append(
            f"    {etiquetas[c['a']]} $-$ {etiquetas[c['b']]} & {dec_signo(c['diferencia'])} & "
            f"{ic_signo(c['ic95'])} & {p_valor(c['p_holm'])} & {'sí' if sig else 'no'} \\\\"
        )
    escribir("tab_ign_diferencias.tex", lineas)

    # ensamble: candidatos y metricas al umbral
    EJ = "ensamble_ignicion_v3.json"
    cand = leer(EJ, "candidatos")
    elegido = leer(EJ, "elegido_por_val")
    assert elegido == "xgb+convlstm+cnn"
    t = cand[elegido]["test"]
    M("IgnEnsUmbral", dec(t["umbral"]), f"{EJ}:candidatos/{elegido}/test/umbral")
    for k, n in (("precision", "Precision"), ("recall", "Recall"), ("f1", "Fscore")):
        M(f"IgnEns{n}", dec(t[k]), f"{EJ}:candidatos/{elegido}/test/{k}")
    M("IgnEnsEspecificidad", dec(1 - t["fpr"]), f"{EJ}:candidatos/{elegido}/test/fpr (1 - fpr)")
    M("IgnEnsVal", dec(cand[elegido]["auprc_val"]), f"{EJ}:candidatos/{elegido}/auprc_val")
    M("IgnXgbVal", dec(cand["xgb"]["auprc_val"]), f"{EJ}:candidatos/xgb/auprc_val")
    M("IgnConvLSTMVal", dec(cand["convlstm"]["auprc_val"]), f"{EJ}:candidatos/convlstm/auprc_val")
    M("IgnXgbConvLSTMTest", dec(cand["xgb+convlstm"]["test"]["auprc"]), f"{EJ}:candidatos/xgb+convlstm/test/auprc")
    nombres_cand = {
        "xgb": "XGBoost parche", "convlstm": "ConvLSTM (2 semillas)",
        "xgb+convlstm": "XGBoost + ConvLSTM", "xgb+convlstm+cnn": "XGBoost + ConvLSTM + CNN",
        "xgb+convlstm+cnn+lstm": "XGBoost + ConvLSTM + CNN + LSTM",
    }
    lineas = []
    for k, nom in nombres_cand.items():
        c = cand[k]
        neg = k == elegido
        b = (lambda s: f"\\textbf{{{s}}}") if neg else (lambda s: s)
        lineas.append(f"    {b(nom)} & {b(dec(c['auprc_val']))} & {b(dec(c['test']['auprc']))} & {b(dec(c['test']['auroc']))} \\\\")
    escribir("tab_ign_ensambles.tex", lineas)

    # semillas y entrenamiento de las redes
    for s, f_test, f_hist in (("", "test_results_convlstm_negv3.json", "ignition_metrics_v2_negv3.json"),
                              ("Uno", "test_results_convlstm_negv3_s1.json", "ignition_metrics_v2_negv3_s1.json")):
        M(f"IgnConvLSTM{s}SemillaTest", dec(leer(f_test, "auprc")), f"{f_test}:auprc")
        M(f"IgnConvLSTM{s}SemillaVal", dec(leer(f_hist, "auprc")), f"{f_hist}:auprc")
        M(f"IgnConvLSTM{s}SemillaEpoca", str(leer(f_hist, "epoca_elegida") + 1), f"{f_hist}:epoca_elegida (+1)")
        M(f"IgnConvLSTM{s}SemillaEpocas", str(len(leer(f_hist, "historial", "auprc"))), f"{f_hist}:historial/auprc (longitud)")
    M("IgnCNNVal", dec(leer("ignition_metrics_cnn_negv3.json", "auprc")), "ignition_metrics_cnn_negv3.json:auprc")
    lstm = [leer(f"test_results_lstm_negv3_s{s}.json", "auprc") for s in (42, 1, 2)]
    m, sd = media_sd(lstm)
    M("IgnLSTMSemillasMedia", dec(m), "test_results_lstm_negv3_s{42,1,2}.json:auprc (media)")
    M("IgnLSTMSemillasSd", dec(sd), "... (desviacion tipica, n-1)")

    # tabla principal
    tabla_ignicion(cand)


def busqueda_convlstm() -> None:
    """Busqueda de hiperparametros de la ConvLSTM de ignicion, hecha en Colab.

    Los assert guardan lo que afirma el texto: que configuracion se elige, que la
    diferencia con la de referencia es menor que la dispersion entre semillas y que
    ninguna corrida llega a XGBoost.
    """
    B = "busqueda_convlstm_ignicion.json"
    semillas = (42, 1, 2)
    una = {k[: -len("_s42")]: v["auprc"] for k, v in leer(B, "metricas").items() if k.endswith("_s42")}
    M("BusqConfigs", {8: "ocho"}[len(una)], f"{B}:metricas (configuraciones con la semilla 42)")
    M("BusqValMin", dec(min(una.values())), f"{B}:metricas/*_s42/auprc (minimo)")
    M("BusqValMax", dec(max(una.values())), f"{B}:metricas/*_s42/auprc (maximo)")

    completas = [n for n in una if all(f"{n}_s{s}" in leer(B, "metricas") for s in semillas)]
    val = {n: media_sd([leer(B, "metricas", f"{n}_s{s}", "auprc") for s in semillas])[0] for n in completas}
    assert max(val, key=val.get) == "corta", "cambia la configuracion elegida en validacion"

    test = {}
    for n, nom in (("corta", "Elegida"), ("base", "Ref")):
        test[n] = [leer(B, "test", f"{n}_s{s}", "auprc") for s in semillas]
        m, sd = media_sd(test[n])
        M(f"Busq{nom}Val", dec(val[n]), f"{B}:metricas/{n}_s{{42,1,2}}/auprc (media)")
        M(f"Busq{nom}Test", dec(m), f"{B}:test/{n}_s{{42,1,2}}/auprc (media)")
        M(f"Busq{nom}TestSd", dec(sd), "... (desviacion tipica, n-1)")
    (m_e, sd_e), (m_r, sd_r) = media_sd(test["corta"]), media_sd(test["base"])
    assert abs(m_e - m_r) < min(sd_e, sd_r), "la diferencia ya no es menor que la dispersion entre semillas"
    xgb = leer(RP, *IGN, "modelos", "xgboost_parche_ajustado", "auprc", "valor")
    assert max(test["corta"] + test["base"]) < xgb, "alguna corrida alcanza a XGBoost"


def tabla_ignicion(cand) -> None:
    bl = "baselines_ignicion_v3.json"
    ej = "ensamble_ignicion_v3.json"
    filas = [
        # (clave remuestreo, etiqueta, variables, fuente de las metricas al umbral)
        ("fwi_solo", "Umbral sobre FWI", "1", (bl, ("fwi_solo",))),
        ("logistica", "Logística, píxel central", "37", (bl, ("logistica_pixel_central",))),
        ("xgboost_central", "XGBoost, píxel central", "37", (bl, ("xgboost_central",))),
        ("random_forest", "Random Forest, píxel central", "37", (bl, ("random_forest_central",))),
        ("xgboost_temporal", "XGBoost, tres instantes", "111", (bl, ("xgboost_temporal",))),
        ("lstm", "\\textit{LSTM}$^{a}$", "---", None),
        ("cnn", "\\textit{CNN}$^{b}$", "---", ("test_results_cnn_negv3.json", ())),
        ("convlstm", "\\textit{ConvLSTM}$^{c}$", "---", (ej, ("candidatos", "convlstm", "test"))),
        ("xgboost_parche_ajustado", "XGBoost, parche$^{d}$", "444", (ej, ("candidatos", "xgb", "test"))),
        ("ensamble_elegido", "\\textbf{Ensamble}$^{e}$", "---", (ej, ("candidatos", "xgb+convlstm+cnn", "test"))),
    ]
    lineas = []
    for clave, etiqueta, nvars, fuente in filas:
        m = leer(RP, *IGN, "modelos", clave)
        celdas = [etiqueta, nvars, f"{dec(m['auprc']['valor'])} {ic(m['auprc']['ic95'])}",
                  f"{dec(m['auroc']['valor'])}"]
        if fuente is None:
            celdas += ["---"] * 4
        else:
            t = leer(fuente[0], *fuente[1])
            celdas += [dec(t["precision"]), dec(t["recall"]), dec(t["f1"]), dec(t["fpr"])]
        lineas.append("    " + " & ".join(celdas) + " \\\\")
    escribir("tab_ignicion.tex", lineas)


# ----------------------------------------------------------------------------
# IGNICION A LA PROPORCION REAL
# ----------------------------------------------------------------------------

def proporcion_real() -> None:
    PR = "prevalencia_real_ignicion.json"
    p = leer(PR, "proporcion_real", "test")
    M("RealTest", cient(p, 1), f"{PR}:proporcion_real/test")
    M("RealTestUnoDe", miles(1 / p), f"{PR}:1/proporcion_real/test")
    M("RealValUnoDe", miles(1 / leer(PR, "proporcion_real", "val")), f"{PR}:1/proporcion_real/val")
    pesos = leer(PR, "peso_negativo_por_mes_test")
    M("RealPesoMin", miles(min(pesos.values())), f"{PR}:peso_negativo_por_mes_test (minimo)")
    M("RealPesoMax", miles(max(pesos.values())), f"{PR}:peso_negativo_por_mes_test (maximo)")
    M("RealPesoMinMes", min(pesos, key=pesos.get), f"{PR}:peso_negativo_por_mes_test (mes del minimo)")
    M("RealPesoMaxMes", max(pesos, key=pesos.get), f"{PR}:peso_negativo_por_mes_test (mes del maximo)")

    nombres = {"ensamble_elegido": "Ens", "xgboost_parche_ajustado": "Xgb", "convlstm": "ConvLSTM",
               "cnn": "CNN", "logistica": "Log", "fwi_solo": "Fwi"}
    for clave, nom in nombres.items():
        mt = leer(PR, "modelos_test", clave)
        icd = leer(PR, "ic95_por_dia_test", clave)
        M(f"Real{nom}Auprc", dec(mt["auprc_real"]), f"{PR}:modelos_test/{clave}/auprc_real")
        M(f"Real{nom}AuprcIC", ic(icd["auprc_real"]), f"{PR}:ic95_por_dia_test/{clave}/auprc_real")
        M(f"Real{nom}Auroc", dec(mt["auroc_real"]), f"{PR}:modelos_test/{clave}/auroc_real")
        for k, n in (("top_1pct", "Uno"), ("top_5pct", "Cinco"), ("top_10pct", "Diez"), ("top_20pct", "Veinte")):
            M(f"Cap{nom}{n}", pct(mt["captura_real"][k]), f"{PR}:modelos_test/{clave}/captura_real/{k}")
            M(f"Cap{nom}{n}IC", f"[{dec(100*icd[k][0],0)}; {dec(100*icd[k][1],0)}]", f"{PR}:ic95_por_dia_test/{clave}/{k}")
    e = leer(PR, "modelos_test", "ensamble_elegido")
    M("RealEnsPrecision", cient(e["precision_real"], 1), f"{PR}:modelos_test/ensamble_elegido/precision_real")
    M("RealEnsAlertas", miles(round(e["alertas_por_acierto"], -3)), f"{PR}:.../alertas_por_acierto (redondeado al millar)")

    etiquetas = [("fwi_solo", "Umbral sobre FWI"), ("logistica", "Logística, píxel central"),
                 ("cnn", "CNN"), ("convlstm", "ConvLSTM (2 semillas)"),
                 ("xgboost_parche_ajustado", "XGBoost, parche"), ("ensamble_elegido", "\\textbf{Ensamble}")]
    lineas = []
    for clave, etiqueta in etiquetas:
        mt = leer(PR, "modelos_test", clave)
        icd = leer(PR, "ic95_por_dia_test", clave)
        cap = [f"{dec(100*mt['captura_real'][k],0)} [{dec(100*icd[k][0],0)}; {dec(100*icd[k][1],0)}]"
               for k in ("top_1pct", "top_5pct", "top_10pct", "top_20pct")]
        lineas.append("    " + " & ".join([etiqueta, dec(mt["auroc_real"])] + cap) + " \\\\")
    escribir("tab_captura.tex", lineas)

    cal = leer(PR, "calibracion_ensamble_test")
    M("CalEceSinCorregir", dec(cal["sin_corregir"]["ece"]), f"{PR}:calibracion_ensamble_test/sin_corregir/ece")
    M("CalEceCorregida", cient(cal["corregida_pi_val_global"]["ece"], 1), f"{PR}:.../corregida_pi_val_global/ece")
    dec_top = cal["sin_corregir"]["deciles"][-1]
    M("CalDecilAltoP", dec(dec_top["p_media"], 2), f"{PR}:.../sin_corregir/deciles[-1]/p_media")
    M("CalDecilAltoFrec", cient(dec_top["frecuencia_observada"], 1), f"{PR}:.../sin_corregir/deciles[-1]/frecuencia_observada")
    cor = cal["corregida_pi_val_global"]["deciles"]
    M("CalCorregidaDecilAltoP", cient(cor[-1]["p_media"], 1), f"{PR}:.../corregida_pi_val_global/deciles[-1]/p_media")
    razones = [d["p_media"] / d["frecuencia_observada"] for d in cor[5:]]
    M("CalSobreMin", dec(min(razones), 1), f"{PR}:.../corregida_pi_val_global/deciles[5:] p_media/frecuencia (min)")
    M("CalSobreMax", dec(max(razones), 1), f"{PR}:... (max)")


def filtro_fisico() -> None:
    """Lo que descarta el filtro FWI/SWI/RH en prueba y como puntua el modelo ahi.

    El JSON lo escribe scripts/comprobar_filtro_ignicion.py (rama feat/comprobar-filtro,
    cuaderno colab/comprobar_filtro.ipynb).
    """
    F = "filtro_ignicion.json"
    ig, ce = leer(F, "igniciones"), leer(F, "celdas_dia")
    combos = [(set(ast.literal_eval(k).values()), v) for k, v in leer(F, "combinaciones").items()]
    dentro = next(v for estados, v in combos if estados == {"cumple"})
    # El conteo de dentro del filtro tiene que ser el ya publicado a la proporcion real.
    publicado = leer("prevalencia_real_ignicion.json", "proporcion_real", "test")
    if not math.isclose(dentro["igniciones"] / dentro["celdas_dia"], publicado, rel_tol=1e-9):
        raise SystemExit(f"{F}: el dominio de dentro del filtro no es el de prevalencia_real_ignicion.json")
    sin_dato = sum(v["igniciones"] for estados, v in combos if estados == {"cumple", "sin dato"}
                   or estados == {"sin dato"})
    M("FiltroIgnTotal", miles(ig["total"]), f"{F}:igniciones/total")
    M("FiltroIgnFuera", miles(ig["descartadas"]), f"{F}:igniciones/descartadas")
    M("FiltroIgnPct", pct(ig["porcentaje"] / 100, 1), f"{F}:igniciones/porcentaje")
    M("FiltroIgnPctIC", ic(ig["porcentaje_ic95"], 1), f"{F}:igniciones/porcentaje_ic95")
    M("FiltroCeldasPct", pct(ce["porcentaje"] / 100, 1), f"{F}:celdas_dia/porcentaje")
    M("FiltroFueraUnoDe", miles(ce["descartadas"] / ig["descartadas"]), f"{F}:celdas_dia/descartadas / igniciones/descartadas")
    M("FiltroIgnSinDato", miles(sin_dato), f"{F}:combinaciones, sin ninguna regla incumplida")
    M("FiltroIgnFwi", miles(ig["por_regla"]["FWI"]["no_cumple"]), f"{F}:igniciones/por_regla/FWI/no_cumple")
    M("FiltroIgnSwi", miles(ig["por_regla"]["SWI_001"]["no_cumple"]), f"{F}:igniciones/por_regla/SWI_001/no_cumple")
    if ig["por_regla"]["RH_min"]["no_cumple"]:
        raise SystemExit(f"{F}: resultados.tex dice que RH_min no descarta ninguna ignicion")
    M("FiltroNegativos", miles(leer(F, "negativos_puntuados_fuera")), f"{F}:negativos_puntuados_fuera")
    M("FiltroNegativosMes", miles(leer(F, "negativos_puntuados_fuera") / len(leer(F, "por_mes"))), f"{F}:... / meses")

    e = leer(F, "modelos", "ensamble")
    neg_d = dentro["celdas_dia"] - dentro["igniciones"]
    neg_f = ce["descartadas"] - ig["descartadas"]
    fpr = (e["fpr_dentro"] * neg_d + e["fpr_fuera"] * neg_f) / (neg_d + neg_f)
    det = (e["recall_dentro"] * dentro["igniciones"] + e["recall_descartadas"] * ig["descartadas"]) / ig["total"]
    cap = e["captura_top_1pct"]
    M("FiltroFprDentro", pct(e["fpr_dentro"], 1), f"{F}:modelos/ensamble/fpr_dentro")
    M("FiltroFprFuera", pct(e["fpr_fuera"], 1), f"{F}:modelos/ensamble/fpr_fuera")
    M("FiltroFprTodo", pct(fpr, 1), f"{F}:... media ponderada por celdas-dia sin fuego")
    M("FiltroFprDif", dec_signo(100 * (e["fpr_fuera"] - e["fpr_dentro"]), 1), f"{F}:... fpr_fuera - fpr_dentro, en puntos")
    M("FiltroFprDifIC", ic_signo([100 * x for x in e["ic95"]["fpr_diferencia"]], 1), f"{F}:modelos/ensamble/ic95/fpr_diferencia")
    M("FiltroDetDentro", pct(e["recall_dentro"], 1), f"{F}:modelos/ensamble/recall_dentro")
    M("FiltroDetFuera", pct(e["recall_descartadas"], 1), f"{F}:modelos/ensamble/recall_descartadas")
    M("FiltroDetFueraIC", ic([100 * x for x in e["ic95"]["recall_descartadas"]], 1), f"{F}:modelos/ensamble/ic95/recall_descartadas")
    M("FiltroCapTodo", pct(cap["todo_el_territorio"], 1), f"{F}:modelos/ensamble/captura_top_1pct/todo_el_territorio")
    M("FiltroCapTodoIC", ic([100 * x for x in e["ic95"]["captura_1pct_todo"]], 1), f"{F}:modelos/ensamble/ic95/captura_1pct_todo")
    M("FiltroCapAlFinal", pct(cap["todo_con_fuera_al_final"], 1), f"{F}:modelos/ensamble/captura_top_1pct/todo_con_fuera_al_final")
    # Lo que el texto afirma de los cuatro modelos, comprobado.
    for k, m in leer(F, "modelos").items():
        c = m["captura_top_1pct"]
        if not (m["ic95"]["fpr_diferencia"][1] < 0 and m["recall_descartadas"] > m["recall_dentro"]
                and c["todo_el_territorio"] > max(c["solo_dentro"], c["todo_con_fuera_al_final"])):
            raise SystemExit(f"{F}: {k} no cumple lo que dice resultados.tex del filtro")

    p1 = lambda x: dec(100 * x, 1)
    filas = [
        ("Celdas-día", miles(dentro["celdas_dia"]), miles(ce["descartadas"]), miles(ce["total"])),
        ("Igniciones", miles(dentro["igniciones"]), miles(ig["descartadas"]), miles(ig["total"])),
        ("Celdas-día por cada ignición", miles(dentro["celdas_dia"] / dentro["igniciones"]),
         miles(ce["descartadas"] / ig["descartadas"]), miles(ce["total"] / ig["total"])),
        ("Falsos positivos (\\%)", p1(e["fpr_dentro"]), p1(e["fpr_fuera"]), p1(fpr)),
        ("Igniciones detectadas (\\%)", p1(e["recall_dentro"]), p1(e["recall_descartadas"]), p1(det)),
        ("Igniciones en el 1\\,\\% de más riesgo (\\%)", p1(cap["solo_dentro"]), "---", p1(cap["todo_el_territorio"])),
    ]
    escribir("tab_filtro.tex", ["    " + " & ".join(f) + " \\\\" for f in filas])


def ignicion_2025() -> None:
    """Ignicion en enero-julio de 2025 (scripts/exploracion/evaluacion_2025.py).

    Los assert guardan lo que afirma el texto: que la distancia con 2023-2024 deja de
    apreciarse al igualar los meses, que junio y julio son los meses en que menos
    aciertan los dos modelos y que XGBoost aventaja a la ConvLSTM en AUPRC pero no en AUROC.
    """
    E = "evaluacion_2025.json"
    assert leer(E, "tramo") == ["2025-02-02", "2025-07-15"], "cambia el tramo que dice el texto"
    casos = leer(E, "casos")
    M("NuevoMuestras", miles(casos["2025"]["n"]), f"{E}:casos/2025/n")
    M("NuevoIgn", miles(casos["2025"]["igniciones"]), f"{E}:casos/2025/igniciones")
    nombres = {"xgboost": "Xgb", "convlstm": "ConvLSTM"}
    orden = (("2023_2024", "Tramo"), ("2023_2024_meses_de_2025", "Igualado"), ("2025", ""))
    for k, n in nombres.items():
        for c, suf in orden:
            M(f"Nuevo{n}{suf}Auprc", dec(casos[c]["modelos"][k]["auprc"]["valor"]), f"{E}:casos/{c}/modelos/{k}/auprc/valor")
        d = leer(E, "2025_menos_2023_2024_meses_de_2025", k, "auprc")
        assert d["ic95"][0] < 0 < d["ic95"][1] and abs(d["valor"]) < 0.02, "2025 se aparta de 2023-2024 con los meses igualados"
        M(f"Nuevo{n}Dif", dec_signo(d["valor"]), f"{E}:2025_menos_2023_2024_meses_de_2025/{k}/auprc/valor")
        M(f"Nuevo{n}DifIC", ic_signo(d["ic95"]), f"{E}:.../ic95")
        por_mes = leer(E, "auprc_por_mes_2025", k)
        assert set(sorted(por_mes, key=por_mes.get)[:2]) == {"6", "7"}, "junio y julio ya no son los peores meses"
    d = leer(E, "xgboost_menos_convlstm_2025")
    assert d["auprc"]["ic95"][0] > 0 and d["auprc"]["p"] < 0.05 < d["auroc"]["p"]
    M("NuevoDifXgbConvLSTM", dec_signo(d["auprc"]["valor"]), f"{E}:xgboost_menos_convlstm_2025/auprc/valor")
    M("NuevoDifXgbConvLSTMIC", ic_signo(d["auprc"]["ic95"]), f"{E}:.../ic95")
    M("NuevoDifXgbConvLSTMP", p_valor(d["auprc"]["p"]), f"{E}:.../p")
    M("NuevoVerano", pct(leer(E, "fraccion_junio_julio", "2025")), f"{E}:fraccion_junio_julio/2025")
    M("NuevoVeranoAntes", pct(leer(E, "fraccion_junio_julio", "2023_2024")), f"{E}:fraccion_junio_julio/2023_2024")

    V = "validacion_2024_reconstruido.json"
    lst = [f["desviacion_sigma"] for f in leer(V, "informativos") if f["variable"].startswith("LST (3 km")]
    assert len(lst) == 3, "el texto dice que el LST de 3 km se comparo en tres meses"
    M("NuevoLstSigma", dec(max(lst), 2), f"{V}:informativos/LST 3 km/desviacion_sigma (maximo)")

    lineas = []
    for met, titulo in (("auprc", "AUPRC"), ("auroc", "AUROC")):
        for k, n in (("xgboost", "XGBoost, parche"), ("convlstm", "\\textit{ConvLSTM}")):
            celdas = [f"{dec(casos[c]['modelos'][k][met]['valor'])} {ic(casos[c]['modelos'][k][met]['ic95'])}" for c, _ in orden]
            lineas.append(f"    {titulo} & {n} & " + " & ".join(celdas) + " \\\\")
        if met == "auprc":
            lineas.append("    \\hline")
    escribir("tab_ign_2025.tex", lineas)


def fallos_ignicion() -> None:
    """Igniciones que la combinacion no detecta (scripts/exploracion/fallos_ignicion.py)."""
    F = "fallos_ignicion.json"
    assert leer(F, "igniciones") == leer(RP, "ignicion", "positivos")
    M("FalloPerdidas", miles(leer(F, "perdidas")), f"{F}:perdidas")
    M("FalloRadio", str(leer(F, "radio_km")), f"{F}:radio_km")
    ic_pct = lambda g: ic([100 * x for x in g["ic95"]], 0)
    for z, n in (("norte", "Norte"), ("resto", "Resto")):
        g = leer(F, "zonas", z)
        M(f"FalloDet{n}", pct(g["deteccion"]["valor"]), f"{F}:zonas/{z}/deteccion/valor")
        M(f"FalloDet{n}IC", ic_pct(g["deteccion"]), f"{F}:zonas/{z}/deteccion/ic95")
        M(f"FalloFpr{n}", pct(g["falsos_positivos"]["valor"]), f"{F}:zonas/{z}/falsos_positivos/valor")
        M(f"FalloAuroc{n}", dec(g["auroc"]), f"{F}:zonas/{z}/auroc")
        M(f"FalloNuevoDet{n}", pct(leer(F, "xgboost_2025_por_zona", z, "deteccion")), f"{F}:xgboost_2025_por_zona/{z}/deteccion")
    com = {k: v for k, v in leer(F, "comunidades").items()
           if v["igniciones"] >= leer(F, "spearman_densidad_deteccion", "min_igniciones")}
    peor = min(com, key=lambda k: com[k]["deteccion"]["valor"])
    M("FalloPeor", peor, f"{F}:comunidades (minimo de deteccion)")
    M("FalloPeorDet", pct(com[peor]["deteccion"]["valor"]), f"{F}:comunidades/{peor}/deteccion/valor")
    M("FalloPeorDetIC", ic_pct(com[peor]["deteccion"]), f"{F}:.../ic95")
    sp = leer(F, "spearman_densidad_deteccion")
    M("FalloRho", dec(sp["rho"], 2), f"{F}:spearman_densidad_deteccion/rho")
    M("FalloComunidades", str(sp["comunidades"]), f"{F}:spearman_densidad_deteccion/comunidades")
    M("FalloMinIgn", str(sp["min_igniciones"]), f"{F}:spearman_densidad_deteccion/min_igniciones")
    for clave, suf in (("por_igniciones_cercanas", ""), ("por_igniciones_cercanas_resto", "Resto")):
        g = leer(F, clave)
        det = [x["deteccion"]["valor"] for x in g]
        assert det == sorted(det), "la deteccion ya no crece con el historial"
        M(f"FalloSinHistorial{suf}", pct(det[0]), f"{F}:{clave}/0/deteccion/valor")
        M(f"FalloConHistorial{suf}", pct(det[-1]), f"{F}:{clave}/-1/deteccion/valor")
    M("FalloHistorialMax", str(leer(F, "por_igniciones_cercanas")[-1]["desde"] - 1), f"{F}:por_igniciones_cercanas/-1/desde (-1)")
    h = leer(F, "shap_hueco")
    assert list(h["por_canal"])[:3] == ["dist_to_waterways_mean", "CLC_2018_agricultural_proportion", "elevation_mean"]
    for c, n in zip(list(h["por_canal"])[:3], ("Cauces", "Agricola", "Elevacion")):
        M(f"FalloShap{n}", pct(h["por_canal"][c]), f"{F}:shap_hueco/por_canal/{c}")
    M("FalloShapEstaticas", pct(h["estaticas"]), f"{F}:shap_hueco/estaticas")
    M("FalloShapMeteo", pct(h["por_familia"]["meteorologia"]), f"{F}:shap_hueco/por_familia/meteorologia")

    def fila(nombre, g):
        c = [f"{dec(100 * g[k]['valor'], 0)} {ic_pct(g[k])}" for k in ("deteccion", "falsos_positivos")]
        return f"    {nombre} & {miles(g['igniciones'])} & " + " & ".join(c) + " \\\\"

    zonas = leer(F, "zonas")
    titulo = lambda s: f"    \\multicolumn{{4}}{{|l|}}{{\\textit{{{s}}}}} \\\\"
    lineas = [titulo("Por zona"),
              fila("Galicia, Asturias, Cantabria y País Vasco", zonas["norte"]),
              fila("Resto de la Península y Baleares", zonas["resto"]), "    \\hline",
              titulo(f"Por igniciones de entrenamiento a {leer(F, 'radio_km')}~km o menos")]
    for g in leer(F, "por_igniciones_cercanas"):
        rango = "Ninguna" if g["hasta"] == 0 else f"Más de {g['desde'] - 1}" if g["hasta"] is None else f"De {g['desde']} a {g['hasta']}"
        lineas.append(fila(rango, g))
    lineas += ["    \\hline", fila("Total", zonas["total"])]
    escribir("tab_ign_fallos.tex", lineas)


def espacio_y_tiempo() -> None:
    """Figuras t1, t2 y t3 (scripts/figuras/espaciotemporal_para_r.py)."""
    F = "espaciotemporal.json"
    assert leer(F, "igniciones_prueba") == leer(RP, "ignicion", "positivos")
    M("EtIgniciones", miles(leer(F, "igniciones")), f"{F}:igniciones")
    ic_pct = lambda g: ic([100 * x for x in g["ic95"]], 0)
    t = leer(F, "temporadas")
    for k, n in (("febrero_abril", "Inv"), ("julio_octubre", "Ver")):
        M(f"Et{n}EnNorte", pct(t[k]["fraccion_norte"]), f"{F}:temporadas/{k}/fraccion_norte")
        for z, nz in (("norte", "Norte"), ("resto", "Resto")):
            g, r = t[k][z], f"{F}:temporadas/{k}/{z}"
            M(f"Et{n}Det{nz}", pct(g["deteccion"]["valor"]), f"{r}/deteccion/valor")
            M(f"Et{n}Det{nz}IC", ic_pct(g["deteccion"]), f"{r}/deteccion/ic95")
            M(f"Et{n}Fpr{nz}", pct(g["falsos_positivos"]["valor"]), f"{r}/falsos_positivos/valor")
            M(f"Et{n}Auroc{nz}", dec(g["auroc"]), f"{r}/auroc")
        assert t[k]["norte"]["deteccion"]["ic95"][0] > t[k]["resto"]["deteccion"]["ic95"][1], "el lugar ya no separa la deteccion"
    d = t["diferencia_deteccion_resto"]
    assert d["ic95"][0] < 0 < d["ic95"][1], "la diferencia entre temporadas ya no incluye el cero"
    M("EtDifRestoIC", ic_signo([100 * x for x in d["ic95"]], 0), f"{F}:temporadas/diferencia_deteccion_resto/ic95")
    M("EtDifResto", dec(100 * d["valor"], 0), f"{F}:temporadas/diferencia_deteccion_resto/valor")

    def alta(inc) -> float:
        return sum(p > 0.4 for fp, fa in zip(inc["p"], inc["arde"]) for p, q in zip(fp, fa) if q) / inc["nuevas"]

    inc = leer(F, "incendios")
    assert len(inc) == 6 and [x["nuevas"] for x in inc] == sorted((x["nuevas"] for x in inc), reverse=True)
    for i, n in ((1, "Largo"), (3, "Compacto")):
        M(f"EtInc{n}", str(inc[i]["nuevas"]), f"{F}:incendios/{i}/nuevas")
        M(f"EtInc{n}Alta", pct(alta(inc[i])), f"{F}:incendios/{i} (nuevas con p > 0,4)")
    assert alta(inc[3]) == max(map(alta, inc)) and alta(inc[1]) == min(map(alta, inc)), "cambian los incendios de ejemplo"


# ----------------------------------------------------------------------------
# PROPAGACION
# ----------------------------------------------------------------------------

PROP = ("propagacion", "incendio")


def ignicion_sin_variables() -> None:
    """Lo que pierde la ignicion si falta cada grupo de variables.

    XGBoost: scripts/exploracion/ignicion_sin_variables.py. ConvLSTM: colab/variables_convlstm.ipynb.
    LSTM (solo el FWI): scripts/exploracion/ignicion_sin_fwi.py.
    """
    E, R = "ignicion_sin_variables_entrenado.json", "ignicion_sin_variables_reentrenado.json"
    C = {"Cv": "ignicion_sin_variables_convlstm_s42.json", "CvUno": "ignicion_sin_variables_convlstm_s1.json"}
    for f in (E, R, *C.values()):
        assert (leer(f, "n"), leer(f, "dias"), leer(f, "B")) == (leer(E, "n"), 695, 1000), f
    for f in C.values():
        for g, canales in leer(E, "familias").items():
            assert g == "fwi" or sorted(leer(f, "familias", g)) == sorted(canales), (f, g)

    def dif(x: float) -> str:
        return dec(0.0) if abs(x) < 0.0005 else dec_signo(x)

    def ic_dif(par) -> str:
        return f"[{dif(par[0])}; {dif(par[1])}]"

    def convlstm(f: str, g: str) -> dict:
        return leer(f, "por_variable", "FWI") if g == "fwi" else leer(f, "por_familia", g)

    def macro(nombre: str, x: dict, fuente: str) -> None:
        M(nombre, dec(x["auprc"]) if isinstance(x["auprc"], float) else dec(statistics.mean(x["auprc"])), f"{fuente}/auprc")
        M(f"{nombre}Dif", dif(x["diferencia"]), f"{fuente}/diferencia")
        M(f"{nombre}IC", ic_dif(x["ic95"]), f"{fuente}/ic95")

    M("SinReplicas", miles(leer(E, "B")), f"{E}:B")
    M("SinSemillas", {3: "tres"}[len(leer(R, "semillas"))], f"{R}:semillas")
    # anexo de la aplicacion: el FWI solo y los seis productos de Copernicus
    M("SinFwiBase", dec(leer(E, "con_todo", "auprc")), f"{E}:con_todo/auprc")
    macro("SinFwiMedia", leer(E, "por_familia", "fwi"), f"{E}:por_familia/fwi")
    macro("SinFwiCopernicus", leer(E, "por_familia", "copernicus"), f"{E}:por_familia/copernicus")
    L = "ignicion_sin_fwi.json"
    M("SinFwiLstmMax", dec(max(abs(v["fwi_en_su_media"] - v["con_todo"]) for v in leer(L, "lstm").values())),
      f"{L}:lstm (mayor cambio absoluto de las tres semillas)")

    nombres = {"relieve_e_hidrografia": ("Relieve", "Relieve e hidrografía"),
               "cobertura_y_combustible": ("Cobertura", "Cobertura del suelo"),
               "meteorologia": ("Meteo", "Meteorología"),
               "presencia_humana": ("Humana", "Presencia humana"),
               "calendario": ("Calendario", "Calendario"),
               "vegetacion": ("Vegetacion", "Vegetación"),
               "humedad_del_suelo": ("Suelo", "Humedad del suelo"),
               "fwi": ("Fwi", "FWI"), "copernicus": ("Cop", "Satélite y FWI")}
    for n, f in C.items():
        M(f"Sin{n}Base", dec(leer(f, "con_todo", "auprc")), f"{f}:con_todo/auprc")
        M(f"Sin{n}Det", pct(leer(f, "con_todo", "deteccion")), f"{f}:con_todo/deteccion")
        M(f"Sin{n}CopDet", pct(leer(f, "por_familia", "copernicus", "deteccion")), f"{f}:por_familia/copernicus/deteccion")
        for g, (m, _) in nombres.items():
            macro(f"Sin{n}{m}", convlstm(f, g), f"{f}:{g}")
        for v, m in (("slope_mean", "Pendiente"), ("LST", "Lst")):
            macro(f"Sin{n}{m}", leer(f, "por_variable", v), f"{f}:por_variable/{v}")
    for g, (m, _) in nombres.items():
        if g not in ("fwi", "copernicus"):
            macro(f"SinXgb{m}", leer(E, "por_familia", g), f"{E}:por_familia/{g}")
        macro(f"SinRe{m}", leer(R, "por_familia", g), f"{R}:por_familia/{g} (media de las semillas)")
    for v, m in (("slope_mean", "Pendiente"), ("LST", "Lst")):
        macro(f"SinXgb{m}", leer(E, "por_variable", v), f"{E}:por_variable/{v}")

    # Lo que afirma el texto. Si un dato nuevo lo desmiente, el guion se para.
    propias = [g for g in nombres if g not in ("fwi", "copernicus")]
    for f in (E, *C.values()):
        d = {g: leer(f, "por_familia", g, "diferencia") for g in propias}
        assert min(d, key=d.get) == "relieve_e_hidrografia", f
        b = ({g: leer(f, "por_familia", g, "diferencia_barajando") for g in propias} if f == E else
             {g: leer(f, "por_familia_barajada", g, "diferencia") for g in propias})
        assert min(b, key=b.get) == "relieve_e_hidrografia", f
    re_ = {g: leer(R, "por_familia", g) for g in nombres}
    assert min(re_, key=lambda g: re_[g]["diferencia"]) == "meteorologia"
    assert re_["relieve_e_hidrografia"]["ic95"][1] > 0
    otras = [abs(re_[g]["diferencia"]) for g in propias if g not in ("meteorologia", "cobertura_y_combustible")]
    M("SinReRestoMax", dec(max(otras)), f"{R}:por_familia (mayor diferencia fuera de meteorologia y cobertura)")
    humanas = ("dist_to_roads_mean", "dist_to_railways_mean", "popdens_2020", "is_natura2000")
    for f in C.values():
        v = {k: x["diferencia"] for k, x in leer(f, "por_variable").items()}
        assert sorted(v, key=v.get)[:2] == ["slope_mean", "LST"], f
        assert convlstm(f, "fwi")["ic95"][0] < 0 < convlstm(f, "fwi")["ic95"][1], f
    M("SinCvHumanaUnaMax", dec(max(abs(leer(f, "por_variable", h, "diferencia")) for f in C.values() for h in humanas)),
      "ignicion_sin_variables_convlstm_*.json:por_variable (mayor perdida de las cuatro de presencia humana)")

    # Dos renglones por grupo: la diferencia y, debajo, su intervalo.
    def fila(g: str) -> list[str]:
        x = [convlstm(f, g) for f in C.values()] + [leer(E, "por_familia", g), leer(R, "por_familia", g)]
        nc = 1 if g == "fwi" else len(leer(E, "familias", g))
        return [f"    {nombres[g][1]} ({nc}) & " + " & ".join(dif(c["diferencia"]) for c in x) + " \\\\[-2pt]",
                "    & " + " & ".join("{\\scriptsize " + ic_dif(c["ic95"]) + "}" for c in x) + " \\\\[3pt]"]

    base = [leer(f, "con_todo", "auprc") for f in (*C.values(), E)] + [statistics.mean(leer(R, "con_todo", "auprc"))]
    lineas = ["    AUPRC con todas & " + " & ".join(dec(b) for b in base) + " \\\\", "    \\hline"]
    for g in propias:
        lineas += fila(g)
    lineas.append("    \\hline")
    for g in ("fwi", "copernicus"):
        lineas += fila(g)
    escribir("tab_ign_sin_variables.tex", lineas)


def propagacion() -> None:
    M("PropIncendiosTrain", miles(CONSTANTES["PropIncendiosTrain"]), "CONSTANTES (manifiesto de spread_firms_a3)")
    M("PropIncendiosVal", miles(CONSTANTES["PropIncendiosVal"]), "CONSTANTES (manifiesto de spread_firms_a3)")
    M("PropIncendiosTest", miles(leer(RP, *PROP, "bloques")), f"{RP}:propagacion/incendio/bloques")
    M("PropCeldasTest", miles(leer(RP, *PROP, "celdas")), f"{RP}:propagacion/incendio/celdas")
    M("PropPosTest", miles(leer(RP, *PROP, "positivas")), f"{RP}:propagacion/incendio/positivas")
    BS = "baselines_spread_firms_a3.json"
    M("PropPrevTest", pct(leer(BS, "prevalencia", "test"), 2), f"{BS}:prevalencia/test")
    M("PropPrevTestDec", dec(leer(BS, "prevalencia", "test"), 4), f"{BS}:prevalencia/test")
    M("PropQuemarTest", dec(leer(BS, "quemar_lo_detectado", "test"), 4), f"{BS}:quemar_lo_detectado/test")

    semillas = {"convlstm": (42, 1, 2, 3), "cnn": (42, 1, 2, 3), "lstm": (42, 1, 2, 3)}
    por_semilla = {}
    for arq, ss in semillas.items():
        por_semilla[arq] = {s: leer(f"resultados_spread_firms_a3_{arq}_s{s}.json", "auprc") for s in ss}
    nom = {"convlstm": "ConvLSTM", "cnn": "CNN", "lstm": "LSTM"}
    for arq, vals in por_semilla.items():
        m, sd = media_sd(list(vals.values()))
        M(f"Prop{nom[arq]}SemMedia", dec(m), f"resultados_spread_firms_a3_{arq}_s*.json:auprc (media)")
        M(f"Prop{nom[arq]}SemSd", dec(sd), "... (desviacion tipica, n-1)")
    M("PropCNNSemDos", dec(por_semilla["cnn"][2], 3), "resultados_spread_firms_a3_cnn_s2.json:auprc")
    conv = [v for s, v in por_semilla["cnn"].items() if s != 2]
    m, sd = media_sd(conv)
    M("PropCNNConvergenMedia", dec(m), "resultados_spread_firms_a3_cnn_s{42,1,3}.json:auprc (media)")
    M("PropCNNConvergenSd", dec(sd), "... (desviacion tipica, n-1)")
    M("PropCNNDosVal", dec(leer("ablacion_fuego_propagacion.json", "modelos", "cnn_s2", "auprc_val_checkpoint")),
      "ablacion_fuego_propagacion.json:modelos/cnn_s2/auprc_val_checkpoint")

    mods = {"convlstm": "ConvLSTM", "cnn": "CNN", "lstm": "LSTM", "dilatacion_calibrada": "Dil",
            "logistica_por_pixel": "Log", "xgboost_rico": "XgbRico"}
    for k, n in mods.items():
        v = leer(RP, *PROP, "modelos", k, "auprc")
        M(f"Prop{n}Auprc", dec(v["valor"]), f"{RP}:propagacion/incendio/modelos/{k}/auprc/valor")
        M(f"Prop{n}AuprcIC", ic(v["ic95"]), f"{RP}:.../{k}/auprc/ic95")
    M("PropRfRico", dec(leer(BS, "random_forest_rico", "test", "auprc")), f"{BS}:random_forest_rico/test/auprc")
    M("PropXgbDiez", dec(leer(BS, "xgboost_10_rasgos", "test", "auprc")), f"{BS}:xgboost_10_rasgos/test/auprc")
    M("PropXgbRicoVars", str(leer(BS, "xgboost_rico", "n_variables")), f"{BS}:xgboost_rico/n_variables")
    M("PropXgbRicoTasaNeg", pct(leer(BS, "xgboost_rico", "tasa_negativos_train")), f"{BS}:xgboost_rico/tasa_negativos_train")

    # cocientes sobre el mejor tabular
    xr = leer(RP, *PROP, "modelos", "xgboost_rico", "auprc", "valor")
    for k, n in (("convlstm", "ConvLSTM"), ("cnn", "CNN")):
        M(f"Prop{n}SobreXgb", dec(leer(RP, *PROP, "modelos", k, "auprc", "valor") / xr, 2),
          f"{RP}:modelos/{k} / modelos/xgboost_rico")
    ign_cociente = leer(RP, *IGN, "modelos", "convlstm", "auprc", "valor") / leer(RP, *IGN, "modelos", "xgboost_parche_ajustado", "auprc", "valor")
    M("IgnConvLSTMSobreXgb", dec(ign_cociente, 2), f"{RP}:ignicion/modelos/convlstm / xgboost_parche_ajustado")

    # diferencias
    nombres_cmp = {("cnn", "logistica_por_pixel"): "CNNLog", ("cnn", "xgboost_rico"): "CNNXgb",
                   ("convlstm", "xgboost_rico"): "ConvLSTMXgb", ("convlstm", "cnn"): "ConvLSTMCNN",
                   ("convlstm", "lstm"): "ConvLSTMLSTM", ("logistica_por_pixel", "dilatacion_calibrada"): "LogDil"}
    etiq = {"cnn": "CNN", "convlstm": "ConvLSTM", "lstm": "LSTM", "logistica_por_pixel": "Logística",
            "xgboost_rico": "XGBoost rico", "dilatacion_calibrada": "Dilatación"}
    lineas = []
    for c in leer(RP, *PROP, "comparaciones", "auprc"):
        k = nombres_cmp[(c["a"], c["b"])]
        sig = c["p_holm"] < 0.05
        M(f"PropDif{k}", dec_signo(c["diferencia"]), f"{RP}:propagacion/.../comparaciones/{c['a']}-{c['b']}")
        M(f"PropDif{k}IC", ic_signo(c["ic95"]), f"{RP}:.../ic95")
        M(f"PropDif{k}P", p_valor(c["p_holm"]), f"{RP}:.../p_holm")
        lineas.append(f"    {etiq[c['a']]} $-$ {etiq[c['b']]} & {dec_signo(c['diferencia'])} & "
                      f"{ic_signo(c['ic95'])} & {p_valor(c['p_holm'])} & {'sí' if sig else 'no'} \\\\")
    escribir("tab_prop_diferencias.tex", lineas)

    # tabla principal
    filas = [
        ("Quemar lo detectado", "---", leer(BS, "quemar_lo_detectado", "test"), None, None),
        ("Dilatación calibrada", "---", None, "dilatacion_calibrada", None),
        ("XGBoost, 10 rasgos", "10", leer(BS, "xgboost_10_rasgos", "test", "auprc"), None, None),
        ("Logística por píxel", "10", None, "logistica_por_pixel", None),
        ("Random Forest, vista rica", str(leer(BS, "random_forest_rico", "n_variables")), leer(BS, "random_forest_rico", "test", "auprc"), None, None),
        ("XGBoost, vista rica", str(leer(BS, "xgboost_rico", "n_variables")), None, "xgboost_rico", None),
        ("\\textit{LSTM}", "---", None, "lstm", "lstm"),
        ("\\textit{CNN}$^{a}$", "---", None, "cnn", "cnn"),
        ("\\textit{ConvLSTM}", "---", None, "convlstm", "convlstm"),
    ]
    lineas = []
    for etiqueta, nvars, solo, clave_rp, arq in filas:
        if arq:
            m, sd = media_sd(list(por_semilla[arq].values()))
            sem = f"{dec(m)} $\\pm$ {dec(sd)}"
        else:
            sem = "---"
        if clave_rp:
            v = leer(RP, *PROP, "modelos", clave_rp, "auprc")
            prom = f"{dec(v['valor'])} {ic(v['ic95'])}"
        else:
            prom = dec(solo, 3)
        lineas.append(f"    {etiqueta} & {nvars} & {sem} & {prom} \\\\")
    escribir("tab_propagacion.tex", lineas)

    # candidatos de promedio de semillas
    ES = "ensamble_semillas_spread_a3.json"
    cand = leer(ES, "candidatos")
    eleg = leer(ES, "elegido_por_val")
    assert eleg == "cnn"
    nombres = {"convlstm": "ConvLSTM, 4 semillas", "cnn": "CNN, 3 semillas",
               "convlstm+cnn": "ConvLSTM + CNN, 7", "convlstm+cnn+lstm": "ConvLSTM + CNN + LSTM, 11"}
    lineas = []
    for k, n in nombres.items():
        c = cand[k]
        b = (lambda s: f"\\textbf{{{s}}}") if k == eleg else (lambda s: s)
        lineas.append(f"    {b(n)} & {b(dec(c['auprc_val']))} & {b(dec(c['test']['auprc']))} & {b(dec(c['test']['iou']))} \\\\")
    escribir("tab_prop_ensambles.tex", lineas)
    vals = [c["auprc_val"] for c in cand.values()]
    M("PropEnsValRango", dec(max(vals) - min(vals)), f"{ES}:candidatos/*/auprc_val (max - min)")
    M("PropCNNEnsVal", dec(cand["cnn"]["auprc_val"]), f"{ES}:candidatos/cnn/auprc_val")
    M("PropConvLSTMEnsVal", dec(cand["convlstm"]["auprc_val"]), f"{ES}:candidatos/convlstm/auprc_val")
    M("PropCNNEnsIou", dec(cand["cnn"]["test"]["iou"]), f"{ES}:candidatos/cnn/test/iou")
    M("PropCNNEnsPrecision", dec(cand["cnn"]["test"]["precision"]), f"{ES}:candidatos/cnn/test/precision")
    M("PropCNNEnsRecall", dec(cand["cnn"]["test"]["recall"]), f"{ES}:candidatos/cnn/test/recall")
    # La especificidad no esta en el JSON: sale de la precision, la sensibilidad y
    # el recuento de celdas de la misma prueba.
    celdas = leer("remuestreo_pareado.json", "propagacion", "incendio", "celdas")
    positivas = leer("remuestreo_pareado.json", "propagacion", "incendio", "positivas")
    aciertos = cand["cnn"]["test"]["recall"] * positivas
    assert abs(aciertos - round(aciertos)) < 1e-6, "la sensibilidad no es de este recuento de positivas"
    falsas = aciertos * (1 / cand["cnn"]["test"]["precision"] - 1)
    assert abs(falsas - round(falsas)) < 1e-6
    M("PropCNNEnsEspecificidad", dec(1 - falsas / (celdas - positivas)),
      f"{ES}:candidatos/cnn/test (precision, recall) y remuestreo_pareado.json (celdas, positivas)")
    M("PropCNNSobreLog", dec(cand["cnn"]["test"]["auprc"] / leer(BS, "logistica_por_pixel", "test"), 1),
      f"{ES}:candidatos/cnn/test/auprc / {BS}:logistica_por_pixel/test")


def ablacion_fuego() -> None:
    AF = "ablacion_fuego_propagacion.json"
    M("AblDesplazamiento", str(leer(AF, "desplazamiento_celdas")), f"{AF}:desplazamiento_celdas")
    M("AblCentroAuprc", dec(leer(AF, "linea_base_cercania_al_centro_auprc")), f"{AF}:linea_base_cercania_al_centro_auprc")
    M("AblCentroDist", dec(leer(AF, "fuego_respecto_al_centro", "distancia_media_centroide_al_centro"), 1),
      f"{AF}:fuego_respecto_al_centro/distancia_media_centroide_al_centro")
    orden = ["convlstm_s42", "convlstm_s1", "convlstm_s2", "convlstm_s3", "cnn_s42", "cnn_s1", "cnn_s3", "cnn_s2"]
    lineas = []
    for k in orden:
        m = leer(AF, "modelos", k)
        a = m["auprc_test"]
        arq, s = k.split("_s")
        nombre = {"convlstm": "ConvLSTM", "cnn": "CNN"}[arq]
        sigue = m["seguimiento_medio"]
        sigue_txt = "0{,}00" if abs(sigue) < 0.005 else dec(sigue, 2)
        lineas.append(f"    {nombre} & {s} & {dec(a['original'])} & {dec(a['sin_fuego'])} & "
                      f"{dec(a['desplazado'])} & {sigue_txt} \\\\")
    escribir("tab_ablacion_fuego.tex", lineas)
    usan = [k for k in orden if k != "cnn_s2" and leer(AF, "modelos", k, "auprc_test", "sin_fuego") < 0.1]
    no_usan = [k for k in orden if k != "cnn_s2" and k not in usan]
    assert usan == ["convlstm_s2", "cnn_s42", "cnn_s1", "cnn_s3"], usan
    assert no_usan == ["convlstm_s42", "convlstm_s1", "convlstm_s3"], no_usan
    sin = [leer(AF, "modelos", k, "auprc_test", "sin_fuego") for k in usan]
    M("AblUsanSinFuegoMin", dec(min(sin), 2), f"{AF}:modelos/(convlstm_s2, cnn_s42/1/3)/auprc_test/sin_fuego (min)")
    M("AblUsanSinFuegoMax", dec(max(sin), 2), f"{AF}:... (max)")
    caidas = [1 - leer(AF, "modelos", k, "auprc_test", "sin_fuego") / leer(AF, "modelos", k, "auprc_test", "original") for k in no_usan]
    M("AblNoUsanCaidaMin", pct(min(caidas)), f"{AF}:modelos/(convlstm_s42/1/3) 1 - sin_fuego/original (min)")
    M("AblNoUsanCaidaMax", pct(max(caidas)), f"{AF}:... (max)")


# ----------------------------------------------------------------------------
# VALIDEZ (v2 frente a v3)
# ----------------------------------------------------------------------------

def validez() -> None:
    R = "repeticion_negativos_v3.json"
    M("NegPixelesAntes", miles(leer(R, "antes_5507_pixeles", "pixeles_negativos_train")), f"{R}:antes_5507_pixeles/pixeles_negativos_train")
    M("NegTestVistoAntes", pct(leer(R, "antes_5507_pixeles", "test_en_pixel_visto"), 2), f"{R}:antes_5507_pixeles/test_en_pixel_visto")
    M("NegTestVistoAhora", pct(leer(R, "test", "fraccion_negativos_en_pixel_visto_en_train"), 1), f"{R}:test/fraccion_negativos_en_pixel_visto_en_train")
    M("NegTrainAhora", miles(leer(R, "train", "negativos")), f"{R}:train/negativos")
    M("NegTrainPixelesAhora", miles(leer(R, "train", "pixeles_negativos_distintos")), f"{R}:train/pixeles_negativos_distintos")
    X = "xgb_estaticas_vs_dinamicas.json"
    M("NegSoloEstaticas", dec(leer(X, "configuraciones", "parche_solo_estaticas", "auprc")), f"{X}:configuraciones/parche_solo_estaticas/auprc")
    M("NegTodas", dec(leer(X, "configuraciones", "parche_todas", "auprc")), f"{X}:configuraciones/parche_todas/auprc")

    V = "fuga_composites_vegetacion.json"
    dias = leer(V, "dias_relativos")
    for var in ("NDVI", "LAI"):
        a = dict(zip(dias, leer(V, "anomalia_media", var)))
        final = min(v for d, v in a.items() if d >= 0)
        M(f"Fuga{var}Vispera", pct(a[-1] / final), f"{V}:anomalia_media/{var} dia -1 / minimo desde el dia 0")
    M("FugaVegEventos", str(len(leer(V, "eventos"))), f"{V}:eventos (longitud)")

    C = "fuga_clc_postincendio_firms.json"
    pa = leer(C, "por_anyo")
    rb = [pa[str(y)]["delta_bosque_quemadas"] / pa[str(y)]["delta_bosque_resto"] for y in range(2012, 2018)]
    M("FugaClcBosqueMin", dec(min(rb), 0), f"{C}:por_anyo/2012-2017 delta_bosque_quemadas/resto (min)")
    M("FugaClcBosqueMax", dec(max(rb), 0), f"{C}:... (max)")
    rq = [pa[str(y)]["zona_quemada_clc2018_quemadas"] / pa[str(y)]["zona_quemada_clc2018_resto"] for y in range(2015, 2018)]
    M("FugaClcQuemadaMin", dec(min(rq), 0), f"{C}:por_anyo/2015-2017 zona_quemada_clc2018 quemadas/resto (min)")
    M("FugaClcQuemadaMax", dec(max(rq), 0), f"{C}:... (max)")
    rc = [pa[str(y)]["zona_quemada_clc2018_quemadas"] / pa[str(y)]["zona_quemada_clc2018_resto"] for y in (2019, 2020)]
    M("FugaClcControlMax", dec(max(rc), 1), f"{C}:por_anyo/2019-2020 zona_quemada_clc2018 quemadas/resto (max)")
    M("FugaJuntoFuego", str(CONSTANTES["IgnPctJuntoFuegoActivo"]) + "\\,\\%", "CONSTANTES (registro del plan, 03-12)")

    # tabla v2 -> v3, mismo modelo y mismo protocolo
    B2 = "baselines_ignicion_completo.json"
    B3 = "baselines_ignicion_v3.json"
    A2 = "ablaciones_ignicion.json"
    lstm3 = media_sd([leer(f"test_results_lstm_negv3_s{s}.json", "auprc") for s in (42, 1, 2)])[0]
    filas = [
        ("Umbral sobre FWI", leer(B2, "fwi_solo", "auprc"), leer(B3, "fwi_solo", "auprc")),
        ("Logística, píxel central", leer(B2, "logistica_pixel_central", "auprc"), leer(B3, "logistica_pixel_central", "auprc")),
        ("XGBoost, píxel central", leer(B2, "xgboost_central", "auprc"), leer(B3, "xgboost_central", "auprc")),
        ("Random Forest, píxel central", leer(B2, "random_forest_central", "auprc"), leer(B3, "random_forest_central", "auprc")),
        ("XGBoost, tres instantes", leer(B2, "xgboost_temporal", "auprc"), leer(B3, "xgboost_temporal", "auprc")),
        ("XGBoost, parche", leer(B2, "xgboost_parche", "auprc"), leer(B3, "xgboost_parche", "auprc")),
        ("LSTM (3 semillas)", leer(A2, "lstm", "auprc", "media"), lstm3),
        ("CNN (semilla 42)", leer(A2, "cnn", "auprc", "media"), leer("test_results_cnn_negv3.json", "auprc")),
        ("ConvLSTM (semilla 42)", leer(A2, "convlstm", "auprc", "media"), leer("test_results_convlstm_negv3.json", "auprc")),
    ]
    lineas = [f"    {n} & {dec(a)} & {dec(b)} & {dec_signo(b - a)} \\\\" for n, a, b in filas]
    escribir("tab_validez_ignicion.tex", lineas)
    arboles = [b - a for n, a, b in filas[2:6]]
    redes = [b - a for n, a, b in filas[6:]]
    M("ValArbolesCaidaMin", dec(-max(arboles), 2), "tab_validez_ignicion: caida de los cuatro arboles (min)")
    M("ValArbolesCaidaMax", dec(-min(arboles), 2), "... (max)")
    M("ValRedesCaidaMin", dec(-max(redes), 2), "tab_validez_ignicion: caida de las tres redes (min)")
    M("ValRedesCaidaMax", dec(-min(redes), 2), "... (max)")
    M("ValDistanciaAntes", dec(leer(B2, "xgboost_parche", "auprc") - leer(A2, "convlstm", "auprc", "media"), 2),
      f"{B2}:xgboost_parche - {A2}:convlstm")

    # propagacion: A2 (fugas de vegetacion y CLC) frente a A3
    P2 = "ablaciones_propagacion_firms.json"
    BS2 = "baselines_spread_firms.json"
    BS3 = "baselines_spread_firms_a3.json"
    cambios = []
    for arq in ("convlstm", "cnn", "lstm"):
        a = leer(P2, arq, "auprc", "media")
        b = media_sd([leer(f"resultados_spread_firms_a3_{arq}_s{s}.json", "auprc") for s in (42, 1, 2, 3)])[0]
        cambios.append(abs(b - a))
    bs2 = J(BS2)
    for k in ("logistica_por_pixel", "xgboost_rico", "random_forest_rico", "dilatacion_calibrada"):
        if k in bs2:
            a = bs2[k]["test"] if not isinstance(bs2[k]["test"], dict) else bs2[k]["test"]["auprc"]
            b3 = leer(BS3, k, "test")
            b = b3 if not isinstance(b3, dict) else b3["auprc"]
            cambios.append(abs(b - a))
    M("ValPropCambioMax", dec(max(cambios)), f"{P2}, {BS2} frente a A3: max |cambio| de AUPRC")


# ----------------------------------------------------------------------------
# INTERPRETABILIDAD
# ----------------------------------------------------------------------------

LEGIBLE = {
    "popdens_2020": "densidad de población", "dist_to_roads_mean": "distancia a carreteras",
    "dist_to_waterways_mean": "distancia a cauces", "slope_mean": "pendiente",
    "CLC_2018_scrub_proportion": "proporción de matorral", "NDVI": "NDVI",
    "is_natura2000": "Red Natura 2000", "elevation_mean": "elevación",
    "CLC_2018_agricultural_proportion": "proporción agrícola",
    "CLC_2018_forest_proportion": "proporción forestal", "LST": "LST", "FWI": "FWI",
    "SWI_020": "SWI a 20 días", "SWI_001": "SWI a 1 día", "t2m_max": "temperatura máxima",
    "CLC_current_agricultural_proportion": "proporción agrícola", "LAI": "LAI",
    "CLC_current_forest_proportion": "proporción forestal", "wind_v": "viento meridional",
}


def interpretabilidad() -> None:
    S = "shap_ignicion_v3_m7_n200.json"
    M("ShapIgnResiduo", dec(leer(S, "aditividad", "residuo_relativo"), 2), f"{S}:aditividad/residuo_relativo")
    M("ShapIgnExplicadas", str(leer(S, "muestreo", "explicadas")), f"{S}:muestreo/explicadas")
    M("ShapIgnFondo", str(leer(S, "muestreo", "fondo")), f"{S}:muestreo/fondo")
    M("ShapIgnNsamples", str(leer(S, "muestreo", "nsamples")), f"{S}:muestreo/nsamples")
    pc = leer(S, "convlstm", "por_canal")
    top = sorted(pc, key=pc.get, reverse=True)[:6]
    M("ShapIgnTopConvLSTM", ", ".join(LEGIBLE.get(t, t.replace("_", "\\_")) for t in top), f"{S}:convlstm/por_canal (6 primeros)")
    px = leer(S, "xgboost_parche", "por_canal")
    topx = sorted(px, key=px.get, reverse=True)[:6]
    M("ShapIgnTopXgb", ", ".join(LEGIBLE.get(t, t.replace("_", "\\_")) for t in topx), f"{S}:xgboost_parche/por_canal (6 primeros)")
    M("ShapIgnRho", dec(leer(S, "comparacion", "rho"), 2), f"{S}:comparacion/rho")
    M("ShapIgnRhoP", dec(leer(S, "comparacion", "p_valor"), 3), f"{S}:comparacion/p_valor")
    d = leer(S, "convlstm", "por_distancia_al_centro")
    M("ShapIgnConcCentro", dec(d["concentracion_hasta_radio"]["0"], 0), f"{S}:convlstm/por_distancia_al_centro/concentracion_hasta_radio/0")
    M("ShapIgnConcRadioCuatro", dec(d["concentracion_hasta_radio"]["4"], 0), f"{S}:.../concentracion_hasta_radio/4")
    M("ShapIgnFracRadioCuatro", pct(d["fraccion_hasta_radio"]["4"]), f"{S}:.../fraccion_hasta_radio/4")
    M("ShapIgnCeldasRadioCuatro", pct(d["fraccion_celdas_hasta_radio"]["4"]), f"{S}:.../fraccion_celdas_hasta_radio/4")
    M("ShapIgnMasAlla", pct(d["fraccion_mas_alla"]), f"{S}:.../fraccion_mas_alla")
    M("ShapIgnMaxD", str(d["max_d"]), f"{S}:.../max_d")

    # estabilidad entre tandas
    a = leer("shap_ignicion_v3_m7.json", "convlstm", "por_canal")
    b = leer("shap_ignicion_v3_m8.json", "convlstm", "por_canal")
    ks = sorted(a)
    M("ShapIgnRhoTandas", dec(spearmanr([a[k] for k in ks], [b[k] for k in ks])[0], 2),
      "shap_ignicion_v3_m7.json frente a _m8.json: Spearman de convlstm/por_canal")

    F = "shap_por_familias.json"
    for mod, n in (("ignicion_convlstm", "IgnConvLSTM"), ("ignicion_xgboost_parche", "IgnXgb"),
                   ("propagacion_convlstm_media", "PropConvLSTM"), ("propagacion_cnn_media", "PropCNN"),
                   ("propagacion_convlstm_contraste", "PropConvLSTMContraste"), ("propagacion_cnn_contraste", "PropCNNContraste")):
        m = leer(F, "modelos", mod)
        M(f"Fam{n}Estaticas", pct(m["estaticas"]), f"{F}:modelos/{mod}/estaticas")
        M(f"Fam{n}Dinamicas", pct(m["dinamicas"]), f"{F}:modelos/{mod}/dinamicas")
        nomf = {"meteorologia": "Meteo", "presencia_humana": "Humana", "cobertura_y_combustible": "Cobertura",
                "relieve_e_hidrografia": "Relieve", "humedad_del_suelo": "Suelo", "vegetacion": "Vegetacion",
                "calendario": "Calendario", "fuego_de_hoy": "Fuego"}
        for fam, v in m["por_familia"].items():
            M(f"Fam{n}{nomf[fam]}", pct(v), f"{F}:modelos/{mod}/por_familia/{fam}")
        if "presencia_humana" in m["media_por_canal"]:
            M(f"Fam{n}HumanaPorCanal", pct(m["media_por_canal"]["presencia_humana"], 1), f"{F}:modelos/{mod}/media_por_canal/presencia_humana")
            M(f"Fam{n}MeteoPorCanal", pct(m["media_por_canal"]["meteorologia"], 1), f"{F}:modelos/{mod}/media_por_canal/meteorologia")
        M(f"Fam{n}CanalesMeteo", str(m["canales"]["meteorologia"]), f"{F}:modelos/{mod}/canales/meteorologia")
        M(f"Fam{n}CanalesHumana", str(m["canales"]["presencia_humana"]), f"{F}:modelos/{mod}/canales/presencia_humana")

    # propagacion: residuos, estabilidad y canales mas atribuidos
    res = []
    for arq in ("convlstm", "cnn"):
        for t in ("m7", "m8", "m7_contraste", "m8_contraste"):
            res.append(leer(f"shap_propagacion_a3_{arq}_s42_{t}.json", "aditividad", "residuo_relativo"))
    M("ShapPropResiduoMin", dec(min(res), 2), "shap_propagacion_a3_*_s42_*.json:aditividad/residuo_relativo (min)")
    M("ShapPropResiduoMax", dec(max(res), 2), "... (max)")
    rhos = []
    for arq in ("convlstm", "cnn"):
        for suf in ("", "_contraste"):
            a = leer(f"shap_propagacion_a3_{arq}_s42_m7{suf}.json", "red", "por_canal")
            b = leer(f"shap_propagacion_a3_{arq}_s42_m8{suf}.json", "red", "por_canal")
            ks = sorted(a)
            rhos.append(spearmanr([a[k] for k in ks], [b[k] for k in ks])[0])
    M("ShapPropRhoMin", dec(min(rhos), 2), "shap_propagacion_a3_*_m7 frente a _m8: Spearman de red/por_canal (min)")
    pcp = leer("shap_propagacion_a3_convlstm_s42_m7_contraste.json", "red", "por_canal")
    topp = sorted(pcp, key=pcp.get, reverse=True)[:5]
    M("ShapPropTop", ", ".join(LEGIBLE.get(t, t.replace("_", "\\_")) for t in topp),
      "shap_propagacion_a3_convlstm_s42_m7_contraste.json:red/por_canal (5 primeros)")
    M("ShapPropXgbVecinos", pct(leer("baselines_spread_firms_a3.json", "xgboost_rico", "importancias_top15", "vecinos_7x7")),
      "baselines_spread_firms_a3.json:xgboost_rico/importancias_top15/vecinos_7x7")
    M("ShapPropXgbDistancia", pct(leer("baselines_spread_firms_a3.json", "xgboost_rico", "importancias_top15", "distancia")),
      "baselines_spread_firms_a3.json:xgboost_rico/importancias_top15/distancia")


# ----------------------------------------------------------------------------
# B5 y B6, si ya existen
# ----------------------------------------------------------------------------

def validacion_progresiva() -> None:
    VP = "validacion_cruzada_temporal_v3.json"
    pl = leer(VP, "pliegues")
    anyos = sorted(pl)
    M("VpPrimerAnyo", anyos[0], f"{VP}:pliegues (primer anyo)")
    M("VpUltimoAnyo", anyos[-1], f"{VP}:pliegues (ultimo anyo)")
    M("VpPliegues", str(len(anyos)), f"{VP}:pliegues (numero)")
    mods = (("logistica_central", "Log"), ("random_forest_central", "Rf"), ("xgboost_parche", "Xgb"))
    lineas = []
    for a in anyos:
        fila = [a, miles(leer(VP, "pliegues", a, "xgboost_parche", "n"))]
        mejor = leer(VP, "mejor_por_pliegue", a)
        for k, _ in mods:
            v = dec(leer(VP, "pliegues", a, k, "auprc"))
            fila.append(f"\\textbf{{{v}}}" if k == mejor else v)
        lineas.append("    " + " & ".join(fila) + " \\\\")
    lineas.append("    \\hline")
    fila = ["\\multicolumn{2}{|l|}{Media $\\pm$ desviación}"]
    for k, n in mods:
        r = leer(VP, "resumen_pliegues", k)
        fila.append(f"{dec(r['media'])} $\\pm$ {dec(r['desv'])}")
        M(f"Vp{n}Media", dec(r["media"]), f"{VP}:resumen_pliegues/{k}/media")
        M(f"Vp{n}Desv", dec(r["desv"]), f"{VP}:resumen_pliegues/{k}/desv")
        M(f"Vp{n}Min", dec(r["min"]), f"{VP}:resumen_pliegues/{k}/min")
        M(f"Vp{n}Max", dec(r["max"]), f"{VP}:resumen_pliegues/{k}/max")
    lineas.append("    " + " & ".join(fila) + " \\\\")
    escribir("tab_validacion_progresiva.tex", lineas)
    gana = set(leer(VP, "mejor_por_pliegue").values())
    assert gana == {"xgboost_parche"}, gana

    po = leer(VP, "particion_oficial_por_anyo", "xgboost_parche")
    for a, n in (("2021", "VeintiUno"), ("2022", "VeintiDos"), ("2023", "VeintiTres"), ("2024", "VeintiCuatro")):
        M(f"VpXgbAnyo{n}", dec(po[a]["auprc"]), f"{VP}:particion_oficial_por_anyo/xgboost_parche/{a}/auprc")
    assert abs(po["test_completo"]["auprc"] - leer("baselines_ignicion_v3.json", "xgboost_parche", "auprc")) < 1e-4

    g = leer(VP, "xgboost_por_grupos")
    for k, n in (("todas", "Todas"), ("solo_estaticas", "Estaticas"), ("solo_dinamicas", "Dinamicas"),
                 ("solo_calendario", "Calendario"), ("estaticas_y_calendario", "EstaticasCal"),
                 ("dinamicas_y_calendario", "DinamicasCal")):
        M(f"Grupo{n}", dec(g[k]["test"]["auprc"]), f"{VP}:xgboost_por_grupos/{k}/test/auprc")
        M(f"Grupo{n}Cols", str(g[k]["columnas"]), f"{VP}:xgboost_por_grupos/{k}/columnas")


def opcionales() -> None:
    if (OUT / "validacion_cruzada_temporal_v3.json").exists():
        validacion_progresiva()
    M("HayDireccion", "1" if (OUT / "direccion_avance_propagacion.json").exists() else "0", "existe outputs/direccion_avance_propagacion.json")


# ----------------------------------------------------------------------------

# Las que cita el Abstract, que lleva punto decimal.
PARA_EL_ABSTRACT = ("IgnXgbAuprc", "IgnEnsAuprc", "CapEnsUno", "PropConvLSTMAuprc", "PropCNNAuprc",
                    "PropCNNSobreXgb", "PropConvLSTMSobreXgb", "PropPrevTest")


def abstract() -> None:
    valores = {n: v for n, v, _ in macros}
    for n in PARA_EL_ABSTRACT:
        ingles = valores[n].replace("{,}", ".").replace("\\,\\%", "\\%")
        M(f"En{n}", ingles, f"\\cif{n} con formato ingles")


def escribir(nombre: str, lineas: list[str]) -> None:
    cab = f"% GENERADO por scripts/memoria/cifras_resultados.py desde outputs/*.json. No editar a mano.\n"
    (DEST / nombre).write_text(cab + "\n".join(lineas) + "\n")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    ignicion()
    busqueda_convlstm()
    proporcion_real()
    filtro_fisico()
    ignicion_2025()
    fallos_ignicion()
    ignicion_sin_variables()
    espacio_y_tiempo()
    propagacion()
    ablacion_fuego()
    validez()
    interpretabilidad()
    opcionales()
    abstract()
    vistos = set()
    out = ["% GENERADO por scripts/memoria/cifras_resultados.py desde outputs/*.json.",
           "% No editar a mano: se regenera con",
           "%     .venv/bin/python scripts/memoria/cifras_resultados.py",
           "% Cada macro lleva su fuente (fichero:clave) en el comentario de la derecha.",
           "%",
           "% Lo cargan varios capitulos (desarrollo, resultados, conclusiones) con",
           "% \\input{generado/cifras}: la guarda hace que solo se lea la primera vez,",
           "% y asi cada capitulo compila tambien por separado (\\includeonly).",
           "\\ifdefined\\cifrasCargadas\\endinput\\fi",
           "\\def\\cifrasCargadas{}", "",
           "% Carga una tabla de generado/ dentro de un tabular. Con \\input, el \\hline",
           "% de despues da «Misplaced \\noalign»: hace falta la primitiva de TeX.",
           "\\makeatletter",
           "\\newcommand{\\tablaGenerada}[1]{\\@@input generado/#1.tex }",
           "\\makeatother", ""]
    for nombre, valor, fuente in macros:
        if nombre in vistos:
            raise SystemExit(f"macro repetida: {nombre}")
        vistos.add(nombre)
        out.append(f"\\newcommand{{\\cif{nombre}}}{{{valor}}} % {fuente}")
    (DEST / "cifras.tex").write_text("\n".join(out) + "\n")
    print(f"{len(macros)} macros y {len(list(DEST.glob('tab_*.tex')))} tablas en {DEST.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
