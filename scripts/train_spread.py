#!/usr/bin/env python3
"""Entrenador unico de propagacion.

Sustituye a los seis que habia (commit a178f19). El protocolo es el de ignicion:
seleccion por AUPRC, umbral congelado una sola vez en validacion y guardado
dentro del checkpoint, y la evaluacion de test lo LEE.

La barra a batir son las cinco lineas base de outputs/baselines_spread.json.
La mas fuerte es xgboost_rico (100 rasgos por pixel) con 0,16157 de AUPRC en
test; le siguen la logistica por pixel con 0,12600 y la dilatacion calibrada con
0,05536. Si no las bate, el resultado es que no aporta, y eso se escribe.
El modelo servido saca 0,55465, es decir 3,43x la mas fuerte de las cinco.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import aspecto
from src.features import SPREAD_FEATURES, SPREAD_FEATURES_V1
from src.models.prop import ARQUITECTURAS_PROPAGACION, construir_modelo_propagacion
from src.models.spread_baselines import RASGOS_FRENTE, auprc_agrupado, rasgos_por_pixel
from src.models.spread_checkpoint import guardar_checkpoint

CANALES = list(SPREAD_FEATURES) + ["fire_state"]
# Los 23 rasgos + fire_state con los que se entreno el modelo entregado (v1).
CANALES_V1 = list(SPREAD_FEATURES_V1) + ["fire_state"]
IDX_U, IDX_V = CANALES.index("wind_u"), CANALES.index("wind_v")
# Los ocho sectores van contiguos: lo clava tests/test_features.py.
IDX_ASPECTO_0 = CANALES.index("aspect_1")

# Que vistas de cada muestra ve el entrenamiento, por indice de transformacion.
#
# `diedrico` (las ocho) se MIDIO el 2026-09-29 y sale peor: 0,43366 de AUPRC de
# validacion frente a 0,57068. La razon es fisica, no de implementacion: rotar
# el parche gira los ocho canales de orientacion pero NO gira LST, NDVI, SWI ni
# FWI, que estan en la misma celda. En el hemisferio norte la ladera sur esta
# mas seca por exposicion solar, y rotar 90 grados fabrica mundos imposibles --
# orientacion de ladera este con la humedad de una sur.
#
# `espejo` (identidad + t=4) no tiene ese problema: el este-oeste deja el sur
# donde esta. Es la restriccion que el autor de la v1 escribio a mano, y tenia
# razon. Lo que la v1 SI tenia mal era la permutacion: intercambiaba
# aspect_4 <-> aspect_6 y con la convencion de intervalos toca 4 <-> 5.
#
# `espejo_v1` reproduce el espejo del modelo entregado, con su permutacion
# equivocada a sabiendas. Solo existe para las condiciones v1.
ESPEJO_V1 = 8
AUGMENTACIONES = {"ninguna": (0,), "espejo": (0, 4),
                  "diedrico": (0, 1, 2, 3, 4, 5, 6, 7),
                  "espejo_v1": (0, ESPEJO_V1)}
_VALIDAS = {"v1": {"ninguna", "espejo_v1"}, "v2": {"ninguna", "espejo", "diedrico"}}


def canales_de(rasgos):
    """La lista de canales (rasgos + fire_state) de las condiciones v1 o v2."""
    if rasgos not in ("v1", "v2"):
        raise ValueError(f"--rasgos debe ser v1 o v2, no {rasgos!r}")
    return list(CANALES_V1 if rasgos == "v1" else CANALES)


def validar_combinacion(rasgos, augmentacion, tta=False, arquitectura="convlstm"):
    """Rechaza las combinaciones que no existen.

    v1 no trae aspect_1, que necesitan `espejo` y `diedrico`; v2 no tiene el
    espejo v1, que mide otra cosa. La LSTM no admite --tta: el TTA diedrico no
    transforma los 5 canales de rasgos del frente.
    """
    if tta and arquitectura == "lstm":
        raise SystemExit(
            "--tta no existe con --arquitectura lstm: el TTA diedrico rota las "
            "entradas de un modelo por pixel sin recalcular los 5 rasgos del "
            "frente, que quedarian desalineados sin avisar"
        )
    if rasgos not in _VALIDAS or augmentacion not in _VALIDAS[rasgos]:
        raise SystemExit(
            f"--augmentacion {augmentacion} no existe con --rasgos {rasgos}: "
            f"admite {sorted(_VALIDAS.get(rasgos, []))}"
        )
    if tta and rasgos == "v1":
        raise SystemExit(
            "--tta no existe con --rasgos v1: el TTA diedrico necesita los 8 "
            "sectores de orientacion y v1 solo trae aspect_4/5/6; permutaria "
            "canales equivocados sin avisar"
        )


def espejo_v1(x, y, m, canales):
    """El espejo horizontal del modelo entregado, bit a bit.

    La permutacion aspect_4 <-> aspect_6 es ERRONEA A SABIENDAS: la correcta es
    4 <-> 5. Se conserva para reproducir las condiciones del v1 (spec §2.1,
    docs/superpowers/specs/2026-10-21-cnn-lstm-ablaciones-design.md). No usar
    fuera de ellas. Se aplica ANTES de normalizar, como en el original.
    """
    i_u = canales.index("wind_u")
    i_se, i_sw = canales.index("aspect_4"), canales.index("aspect_6")
    x = torch.flip(x, [-1]).clone()
    y, m = torch.flip(y, [-1]), torch.flip(m, [-1])
    x[:, i_u] = -x[:, i_u]
    x[:, [i_se, i_sw]] = x[:, [i_sw, i_se]]
    return x, y, m


def transformar_diedrico(x, t, i0_aspecto, i_u, i_v):
    """La transformacion `t` (0..7) del grupo diedrico sobre (T, C, H, W).

    t en 0..3 son las rotaciones de 90*t; t en 4..7 son esas mismas compuestas
    con el espejo horizontal. Las ocho son EXACTAS -- no interpolan -- porque
    los ocho sectores de orientacion permutan y el viento gira como vector.

    La composicion importa y no es conmutativa. El movimiento espacial es
    espejo(rot(.)), luego sobre sectores sigma = sigma_espejo o sigma_rot, y la
    permutacion de CANALES es su inversa: perm = perm_rot o perm_espejo, en ese
    orden. Al reves sale otra permutacion, valida como grupo y equivocada como
    geometria, que es justo el fallo que no lanza nada.
    """
    k, espejo = t % 4, t >= 4
    y = torch.rot90(x, k, dims=(-2, -1))
    perm = aspecto.permutacion_rotacion(k)
    # El canal es SIEMPRE el eje -3: (..., C, H, W). Indexar por `dim=1` valdria
    # para el (T,C,H,W) del Dataset y romperia con el (B,T,C,H,W) que llega en
    # inferencia, que es como lo usa el TTA de evaluate_spread.
    u, v = aspecto.rotar_viento(y[..., i_u, :, :].clone(), y[..., i_v, :, :].clone(), k)
    if espejo:
        y = torch.flip(y, [-1])
        u, v = aspecto.espejar_viento(torch.flip(u, [-1]), torch.flip(v, [-1]))
        perm = [perm[e] for e in aspecto.permutacion_espejo()]
    y = y.clone()
    y[..., i0_aspecto:i0_aspecto + 8, :, :] = y[..., [i0_aspecto + p for p in perm], :, :]
    y[..., i_u, :, :], y[..., i_v, :, :] = u, v
    return y


def transformar_etiqueta(t, *tensores):
    """Las mismas rotaciones y espejo sobre y / mascara, que no tienen canales."""
    k, espejo = t % 4, t >= 4
    salida = []
    for a in tensores:
        a = torch.rot90(a, k, dims=(-2, -1))
        salida.append(torch.flip(a, [-1]) if espejo else a)
    return salida


class MuestrasSpread(Dataset):
    """Los .pt del generador, precargados en RAM.

    Se leen una sola vez: el volumen externo se desconecta, y releer 2.141
    ficheros por epoca es pedirle que se caiga a mitad de corrida.
    """

    def __init__(self, directorio, media, desv, transformaciones=(0,), canales=CANALES,
                 rasgos_frente=None, canales_modelo=None):
        # `canales` son los canales de los DATOS (los de los .pt): contra ellos se
        # comprueba cada fichero y sobre ellos actuan el espejo y la rotacion, que
        # buscan wind_u o aspect_4 por nombre. `canales_modelo` (None = todos) es
        # lo que ve la red tras transformar (H7, --excluir-canales); `media` y
        # `desv` son los de ESOS canales. Seleccionar despues de transformar es lo
        # que impide que quitar un canal rompa la augmentacion.
        # `rasgos_frente` = (media5, desv5) para la LSTM; no se llama `rasgos`
        # para no confundirlo con --rasgos v1/v2. None = solo los canales.
        self.transformaciones = tuple(transformaciones)
        self.media, self.desv = media, desv
        self.rasgos_frente = rasgos_frente
        self.canales = list(canales)
        self.idx_modelo = None
        if canales_modelo is not None and list(canales_modelo) != self.canales:
            ausentes = [c for c in canales_modelo if c not in self.canales]
            if ausentes:
                raise ValueError(f"canales_modelo trae {ausentes}, que no estan en los "
                                 f"canales de los datos")
            self.idx_modelo = [self.canales.index(c) for c in canales_modelo]
        self.items = []
        for f in sorted(Path(directorio).glob("fuego_*.pt")):
            d = torch.load(f, weights_only=False)
            if d["canales"] != canales:
                raise RuntimeError(
                    f"{f} trae {len(d['canales'])} canales y el entrenador espera "
                    f"{len(canales)}. Los directorios de parches v1 y v2 se parecen: "
                    f"comprueba --datos. Recortar o difundir aqui entrenaria un "
                    f"modelo con los canales desalineados y sin un solo aviso."
                )
            self.items.append((d["x"], d["y"], d["mascara"]))
        if not self.items:
            raise RuntimeError(f"no hay muestras en {directorio}")

    def __len__(self):
        return len(self.items) * len(self.transformaciones)

    def __getitem__(self, i):
        n = len(self.items)
        x, y, m = self.items[i % n]
        t = self.transformaciones[i // n]
        if t == ESPEJO_V1:
            x, y, m = espejo_v1(x, y, m, self.canales)
        elif t:
            x = transformar_diedrico(x, t, IDX_ASPECTO_0, IDX_U, IDX_V)
            y, m = transformar_etiqueta(t, y, m)
        if self.rasgos_frente is None:
            if self.idx_modelo is not None:
                x = x[:, self.idx_modelo]
            return (x - self.media) / self.desv, y, m
        # Los rasgos del frente se calculan sobre el tensor CRUDO ya transformado
        # y antes de normalizar: la distancia y los vecinos viven en celdas, y
        # sobre la vista espejada el frente esta en otro sitio. Calcularlos antes
        # de la transformacion los dejaria desalineados con los canales.
        fuego = x[-1, self.canales.index("fire_state")] > 0
        r = rasgos_por_pixel(x.numpy(), fuego.numpy(), self.canales)[..., :5]
        mu, sd = self.rasgos_frente
        r = (torch.from_numpy(np.ascontiguousarray(r)).permute(2, 0, 1) - mu.view(5, 1, 1)) \
            / sd.view(5, 1, 1)
        r = r.unsqueeze(0).expand(x.shape[0], -1, -1, -1)
        if self.idx_modelo is not None:
            x = x[:, self.idx_modelo]
        return torch.cat([(x - self.media) / self.desv, r], dim=1), y, m


def estadisticas_rasgos(items, canales):
    """Media y desviacion de los 5 rasgos del frente sobre todas las celdas.

    `items` son las muestras de train SIN transformar (`tr.items`): las estadisticas
    no deben depender de la augmentacion, y las usa tambien el evaluador, que no
    tiene train a mano, por eso van dentro del checkpoint.
    """
    r = np.concatenate([
        rasgos_por_pixel(x.numpy(), (x[-1, canales.index("fire_state")] > 0).numpy(),
                         canales)[..., :5].reshape(-1, 5)
        for x, _, _ in items]).astype(np.float64)
    return (torch.tensor(r.mean(0), dtype=torch.float32),
            torch.tensor(r.std(0), dtype=torch.float32))


def canales_del_modelo(canales_datos, excluir, arquitectura):
    """Los canales que ve la red: los de los datos menos los excluidos (H7).

    `fire_state` no se puede quitar: es la unica pista de DONDE arde, sin ella
    la tarea deja de ser propagacion. La LSTM tampoco admite exclusiones: sus
    rasgos del frente se calculan por nombre de canal sobre el tensor completo.
    Un nombre mal escrito se rechaza nombrandolo; ignorarlo entrenaria la
    referencia creyendo que se mide una exclusion.
    """
    if not excluir:
        return list(canales_datos)
    if arquitectura == "lstm":
        raise SystemExit("--excluir-canales no existe con --arquitectura lstm: sus "
                         "rasgos del frente se calculan por nombre de canal")
    if "fire_state" in excluir:
        raise SystemExit("--excluir-canales no admite fire_state: sin el no hay "
                         "propagacion que predecir")
    desconocidos = [c for c in excluir if c not in canales_datos]
    if desconocidos:
        raise SystemExit(f"--excluir-canales: {desconocidos} no esta(n) en los canales "
                         f"de los datos {list(canales_datos)}")
    return [c for c in canales_datos if c not in set(excluir)]


def submuestra_train(n, fraccion, semilla):
    """Indices (ordenados) del subconjunto de train para --fraccion-train (H8).

    Permuta con `default_rng(semilla)` y toma las `round(F*n)` primeras: con una
    misma semilla el 25 % queda dentro del 50 % y este dentro del 75 %, asi que
    la curva de datos compara conjuntos anidados y no sorteos distintos. Con
    F=1 devuelve todo SIN permutar, para que el valor por defecto sea la
    referencia exacta.
    """
    if not 0 < fraccion <= 1:
        raise SystemExit(f"--fraccion-train debe cumplir 0 < F <= 1, no {fraccion}")
    if fraccion == 1.0:
        return list(range(n))
    k = max(1, round(fraccion * n))
    return sorted(int(i) for i in np.random.default_rng(semilla).permutation(n)[:k])


def perdida_focal(logit, y, m, pos_weight, gamma):
    """BCE con logits por celda (con su pos_weight) por (1 - p_t)^gamma, enmascarada.

    p_t es la probabilidad de la clase verdadera. La normalizacion es la de la
    BCE de siempre -- por celdas evaluables --, de modo que con gamma=0 coincide
    con ella y el unico cambio es quitar peso a las celdas ya bien clasificadas.
    """
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight,
                                             reduction="none")
    p = torch.sigmoid(logit)
    p_t = torch.where(y > 0.5, p, 1 - p)
    return (bce * (1 - p_t) ** gamma * m).sum() / m.sum().clamp(min=1)


def tensores_de_normalizacion(stats, rasgos=SPREAD_FEATURES):
    rasgos = list(rasgos)
    faltan = [c for c in rasgos if c not in stats]
    if faltan:
        raise KeyError(f"spread_stats.json no cubre {faltan}")
    media = [stats[c]["mean"] for c in rasgos] + [0.0]   # fire_state binario
    desv = [stats[c]["std"] for c in rasgos] + [1.0]
    forma = (1, len(rasgos) + 1, 1, 1)
    return (torch.tensor(media, dtype=torch.float32).view(forma),
            torch.tensor(desv, dtype=torch.float32).view(forma))


def predecir_con_tta(modelo, x, dispositivo):
    """Promedia las ocho transformaciones deshaciendo cada una antes de sumar.

    El espejo se aplico DESPUES de rotar, asi que se deshace ANTES de desrotar;
    la inversa de la rotacion k es la -k.
    """
    acumulado = None
    for t in range(8):
        salida = modelo(transformar_diedrico(x, t, IDX_ASPECTO_0, IDX_U, IDX_V).to(dispositivo))
        p = torch.sigmoid(salida["spread_probability"]).cpu()
        if t >= 4:
            p = torch.flip(p, [-1])
        p = torch.rot90(p, -(t % 4), dims=(-2, -1))
        acumulado = p if acumulado is None else acumulado + p
    return acumulado / 8.0


def evaluar(modelo, cargador, dispositivo, tta=False):
    """AUPRC agrupado sobre las celdas evaluables, y las probabilidades crudas."""
    modelo.eval()
    Y, P, M = [], [], []
    with torch.no_grad():
        for x, y, m in cargador:
            if tta:
                p_lote = predecir_con_tta(modelo, x, dispositivo)[:, 0].numpy()
            else:
                logit = modelo(x.to(dispositivo))["spread_probability"].cpu()
                p_lote = torch.sigmoid(logit)[:, 0].numpy()
            Y.append(y[:, 0].numpy().astype(bool))
            P.append(p_lote)
            M.append(m[:, 0].numpy().astype(bool))
    Y = np.concatenate(Y); P = np.concatenate(P); M = np.concatenate(M)
    return auprc_agrupado(list(Y), list(P), list(M)), Y, P, M


def promediar_pesos(estados):
    """La media elemento a elemento de varios state_dict (SWA).

    Los tensores enteros -- num_batches_tracked de BatchNorm -- se copian del
    primero en vez de promediarse: promediarlos como float los corrompe.
    """
    if not estados:
        raise ValueError("no se puede promediar una lista vacia de pesos")
    media = {}
    for k in estados[0]:
        if not estados[0][k].is_floating_point():
            media[k] = estados[0][k].clone()
            continue
        media[k] = torch.stack([e[k].float() for e in estados]).mean(0).to(estados[0][k].dtype)
    return media


def umbral_por_f1(y, p, m):
    """Se elige UNA vez, en validacion, sobre el modelo ya seleccionado."""
    yv, pv = y[m], p[m]
    mejor, mejor_u = -1.0, 0.5
    # 400 puntos, no 60: el maximo de F1 en la meseta es plano y con 60
    # cuantiles el umbral depende de la resolucion del barrido. Medido el
    # 2026-09-29 sobre los MISMOS scores, 60 dan 0,99037 y 400 dan 0,99316,
    # con recalls de test que difieren en 5 puntos.
    for u in np.quantile(pv, np.linspace(0.90, 0.9999, 400)):
        pred = pv >= u
        tp = int((pred & yv).sum()); fp = int((pred & ~yv).sum()); fn = int((~pred & yv).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > mejor:
            mejor, mejor_u = f1, float(u)
    return mejor_u, mejor


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datos", default=str(config.PROCESSED_DIR / "patches" / "spread_effis"))
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--paciencia", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=42,
                    help="una sola corrida no distingue una mejora del ruido de "
                         "inicializacion; varias semillas dan la barra de error")
    ap.add_argument("--augmentacion", choices=sorted(AUGMENTACIONES), default="espejo",
                    help="que vistas ve el entrenamiento; ver AUGMENTACIONES")
    ap.add_argument("--rasgos", choices=["v1", "v2"], default="v2",
                    help="v1 = los 23 rasgos del modelo entregado; v2 = los 29 actuales")
    ap.add_argument("--tta", action="store_true",
                    help="congela el umbral promediando las ocho vistas; se guarda "
                         "en el checkpoint y quien lo sirva tiene que aplicarlo")
    ap.add_argument("--swa-desde", type=int, default=0,
                    help="epoca a partir de la cual se promedian los pesos (0 = argmax)")
    ap.add_argument("--arquitectura", choices=list(ARQUITECTURAS_PROPAGACION),
                    default="convlstm")
    ap.add_argument("--dropout", type=float, default=0.15, help="H4")
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="H4, va al AdamW")
    ap.add_argument("--pos-weight", choices=["medido", "raiz"], default="medido",
                    help="H5: medido = (evaluables - positivas) / positivas; raiz = su raiz")
    ap.add_argument("--perdida", choices=["bce", "focal"], default="bce", help="H5")
    ap.add_argument("--gamma", type=float, default=None,
                    help="exponente de la focal (2.0 si no se da); con --perdida bce es un error")
    ap.add_argument("--excluir-canales", nargs="+", default=[], metavar="CANAL",
                    help="H7: quita canales de la ENTRADA del modelo; los datos y el "
                         "espejo siguen viendo todos")
    ap.add_argument("--fraccion-train", type=float, default=1.0,
                    help="H8: fraccion de los incendios de train, 0 < F <= 1")
    ap.add_argument("--salida", default=str(Path("models") / "spread_effis_v1.pth"),
                    help="por defecto es el checkpoint ENTREGADO")
    ap.add_argument("--sobrescribir", action="store_true",
                    help="permite escribir sobre una --salida que ya existe")
    ap.add_argument("--historial", default=str(config.OUTPUTS_DIR / "historial_spread.json"))
    args = ap.parse_args()
    validar_combinacion(args.rasgos, args.augmentacion, tta=args.tta,
                        arquitectura=args.arquitectura)
    if args.tta and args.excluir_canales:
        raise SystemExit(
            "--tta no existe con --excluir-canales: el TTA diedrico rota el lote "
            "YA seleccionado con indices de los canales completos (aspect_*, "
            "wind_u/v), asi que con canales quitados rotaria los equivocados y "
            "congelaria el umbral sin avisar")
    # Antes de mirar parches o disco: --salida vale por defecto el modelo entregado
    # y models/ no esta en git, asi que un --salida olvidado lo destruiria.
    if Path(args.salida).exists() and not args.sobrescribir:
        raise SystemExit(f"{args.salida} ya existe: usa otra --salida o "
                         f"--sobrescribir para pisarlo")
    if args.perdida == "bce" and args.gamma is not None:
        raise SystemExit("--gamma solo tiene sentido con --perdida focal")
    gamma = (2.0 if args.gamma is None else args.gamma) if args.perdida == "focal" else None
    if not 0 < args.fraccion_train <= 1:
        raise SystemExit(f"--fraccion-train debe cumplir 0 < F <= 1, no {args.fraccion_train}")
    canales = canales_de(args.rasgos)            # los de los datos
    canales_modelo = canales_del_modelo(canales, args.excluir_canales, args.arquitectura)

    torch.manual_seed(args.semilla)
    np.random.default_rng(args.semilla)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else
                               "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🚀 propagacion en {dispositivo} | hidden={args.hidden}")

    stats = json.loads((config.PROCESSED_DIR / "spread_stats.json").read_text())
    media, desv = tensores_de_normalizacion(stats, rasgos=canales_modelo[:-1])

    base = Path(args.datos)
    vistas = AUGMENTACIONES[args.augmentacion]
    rasgos_frente = None
    if args.arquitectura == "lstm":
        # Las estadisticas salen de train sin transformar y se pasan a los dos
        # datasets: val tiene que normalizar con las de train, no con las suyas.
        crudo = MuestrasSpread(base / "train", media, desv, canales=canales)
        crudo.items = [crudo.items[i] for i in
                       submuestra_train(len(crudo.items), args.fraccion_train, args.semilla)]
        rasgos_frente = estadisticas_rasgos(crudo.items, canales)
    tr = MuestrasSpread(base / "train", media, desv, transformaciones=vistas,
                        canales=canales, rasgos_frente=rasgos_frente,
                        canales_modelo=canales_modelo)
    # Antes del espejo y del pos_weight: se sortean incendios, no vistas.
    tr.items = [tr.items[i] for i in
                submuestra_train(len(tr.items), args.fraccion_train, args.semilla)]
    va = MuestrasSpread(base / "val", media, desv, canales=canales,
                        rasgos_frente=rasgos_frente, canales_modelo=canales_modelo)
    print(f"📦 train {len(tr)} ({args.augmentacion} x{len(vistas)}) | val {len(va)}")

    # pos_weight de la prevalencia MEDIDA, no de un alpha elegido a mano.
    pos = sum(int((y[0].bool() & m[0].bool()).sum()) for _, y, m in tr.items)
    ev = sum(int(m[0].bool().sum()) for _, _, m in tr.items)
    peso = (ev - pos) / pos
    if args.pos_weight == "raiz":
        peso = peso ** 0.5
    print(f"⚖️  {pos} positivas de {ev} evaluables ({pos/ev*100:.3f} %) -> "
          f"pos_weight={peso:.1f} ({args.pos_weight})")

    modelo = construir_modelo_propagacion(args.arquitectura,
                                          input_channels=len(canales_modelo),
                                          hidden_dims=args.hidden,
                                          dropout=args.dropout).to(dispositivo)
    print(f"🧠 {sum(p.numel() for p in modelo.parameters() if p.requires_grad):,} parametros")

    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(peso, device=dispositivo),
                                reduction="none")
    peso_t = torch.tensor(peso, device=dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epocas, eta_min=1e-6)

    c_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=0)
    c_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=0)

    historial, mejor, mejor_ep, sin_mejora = [], -1.0, -1, 0
    estado_mejor, pesos_swa = None, []
    for ep in range(1, args.epocas + 1):
        modelo.train()
        t0, perdidas = time.time(), []
        for x, y, m in c_tr:
            x, y, m = x.to(dispositivo), y.to(dispositivo), m.to(dispositivo)
            opt.zero_grad()
            logit = modelo(x)["spread_probability"]
            # Solo puntuan las celdas evaluables: las que ya arden y las que
            # llevan un valor rellenado quedan fuera del gradiente.
            if args.perdida == "focal":
                perdida = perdida_focal(logit, y, m, peso_t, gamma)
            else:
                perdida = (crit(logit, y) * m).sum() / m.sum().clamp(min=1)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            perdidas.append(perdida.detach().item())
        sched.step()

        auprc, *_ = evaluar(modelo, c_va, dispositivo)
        historial.append({"epoca": ep, "perdida": float(np.mean(perdidas)),
                          "auprc_val": auprc, "lr": opt.param_groups[0]["lr"]})
        Path(args.historial).parent.mkdir(parents=True, exist_ok=True)
        Path(args.historial).write_text(json.dumps(historial, indent=2))

        if args.swa_desde and ep >= args.swa_desde:
            pesos_swa.append({k: v.detach().cpu().clone()
                              for k, v in modelo.state_dict().items()})

        marca = ""
        if auprc > mejor:
            mejor, mejor_ep, sin_mejora = auprc, ep, 0
            estado_mejor = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            marca = "  <- mejor"
        else:
            sin_mejora += 1
        print(f"   ep {ep:02d}/{args.epocas}  perdida {np.mean(perdidas):.4f}  "
              f"AUPRC val {auprc:.5f}  ({time.time()-t0:.0f}s){marca}", flush=True)
        if sin_mejora >= args.paciencia:
            print(f"   parada temprana: {args.paciencia} epocas sin mejorar")
            break

    if args.swa_desde:
        if not pesos_swa:
            raise RuntimeError(
                f"--swa-desde {args.swa_desde} pero el entrenamiento paro antes de "
                f"llegar ahi: no hay pesos que promediar."
            )
        print(f"🔁 SWA sobre {len(pesos_swa)} epocas (desde la {args.swa_desde})")
        modelo.load_state_dict(promediar_pesos(pesos_swa))
        # El decoder lleva BatchNorm2d: promediar pesos deja sus estadisticas
        # desfasadas y el modelo promediado MIDE PEOR de lo que es. Esta pasada
        # las recalcula sobre train. No es opcional.
        for modulo in modelo.modules():
            if isinstance(modulo, torch.nn.modules.batchnorm._BatchNorm):
                modulo.reset_running_stats()
                modulo.momentum = None
        modelo.train()
        with torch.no_grad():
            for x, _, _ in c_tr:
                modelo(x.to(dispositivo))
        modelo.eval()
        estado_mejor = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
    else:
        modelo.load_state_dict(estado_mejor)
    # El TTA entra AQUI y no en el bucle: es 8x por epoca, y lo que tiene que
    # coincidir con el servicio es el preprocesado que CONGELA el umbral.
    auprc_val, yv, pv, mv = evaluar(modelo, c_va, dispositivo, tta=args.tta)
    umbral, f1 = umbral_por_f1(yv, pv, mv)
    print(f"\n🏁 mejor epoca {mejor_ep} | AUPRC val {auprc_val:.5f} | "
          f"umbral {umbral:.5f} (F1 val {f1:.4f})")

    # Solo la LSTM los lleva: sin ellos el evaluador no puede reconstruir sus
    # 5 canales de entrada, y `canales` (lo que ve el modelo) coincide con la lista de datos (24 en v1).
    extra = {}
    if rasgos_frente is not None:
        extra = dict(rasgos_frente=list(RASGOS_FRENTE),
                     rasgos_media=[float(v) for v in rasgos_frente[0]],
                     rasgos_desv=[float(v) for v in rasgos_frente[1]])
    sha = guardar_checkpoint(
        args.salida, model_state_dict=estado_mejor, canales=canales_modelo, umbral=umbral,
        temporal_context=3, hidden_dims=args.hidden, radio=16,
        prevalencia_entrenamiento=pos / ev, auprc_val=auprc_val, epoca=mejor_ep,
        calibracion=None, tta=bool(args.tta), arquitectura=args.arquitectura,
        dropout=args.dropout, weight_decay=args.weight_decay,
        pos_weight_modo=args.pos_weight, pos_weight=float(peso),
        perdida=args.perdida, gamma=gamma, fraccion_train=args.fraccion_train,
        n_train=len(tr.items), canales_datos=canales,
        **extra,
    )
    print(f"💾 {args.salida}\n   sha256 {sha}")


if __name__ == "__main__":
    main()
