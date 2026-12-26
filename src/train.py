"""Entrenador unico de la ConvLSTM de ignicion.

Sustituye a `train_robust_ignition_model` (que vivia en src/models/ignition.py)
y a scripts/train_ignition.py. Habia tres entrenadores divergentes en scheduler,
metricas y criterio de guardado.

Separa tres decisiones que estaban fundidas en una:

  elegir el modelo   -> AUPRC en validacion, que no depende de ningun umbral
  elegir el umbral   -> UNA vez, en validacion, sobre el modelo ya elegido
  reportar           -> en test, LEYENDO ese umbral (ver scripts/evaluate_ignition.py)

Antes, el umbral se reajustaba sobre validacion en cada epoca y el modelo se
elegia por el F1 resultante. Eso enmascaro un sobreajuste evidente: la val_loss
minima estaba en la epoca 3 y el checkpoint guardado fue el de la epoca 20, un
46% peor, con el F1 plano porque el umbral se movia para sostenerlo.
"""
import argparse
import functools
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src import config
from src.data.data_ignition_improved import (DEFAULT_STATS_PATH,
                                             PrecomputedIgnitionDataset,
                                             build_channel_stats_arrays,
                                             contrato_actual,
                                             contrato_de_parches,
                                             semilla_de_worker)
from src.data.series_ignicion import SeriesCentrales
from src.features import (IGNITION_CHANNELS, IGNITION_FEATURES,
                          N_IGNITION_CHANNELS)
from src.models.ignition import (ARQUITECTURAS_IGNICION,
                                 construir_modelo_ignicion)

FICHERO_EXCLUSIONES = "parches_ilegibles.json"
SEMILLA = 42


def sembrar(semilla: int = SEMILLA) -> None:
    """Semilla global. Sin esto el entrenamiento no es reproducible, que para
    un TFG es un problema de defensa, no de ingenieria."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def reiniciar_rng_del_worker(worker_id, semilla: int = SEMILLA):
    """Reasigna el RNG del dataset DENTRO del worker, sin condiciones.

    El guardia perezoso de PrecomputedIgnitionDataset no basta: `main()` toca el
    dataset de train antes de arrancar los workers (la sonda x0 y el muestreo de
    pos_weight), asi que `self._rng` ya esta materializado cuando el worker nace y
    hereda el flujo del padre. Medido: los cuatro workers emitian la MISMA
    secuencia de augmentaciones. Reasignar aqui es incondicional y no depende de
    en que orden el padre haya tocado nada.

    `semilla` llega desde --semilla: sin ella, dos corridas con semillas
    distintas compartirian las augmentaciones de los workers y la desviacion
    entre semillas subestimaria la varianza real.
    """
    info = torch.utils.data.get_worker_info()
    info.dataset._rng = np.random.default_rng(semilla_de_worker(semilla))


def elegir_umbral(y_true, probs):
    """Umbral que maximiza F1, y su F1. En unidades de probabilidad.

    `thresholds` sale de `precision_recall_curve` con longitud n-1 respecto a
    `precision`/`recall`: el punto final de la curva es (precision=1, recall=0)
    y no tiene umbral asociado. El array de F1 se recorta a n-1 para que el
    argmax quede alineado con `thresholds`, no con `precision`/`recall`.

    Con datos reales esa alineacion nunca llega a evitar un IndexError: el
    punto final siempre tiene F1=0, y el primer umbral real siempre tiene
    F1>0 en cuanto hay algun positivo (recall=1, precision=prevalencia>0), asi
    que el argmax jamas cae en el ultimo indice. El recorte es defensivo
    contra un cambio futuro en el contrato de longitudes de sklearn (ver
    test_precision_recall_curve_devuelve_un_umbral_menos), no contra una
    entrada que se pueda construir hoy.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    f1 = f1[:-1]
    if len(f1) == 0:
        return 0.5, 0.0
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])


def ruta_checkpoint(arquitectura: str, etiqueta: str, base: Path | None = None) -> Path:
    """Ruta del checkpoint. La arquitectura va en el nombre para que la CNN y la
    LSTM no pisen el de la ConvLSTM entregada. `base` deja escribir en el disco
    externo (--modelos-dir): el disco interno no aguanta las corridas."""
    return (base or config.MODELS_DIR) / f"ignition_{arquitectura}_v2{etiqueta}.pth"


def ruta_metricas(arquitectura: str, etiqueta: str) -> Path:
    """La ConvLSTM conserva su nombre historico (`ignition_metrics_v2*.json`) porque
    lo leen scripts y memoria; las demas llevan la arquitectura en el nombre."""
    if arquitectura == "convlstm":
        return config.OUTPUTS_DIR / f"ignition_metrics_v2{etiqueta}.json"
    return config.OUTPUTS_DIR / f"ignition_metrics_{arquitectura}{etiqueta}.json"


def parar_por_paciencia(auprcs: list[float], paciencia: int | None) -> bool:
    """True si las `paciencia` ultimas epocas no superan el maximo de las anteriores.

    Se decide sobre el AUPRC de validacion, el mismo criterio que elige el
    modelo, para no parar por una senyal distinta de la que se guarda. Con
    menos de `paciencia + 1` epocas no hay "anteriores" con que comparar.
    """
    if paciencia is None or len(auprcs) < paciencia + 1:
        return False
    return max(auprcs[-paciencia:]) <= max(auprcs[:-paciencia])


def comprobar_parcial(parcial: dict, arquitectura: str) -> None:
    """Un parcial de otra arquitectura no se cierra: cargaria pesos que no casan.
    Un parcial sin la clave es anterior a las ablaciones, o sea una ConvLSTM."""
    declarada = parcial.get("arquitectura", "convlstm")
    if declarada != arquitectura:
        raise SystemExit(
            f"El parcial es de la arquitectura '{declarada}' y se pide "
            f"'{arquitectura}'. Cierralo con --arquitectura {declarada}."
        )


def guardar_checkpoint(path, model, umbral, auprc, epoch, cuantiles, contrato=None):
    """El checkpoint lleva su propia arquitectura.

    La API construia el modelo con un numero de canales hardcodeado (18) que no
    tenia por que coincidir con el del checkpoint ni con el del registro (37).
    Guardandolo aqui, el consumidor no tiene que adivinarlo.
    """
    torch.save({
        "model_state_dict": model.state_dict(),
        "umbral": float(umbral),
        "auprc": float(auprc),
        "epoch": int(epoch),
        "cuantiles": {k: float(v) for k, v in cuantiles.items()},
        "n_channels": int(model.num_input_channels),
        "temporal_context": int(model.temporal_context),
        "hidden_dims": list(model.hidden_dims),
        "canales": list(IGNITION_CHANNELS),
        "arquitectura": model.arquitectura,
        # Con que relleno de huecos y que inventario CLC se generaron los
        # parches: la API sigue los dos. Salen de los propios parches
        # (contrato_de_parches), no del codigo de hoy: entrenar sobre FULL con
        # el codigo nuevo no debe declarar una politica que esos parches no
        # tienen.
        **(contrato or contrato_actual()),
    }, path)


def cargar_checkpoint(path, device):
    """Lee un checkpoint del contrato de `guardar_checkpoint`. Lector unico.

    Vive aqui, junto al escritor, a proposito: cuando el lector y el escritor
    del formato estan en ficheros distintos divergen, y la divergencia no falla
    -- construye un modelo con la arquitectura equivocada y carga pesos que
    encajan por casualidad. Todo lo que consuma un checkpoint de ignicion
    (evaluacion, exportacion, API) importa esta funcion.

    Devuelve (model, checkpoint). No hay defectos plausibles: una clave que
    falta es un checkpoint viejo y se dice, no se adivina.
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    for clave in ("model_state_dict", "umbral", "n_channels",
                  "temporal_context", "hidden_dims"):
        if clave not in ck:
            raise SystemExit(
                f"{path} no trae la clave '{clave}'. Es un checkpoint anterior "
                f"al contrato de src/train.py: reentrena con el entrenador actual."
            )
    if ck["n_channels"] != N_IGNITION_CHANNELS:
        raise SystemExit(
            f"El checkpoint declara {ck['n_channels']} canales y el registro "
            f"{N_IGNITION_CHANNELS}. No son el mismo modelo."
        )
    # Sin la clave el checkpoint es anterior a las ablaciones: una ConvLSTM.
    arquitectura = ck.get("arquitectura", "convlstm")
    model = construir_modelo_ignicion(
        arquitectura, ck["n_channels"], ck["temporal_context"], ck["hidden_dims"])
    try:
        model.load_state_dict(ck["model_state_dict"])
    except RuntimeError as e:
        raise SystemExit(
            f"{path} declara la arquitectura '{arquitectura}' pero sus pesos no "
            f"casan con ella (fichero renombrado o parcial de otra corrida):\n{e}"
        )
    model.to(device).eval()
    return model, ck


def indices_existentes(split_dir, verbose=True):
    """Numeros de los parches utilizables. Ni supuestos, ni danyados.

    La generacion deja huecos en la numeracion, asi que no se puede asumir
    `range(len(ficheros))`. Y el disco externo pierde bloques: los parches ya
    conocidos como ilegibles se leen de la lista que escribe
    scripts/verify_patches.py y se descartan explicitamente, informando del
    recuento. [R57, R58]
    """
    excl = set()
    f_excl = split_dir.parent / FICHERO_EXCLUSIONES
    if f_excl.exists():
        excl = set(json.loads(f_excl.read_text()).get(split_dir.name, []))

    idx, ilegibles = [], 0
    for f in split_dir.glob("patch_*.pt"):
        try:
            n = int(f.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if n in excl:
            ilegibles += 1
            continue
        try:
            f.stat()
        except OSError:
            ilegibles += 1
            continue
        idx.append(n)

    if ilegibles and verbose:
        print(f"   ⚠️  {split_dir.name}: {ilegibles} parches ilegibles descartados")
    return sorted(idx)


def validar_series(arquitectura: str, ruta_npz: str | None) -> None:
    """Rechaza un uso de --series que daria un entrenamiento sin sentido.

    La cache solo trae el pixel central: una CNN o una ConvLSTM entrenadas con
    ella verian parches de 1x1 y no fallarian, solo serian otro modelo. Y una
    cache con otro registro de canales alimentaria al modelo columnas que no son
    las que declara su checkpoint. Se comprueba antes de cargar datos.
    """
    if ruta_npz is None:
        return
    if arquitectura != "lstm":
        raise SystemExit(
            f"--series solo vale con --arquitectura lstm (se pidio '{arquitectura}'): "
            f"la cache guarda solo el pixel central."
        )
    if not Path(ruta_npz).exists():
        raise SystemExit(f"No existe la cache {ruta_npz}. "
                         f"Generala con scripts/extraer_series_ignicion.py")
    with np.load(ruta_npz) as f:
        canales = [str(c) for c in f["canales"]]
    if canales != list(IGNITION_CHANNELS):
        raise SystemExit(
            f"Los canales de {ruta_npz} ({len(canales)}) no son los del registro "
            f"actual ({len(IGNITION_CHANNELS)}). Regenera la cache."
        )


def cargar_stats():
    """Estadisticas por canal. Falla si faltan, en vez de seguir sin normalizar."""
    if not DEFAULT_STATS_PATH.exists():
        raise SystemExit(
            f"No estan las estadisticas en {DEFAULT_STATS_PATH}.\n"
            f"Generalas con: python scripts/compute_ignition_stats.py"
        )
    with open(DEFAULT_STATS_PATH) as f:
        stats = json.load(f)
    faltan = sorted(set(IGNITION_CHANNELS) - set(stats))
    if faltan:
        raise SystemExit(
            f"Las estadisticas no cubren {len(faltan)} canales: {faltan[:5]}...\n"
            f"Recalculalas: python scripts/compute_ignition_stats.py"
        )
    return stats


HIDDEN_POR_DEFECTO = [64, 128]


def leer_hidden(texto: str | None) -> list[int]:
    """`--hidden 32,64` -> [32, 64]. Sin el flag, la configuracion entregada."""
    if texto is None:
        return list(HIDDEN_POR_DEFECTO)
    try:
        dims = [int(t) for t in texto.split(",") if t.strip()]
    except ValueError:
        raise SystemExit(f"--hidden espera enteros separados por comas, no {texto!r}")
    if not dims or min(dims) < 1:
        raise SystemExit(f"--hidden espera enteros positivos, no {texto!r}")
    return dims


def construir_scheduler(optimizer, epocas: int, pasos_por_epoca: int,
                        calentamiento: float = 0):
    """Devuelve (scheduler, por_paso).

    Sin calentamiento es el coseno por epoca de siempre, para que las corridas ya
    entregadas se reproduzcan. Con calentamiento se pasa a un horario por paso:
    sube linealmente desde el 10 % del lr durante `calentamiento` epocas y despues
    baja en coseno hasta cero al final de la ultima.
    """
    if not calentamiento:
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epocas), False
    total = max(1, epocas * pasos_por_epoca)
    calor = max(1, int(round(calentamiento * pasos_por_epoca)))

    def factor(paso):
        if paso < calor:
            return 0.1 + 0.9 * paso / calor
        resto = (paso - calor) / max(1, total - calor)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, resto)))

    return optim.lr_scheduler.LambdaLR(optimizer, factor), True


def precision_mixta(device, activa):
    """Contexto de precision mixta. En CUDA, float16 (la T4 no tiene bfloat16)."""
    return torch.autocast(device.type, enabled=activa,
                          dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)


def entrenar_una_epoca(model, loader, criterion, optimizer, device, T,
                       scheduler_por_paso=None, escalador=None):
    """`escalador` es un torch.amp.GradScaler: con el, precision mixta."""
    model.train()
    total, n_batches = 0.0, 0
    pbar = tqdm(loader, desc="Train")
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        if T is not None:
            x = x[:, -T:]
        if torch.isnan(x).any() or torch.isnan(y).any():
            raise RuntimeError(
                "NaN en el batch. El relleno por canal deberia haberlos quitado "
                "antes de normalizar: saltarlos en silencio dejaria el tamanyo "
                "efectivo del dataset sin conocer."
            )
        optimizer.zero_grad()
        with precision_mixta(device, escalador is not None):
            loss = criterion(model(x)["ignition"], y.squeeze(1))
        if escalador is None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        else:
            escalador.scale(loss).backward()
            escalador.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            escalador.step(optimizer)
            escalador.update()
        if scheduler_por_paso is not None:
            scheduler_por_paso.step()
        total += loss.item()
        n_batches += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total / max(1, n_batches)


def validar(model, loader, criterion, device, T, amp=False):
    """Devuelve (loss, auprc, y_true, probs). NO elige umbral: ese es el punto."""
    model.eval()
    total, n_batches = 0.0, 0
    ys, ps = [], []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Val"):
            x, y = x.to(device), y.to(device)
            if T is not None:
                x = x[:, -T:]
            with precision_mixta(device, amp):
                logits = model(x)["ignition"]
            logits = logits.float()
            total += criterion(logits, y.squeeze(1)).item()
            n_batches += 1
            ys.append(y.squeeze(1).cpu().numpy())
            ps.append(torch.sigmoid(logits).cpu().numpy())
    y_true = np.concatenate(ys)
    probs = np.concatenate(ps)
    return total / max(1, n_batches), float(average_precision_score(y_true, probs)), y_true, probs


def finalizar(model, estado, epoca, historial, val_loader, criterion, device,
              T, save_path, ruta_parcial, etiqueta="", extra=None, contrato=None):
    """Cierra una corrida: elige el umbral UNA vez y escribe el checkpoint.

    Vive aparte de `main` porque hay dos caminos que deben terminar EXACTAMENTE
    igual: la corrida que acaba su bucle, y una corrida interrumpida que se
    cierra despues desde su fichero parcial (--finalizar-desde). Si cada camino
    eligiera el umbral por su cuenta serian dos implementaciones divergentes del
    mismo criterio, que es el defecto que este proyecto lleva corrigiendo desde
    los tres entrenadores originales. [R32]
    """
    model.load_state_dict(estado)
    _, auprc_final, y_true, probs = validar(model, val_loader, criterion, device, T)
    umbral, f1 = elegir_umbral(y_true, probs)
    # Claves explicitas: `str(0.90)` da "0.9", que es justo el tipo de
    # ambiguedad que rompe al consumidor (src/api/inference.py).
    cuantiles = {"q90": float(np.quantile(probs, 0.90)),
                 "q99": float(np.quantile(probs, 0.99))}
    print(f"\n🎯 Epoca {epoca + 1} | AUPRC {auprc_final:.4f} | "
          f"umbral {umbral:.4f} (F1 val {f1:.4f})")

    guardar_checkpoint(save_path, model, umbral, auprc_final, epoca, cuantiles, contrato)
    print(f"💾 {save_path}")
    if ruta_parcial is not None:
        ruta_parcial.unlink(missing_ok=True)   # ya esta el definitivo
    salida = {"historial": historial, "umbral": umbral, "auprc": auprc_final,
              "f1_val": f1, "epoca_elegida": epoca}
    if extra:
        salida.update(extra)
    with open(ruta_metricas(model.arquitectura, etiqueta), "w") as f:
        json.dump(salida, f, indent=2)
    return umbral, auprc_final, f1


def main():
    ap = argparse.ArgumentParser(description="Entrena el modelo de ignición.")
    ap.add_argument("--patches",
                    default=str(config.PROCESSED_DIR / "patches_temporal_strict_FULL"))
    ap.add_argument("--temporal-context", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--etiqueta", default="")
    ap.add_argument("--finalizar-desde", default=None,
                    help="Cierra una corrida interrumpida desde su _parcial.pth: "
                         "elige el umbral y escribe el checkpoint, sin entrenar.")
    ap.add_argument("--historial", default=None,
                    help="JSON con el historial real de la corrida interrumpida "
                         "(el parcial solo guarda hasta su propia epoca).")
    ap.add_argument("--arquitectura", choices=ARQUITECTURAS_IGNICION,
                    default="convlstm")
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    ap.add_argument("--paciencia", type=int, default=None,
                    help="Para si las ultimas N epocas no superan el mejor AUPRC "
                         "anterior. Sin ella se entrenan todas las epocas.")
    ap.add_argument("--modelos-dir", default=None,
                    help="Donde escribir el checkpoint (por defecto config.MODELS_DIR).")
    ap.add_argument("--sobrescribir", action="store_true",
                    help="Permite escribir sobre un checkpoint que ya existe.")
    ap.add_argument("--series", default=None,
                    help="Cache de series centrales (extraer_series_ignicion.py). "
                         "Solo con --arquitectura lstm.")
    ap.add_argument("--lr", type=float, default=None,
                    help="Learning rate (por defecto config.TRAINING_CONFIG).")
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--hidden", default=None,
                    help="Capas ocultas, p. ej. 32,64 (por defecto 64,128).")
    ap.add_argument("--calentamiento", type=float, default=0,
                    help="Epocas de calentamiento lineal del lr; activa el horario "
                         "por paso. 0 = coseno por epoca, como hasta ahora.")
    ap.add_argument("--aumento-centrado", action="store_true",
                    help="Flip y rotacion que conservan el pixel etiquetado en "
                         "(32,32). Ver augment_patch.")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--amp", action="store_true",
                    help="Precision mixta. Solo con CUDA. El umbral y el AUPRC finales "
                         "se calculan siempre en precision completa.")
    args = ap.parse_args()
    hidden = leer_hidden(args.hidden)
    lr = args.lr or config.TRAINING_CONFIG["learning_rate"]
    wd = (args.weight_decay if args.weight_decay is not None
          else config.TRAINING_CONFIG["weight_decay"])

    # Primero de todo, antes de tocar parches ni disco: `models/` no esta en git
    # y una corrida sin --etiqueta apunta al checkpoint entregado.
    save_path = ruta_checkpoint(args.arquitectura, args.etiqueta,
                                base=Path(args.modelos_dir) if args.modelos_dir else None)
    if save_path.exists() and not args.sobrescribir:
        raise SystemExit(
            f"{save_path} ya existe. Usa --sobrescribir para pisarlo o --etiqueta "
            f"para otro nombre."
        )

    validar_series(args.arquitectura, args.series)

    sembrar(args.semilla)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    if args.amp and DEVICE.type != "cuda":
        raise SystemExit("--amp solo funciona con una GPU de NVIDIA.")
    escalador = torch.amp.GradScaler("cuda") if args.amp else None
    print(f"🚀 Device: {DEVICE}")

    PATCHES_DIR = Path(args.patches)
    if not args.series and not PATCHES_DIR.exists():
        raise SystemExit(f"No se encontraron parches en {PATCHES_DIR}")
    # Lo que el checkpoint declara de relleno e inventario CLC sale de los
    # parches. Las series centrales (LSTM) se extraen de los parches v3 con el
    # codigo de hoy, asi que llevan el contrato actual.
    contrato = contrato_actual() if args.series else contrato_de_parches(PATCHES_DIR)
    print(f"📜 Contrato de los parches: {contrato}")

    stats = build_channel_stats_arrays(IGNITION_FEATURES, cargar_stats())

    datasets = {}
    for split in ("train", "val"):
        if args.series:
            datasets[split] = SeriesCentrales(args.series, split, stats,
                                              augment=(split == "train"))
            print(f"   {split}: {len(datasets[split]):,} series (cache)")
            continue
        split_dir = PATCHES_DIR / split
        if not split_dir.is_dir():
            raise SystemExit(f"Falta {split_dir}: no se puede entrenar sin {split}")
        idx = indices_existentes(split_dir)
        if not idx:
            raise SystemExit(f"No hay parches utilizables en {split_dir}")
        datasets[split] = PrecomputedIgnitionDataset(
            patches_dir=split_dir, indices=idx, mode="convlstm",
            stats=stats, augment=(split == "train"),
            aumento_centrado=args.aumento_centrado,
        )
        print(f"   {split}: {len(idx):,} muestras")

    bs = args.batch_size or config.TRAINING_CONFIG["batch_size"]
    nw = args.workers if args.workers is not None else config.TRAINING_CONFIG["num_workers"]

    # drop_last: BatchNorm1d lanza si el ultimo batch trae una sola muestra.
    # worker_init_fn=reiniciar_rng_del_worker: el guardia perezoso del dataset
    # no basta porque el padre ya toco datasets["train"] (sonda x0, pos_weight)
    # antes de que exista ningun worker. Solo en train: val no augmenta.
    train_loader = DataLoader(datasets["train"], batch_size=bs, shuffle=True,
                              num_workers=nw, persistent_workers=nw > 0,
                              pin_memory=config.TRAINING_CONFIG["pin_memory"],
                              drop_last=True,
                              worker_init_fn=functools.partial(
                                  reiniciar_rng_del_worker, semilla=args.semilla))
    val_loader = DataLoader(datasets["val"], batch_size=bs, shuffle=False,
                            num_workers=nw, persistent_workers=nw > 0,
                            pin_memory=config.TRAINING_CONFIG["pin_memory"])

    x0, _ = datasets["train"][0]
    c_real, t_real = x0.shape[1], x0.shape[0]
    if c_real != N_IGNITION_CHANNELS:
        raise SystemExit(
            f"El parche trae {c_real} canales y el registro declara "
            f"{N_IGNITION_CHANNELS}. Los parches son de otra version: regenera."
        )
    T = args.temporal_context or t_real
    if T > t_real:
        raise SystemExit(f"Se piden {T} dias y el parche trae {t_real}.")

    model = construir_modelo_ignicion(args.arquitectura, c_real, T,
                                      hidden, dropout=args.dropout).to(DEVICE)

    if args.series:
        # La cache ya tiene todas las etiquetas en memoria: se mide sobre el
        # split de train completo, sin el muestreo.
        ys = datasets["train"].etiquetas()
    else:
        # Leer la etiqueta obliga a cargar el parche entero: `torch.load` lee el
        # fichero completo, no hay forma de sacar solo el escalar sin un indice de
        # etiquetas aparte, y construir ese indice es trabajo que esta tarea no
        # pide. 2000 muestras miden un ratio ~2:1 con precision de sobra, y pagar
        # ese coste de disco una vez al arrancar es mejor que ponderar mal la
        # perdida durante todo el entrenamiento.
        ys = []
        for i in np.linspace(0, len(datasets["train"]) - 1,
                             min(2000, len(datasets["train"]))).astype(int):
            ys.append(float(datasets["train"][int(i)][1]))
        ys = np.array(ys)
    n_pos = max(1, int(ys.sum()))
    pos_weight = float((len(ys) - n_pos) / n_pos)
    print(f"⚖️  neg/pos medido: {pos_weight:.2f}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    epochs = args.epochs or config.TRAINING_CONFIG["epochs"]
    # UN solo scheduler. CosineAnnealingWarmRestarts recalculaba el lr desde
    # base_lrs y borraba cada reduccion de ReduceLROnPlateau: el lr volvia a
    # 1,0e-03 en las epocas 10 y 30. El plateau era decorativo.
    scheduler, por_paso = construir_scheduler(optimizer, epochs, len(train_loader),
                                              args.calentamiento)
    hiper = {"lr": lr, "weight_decay": wd, "hidden": hidden, "batch_size": bs,
             "calentamiento": args.calentamiento, "dropout": args.dropout, "amp": args.amp,
             "aumento_centrado": args.aumento_centrado, "semilla": args.semilla}
    print(f"⚙️  {hiper}")
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=DEVICE))

    mejor_auprc, mejor_estado, mejor_epoca = -1.0, None, -1
    historial = {"train_loss": [], "val_loss": [], "auprc": [], "lr": []}
    # El mejor estado vivia SOLO en RAM y el .pth no se escribia hasta salir del
    # bucle: un fallo en la epoca 14 de 15 tiraba 25 h de computo sin dejar nada
    # en disco. Se persiste cada vez que el AUPRC mejora. No altera el protocolo:
    # el fichero final se sigue escribiendo al terminar, con el umbral elegido
    # una sola vez sobre el mejor estado. [R31]
    ruta_parcial = save_path.with_name(save_path.stem + "_parcial.pth")

    if args.finalizar_desde:
        # Una corrida que murio a mitad (aqui: el disco externo se desconecto en
        # la epoca 7) deja su mejor estado en el parcial, pero sin umbral: el
        # umbral se elige al final y ese final no llego. Se cierra por el MISMO
        # camino que una corrida completa, para que el criterio no diverja.
        parcial = torch.load(args.finalizar_desde, map_location="cpu",
                             weights_only=False)
        comprobar_parcial(parcial, args.arquitectura)
        historial = parcial["historial"]
        if args.historial:
            historial = json.loads(Path(args.historial).read_text())
        n_ep = len(historial.get("auprc", []))
        extra = {"interrumpida": True,
                 "epocas_completadas": n_ep,
                 "epocas_previstas": epochs,
                 "parcial_de_origen": str(args.finalizar_desde)}
        print(f"🔁 Cerrando desde {args.finalizar_desde}: epoca "
              f"{parcial['epoch'] + 1}, AUPRC {parcial['auprc']:.4f}, "
              f"{n_ep} epocas completadas de {epochs} previstas")
        finalizar(model, parcial["model_state_dict"], parcial["epoch"],
                  historial, val_loader, criterion, DEVICE, T, save_path,
                  None, args.etiqueta, extra, contrato)
        return

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        tr = entrenar_una_epoca(model, train_loader, criterion, optimizer, DEVICE, T,
                                scheduler_por_paso=scheduler if por_paso else None,
                                escalador=escalador)
        vl, auprc, y_true, probs = validar(model, val_loader, criterion, DEVICE, T,
                                           amp=args.amp)
        if not por_paso:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        print(f"   train {tr:.4f} | val {vl:.4f} | AUPRC {auprc:.4f} | lr {lr:.2e}")

        historial["train_loss"].append(tr)
        historial["val_loss"].append(vl)
        historial["auprc"].append(auprc)
        historial["lr"].append(lr)

        # Seleccion por AUPRC: no depende de ningun umbral, asi que no se puede
        # sostener moviendo el punto de corte.
        if auprc > mejor_auprc:
            mejor_auprc, mejor_epoca = auprc, epoch
            mejor_estado = {k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()}
            print(f"   💾 mejor AUPRC hasta ahora (epoca {epoch + 1})")
            torch.save({"model_state_dict": mejor_estado, "auprc": mejor_auprc,
                        "epoch": mejor_epoca, "historial": historial,
                        "arquitectura": model.arquitectura},
                       ruta_parcial)

        if parar_por_paciencia(historial["auprc"], args.paciencia):
            print(f"   ⏹️  {args.paciencia} epocas sin mejorar el AUPRC "
                  f"({mejor_auprc:.4f} en la epoca {mejor_epoca + 1}): se para")
            break

    if mejor_estado is None:
        raise SystemExit("Ninguna epoca produjo un modelo: revisa los datos.")

    finalizar(model, mejor_estado, mejor_epoca, historial, val_loader,
              criterion, DEVICE, T, save_path, ruta_parcial, args.etiqueta,
              {"hiperparametros": hiper}, contrato)


if __name__ == "__main__":
    main()
