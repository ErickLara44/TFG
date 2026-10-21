"""El contrato del checkpoint de propagacion.

Los cinco .pth heredados son OrderedDict de 50 claves con cero claves no-tensor:
no declaran ni umbral, ni canales, ni arquitectura. De ahi salen tres defectos
que la auditoria midio: `input_channels=12` fijado a mano en la API, el orden de
canales sobreviviendo solo como literal en tres ficheros, y reentrenar rompiendo
el endpoint en silencio porque el modelo nuevo tiene 24 canales y nadie lo dice.

Si falta cualquier clave obligatoria, la carga LANZA. Rellenar con un valor por
defecto plausible reconstruye el modelo equivocado sin que nada falle. [R15]
"""
import hashlib
from pathlib import Path

import torch

OBLIGATORIAS = ("model_state_dict", "canales", "umbral", "temporal_context",
                "hidden_dims", "radio")

# Obligatoria al GUARDAR, no al cargar. Todo checkpoint nuevo declara si su
# umbral se congelo promediando las ocho transformaciones diedricas o no;
# servirlo con el otro preprocesado desplaza el umbral sin avisar.
#
# Al cargar NO se exige y, sobre todo, NO se rellena: el v1 es anterior a esta
# clave y lo lee `scripts/explicar_propagacion_shap.py`, que hizo las figuras de
# la memoria. Un `tta=False` puesto de oficio seria un valor por defecto
# plausible, justo lo que este contrato cierra. La clave queda AUSENTE y quien
# pueda aplicar TTA se niega -- ver `comprobar_tta` en scripts/evaluate_spread.py.
#
# `arquitectura` (convlstm, cnn o lstm) se exige por lo mismo: sin ella el
# evaluador tendria que adivinar que clase instanciar, y un state_dict de otra
# arquitectura no carga o, peor, carga parcial. Al cargar tampoco se exige: el v1
# es anterior y el evaluador lo trata como convlstm.
OBLIGATORIAS_AL_GUARDAR = OBLIGATORIAS + ("tta", "arquitectura")


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def guardar_checkpoint(ruta, **datos) -> str:
    """Guarda el checkpoint y le anyade su propia huella. Devuelve el sha256."""
    faltan = [k for k in OBLIGATORIAS_AL_GUARDAR if k not in datos]
    if faltan:
        raise ValueError(f"no se puede guardar un checkpoint sin {faltan}")

    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    datos = dict(datos)
    datos["n_channels"] = len(datos["canales"])
    torch.save(datos, ruta)

    # La huella se calcula sobre el fichero ya escrito y se guarda aparte: dentro
    # del .pth cambiaria el propio fichero que describe.
    sha = _sha256(ruta)
    datos["sha256"] = sha
    torch.save(datos, ruta)
    return sha


def cargar_checkpoint(ruta):
    """Lee el checkpoint comprobando que declara lo que hace falta para servirlo."""
    ck = torch.load(ruta, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise RuntimeError(
            f"{ruta} es un {type(ck).__name__} pelado, no un checkpoint con "
            f"contrato. Los .pth heredados de propagacion son asi: servirlos "
            f"exige inventarse el umbral y el numero de canales."
        )

    faltan = [k for k in OBLIGATORIAS if k not in ck]
    if faltan:
        raise RuntimeError(
            f"{ruta} no trae {faltan}. Reconstruir el modelo exigiria un valor "
            f"por defecto plausible, que es justo el defecto que este contrato "
            f"cierra."
        )

    n = len(ck["canales"])
    if ck.get("n_channels", n) != n:
        raise RuntimeError(
            f"{ruta} declara n_channels={ck['n_channels']} y una lista de "
            f"{n} canales. Dos fuentes de verdad para el mismo numero se "
            f"desincronizan; manda la lista."
        )
    ck["n_channels"] = n
    return ck
