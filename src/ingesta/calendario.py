"""is_holiday, replicando el notebook 3.1 del autor del datacubo.

El mapa de codigos sale de ese mismo notebook. is_holiday incluye los fines de
semana a proposito: asi esta en el cubo, y cambiarlo aqui haria que el canal no
coincidiera con el de 2007-2024.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CODIGO_A_SUBDIV: dict[int, str] = {
    1: "AN", 2: "AR", 3: "AS", 4: "IB", 5: "CN", 6: "CB", 7: "CL", 8: "CM",
    9: "CT", 10: "VC", 11: "EX", 12: "GA", 13: "MD", 14: "MC", 15: "NC",
    16: "PV", 17: "RI", 18: "CE", 19: "ML",
}


def construir_is_holiday(dias, comunidades: np.ndarray) -> np.ndarray:
    """(len(dias), alto, ancho) en uint8: 1 si ese dia es festivo en esa celda."""
    import holidays

    dias = pd.DatetimeIndex(dias)
    salida = np.zeros((len(dias), *comunidades.shape), dtype=np.uint8)

    # 1. Fines de semana, en toda la rejilla.
    for i, dia in enumerate(dias):
        if dia.weekday() >= 5:
            salida[i, :, :] = 1

    # 2. Festivos por comunidad, solo en sus celdas.
    anyos = sorted({int(d.year) for d in dias})
    indice_por_fecha = {d.date(): i for i, d in enumerate(dias)}
    for codigo, subdiv in CODIGO_A_SUBDIV.items():
        mascara = comunidades == codigo
        if not mascara.any():
            continue
        for fecha in holidays.Spain(years=anyos, subdiv=subdiv).keys():
            i = indice_por_fecha.get(fecha)
            if i is not None:
                salida[i][mascara] = 1
    return salida
