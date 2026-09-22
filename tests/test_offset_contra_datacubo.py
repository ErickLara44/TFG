"""El offset recalculado debe coincidir con el contenido real del parche.

`offset_en_parche` reconstruye desde `cy`/`cx` donde cae el pixel etiquetado.
Si esa reconstruccion no coincide con como se recorto el parche, la cabeza
centrada mira al sitio equivocado y NADA falla ruidosamente: el modelo
simplemente aprende peor. Este test compara el canal de elevacion del parche
guardado contra la ventana del datacubo.

Se compara elevacion porque es estatica: no depende del indice temporal, asi
que un desajuste solo puede venir de la ventana espacial.

Una ventana plana o toda NaN haria que la comparacion pasara con cualquier
offset, incluso uno equivocado: el test tambien exige que la ventana
esperada tenga varianza antes de fiarse de que coincide con el parche.
"""
import glob

import numpy as np
import pytest
import torch
import xarray as xr

from src import config
from src.data.data_ignition_improved import ventana_del_parche
from src.features import IGNITION_CHANNELS

PATCHES = config.PROCESSED_DIR / "patches_temporal_strict_FULL" / "train"


@pytest.mark.datacube
def test_la_ventana_reconstruida_coincide_con_el_parche():
    ficheros = sorted(glob.glob(str(PATCHES / "patch_*.pt")))
    if not ficheros:
        pytest.skip(f"no hay parches en {PATCHES}")

    ds = xr.open_dataset(config.DATACUBE_PATH)
    alto, ancho = ds.sizes["y"], ds.sizes["x"]
    canal = IGNITION_CHANNELS.index("elevation_mean")

    revisados = 0
    for f in [ficheros[i] for i in np.linspace(0, len(ficheros) - 1, 25).astype(int)]:
        d = torch.load(f, weights_only=False)
        ys = ventana_del_parche(int(d["cy"]), alto)
        xs = ventana_del_parche(int(d["cx"]), ancho)

        esperado = ds["elevation_mean"].isel(
            y=slice(ys, ys + 64), x=slice(xs, xs + 64)).values.astype(np.float32)
        obtenido = d["x"][0, canal].numpy()

        # RULING R13: una ventana constante o toda NaN compararia igual con
        # CUALQUIER offset, asi que el gate no verificaria nada. Antes de
        # fiarnos del allclose, exigimos que hubiera algo que pudiera no
        # coincidir.
        assert np.nanstd(esperado) > 0.0, (
            f"{f}: la ventana del datacubo es constante o todo NaN, asi que la "
            f"comparacion pasaria con cualquier offset. Este parche no sirve "
            f"para verificar nada."
        )

        assert np.allclose(np.nan_to_num(obtenido), np.nan_to_num(esperado), atol=1e-3), (
            f"{f}: la ventana reconstruida (y={ys}, x={xs}) no coincide con el "
            f"parche guardado. La cabeza centrada miraria al sitio equivocado."
        )
        revisados += 1

    ds.close()
    assert revisados == 25
