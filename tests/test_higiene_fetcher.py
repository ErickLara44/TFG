"""El fetcher no puede tapar NaN despues de normalizar.

Defecto que fija este test: `get_ignition_tensor` dedica quince lineas a
explicar por que los NaN se rellenan POR CANAL y en unidades CRUDAS, ANTES de
normalizar (contrato F-07)... y luego termina con
`np.nan_to_num(raw[np.newaxis, ...], nan=0.0)` sobre el tensor YA NORMALIZADO,
que es exactamente lo que el comentario dice que esta mal. Si el relleno por
canal se deja algo, ese `nan_to_num` lo tapa y nadie se entera.

Las Global Constraints del proyecto prohiben el valor por defecto plausible.
"""
from pathlib import Path

FUENTE = Path(__file__).resolve().parents[1] / "src" / "api" / "data_fetcher.py"


def test_no_hay_nan_to_num_sobre_el_tensor_normalizado():
    texto = FUENTE.read_text()
    assert "nan_to_num" not in texto, (
        "nan_to_num sobre el tensor normalizado convierte un hueco en la media "
        "del canal y lo hace en silencio. El relleno va antes de normalizar."
    )


def test_usa_la_rejilla_unica():
    texto = FUENTE.read_text()
    assert "from src.grid import" in texto, (
        "data_fetcher debe usar src.grid, no su propio argmin"
    )
