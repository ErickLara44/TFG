import numpy as np
import pytest

from src.data.data_ignition_improved import IgnitionDataset


def _indices(ds, n=30):
    return [{"time_index": i, "split": "train"} for i in range(3, 3 + n)]


def test_spatial_mask_is_required(synthetic_datacube):
    """Sin máscara territorial, el 54 % de los negativos caían en el mar. [F-01]"""
    with pytest.raises(ValueError, match="spatial_mask"):
        IgnitionDataset(
            synthetic_datacube,
            _indices(synthetic_datacube),
            spatial_mask=None,
        )


def test_all_samples_fall_inside_the_mask(synthetic_datacube):
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask, samples_per_epoch=0
    )

    assert len(dataset.samples) > 0
    for s in dataset.samples:
        assert mask[s["y"], s["x"]], f"muestra en ({s['y']},{s['x']}) fuera de la máscara"


def test_physics_filter_applies_to_negatives_too(synthetic_datacube):
    """Filtrar solo los positivos deja al modelo aprender la frontera del filtro. [F-02]"""
    ds = synthetic_datacube.copy(deep=True)
    mask = ds["is_spain"].values > 0.5

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask,
        samples_per_epoch=0, apply_physics_filter=True,
    )

    fwi = ds["FWI"].values
    swi = ds["SWI_001"].values
    rh = ds["RH_min"].values

    for s in dataset.samples:
        t_label = s["time_index"] + 1
        y, x = s["y"], s["x"]
        assert fwi[t_label, y, x] >= 1.0
        assert swi[t_label, y, x] <= 80.0
        assert rh[t_label, y, x] <= 90.0


def test_negatives_never_coincide_with_fire(synthetic_datacube):
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    fire = ds["is_fire_firms"].values > 0

    dataset = IgnitionDataset(ds, _indices(ds), spatial_mask=mask, samples_per_epoch=0)

    for s in dataset.samples:
        if s["label"] == 0.0:
            assert not fire[s["time_index"] + 1, s["y"], s["x"]]


def test_sampling_is_reproducible(synthetic_datacube):
    """Regenerar el dataset con las mismas entradas debe dar las mismas muestras.
    Sin esto, un default_rng(42) reintroducido dentro de un bucle pasaria inadvertido."""
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    idx = _indices(ds)

    a = IgnitionDataset(ds, idx, spatial_mask=mask, samples_per_epoch=0)
    b = IgnitionDataset(ds, idx, spatial_mask=mask, samples_per_epoch=0)

    assert len(a.samples) == len(b.samples)
    assert a.samples == b.samples


def test_months_with_same_data_draw_different_negatives(synthetic_datacube):
    """precompute_data.py crea un IgnitionDataset por mes. Con una semilla fija
    dentro de _generate_spatial_samples, cada mes repetia la misma secuencia y los
    negativos salian de 5.507 pixeles fijos, compartidos por train, val y test
    (docs/diagnostico_negativos_ignicion.md). La semilla debe depender de la fecha:
    el mismo cubo desplazado un anyo tiene que dar otros pixeles negativos."""
    ds = synthetic_datacube
    otro_anyo = ds.assign_coords(time=ds.time + np.timedelta64(365, "D"))
    mask = ds["is_spain"].values > 0.5
    # Pocos dias: con 30, los ~600 negativos cubririan casi todas las ~640 celdas
    # validas del cubo sintetico y el solape seria alto aunque el sorteo fuera libre.
    idx = _indices(ds, n=3)

    a = IgnitionDataset(ds, idx, spatial_mask=mask, samples_per_epoch=0)
    b = IgnitionDataset(otro_anyo, idx, spatial_mask=mask, samples_per_epoch=0)

    def negativos(d):
        return {(s["y"], s["x"]) for s in d.samples if s["label"] == 0.0}

    na, nb = negativos(a), negativos(b)
    assert na and nb
    compartidos = len(na & nb) / min(len(na), len(nb))
    # Al azar, ~60 negativos sobre ~640 celdas validas comparten en torno al 10 %.
    # Con la semilla fija era el 100 %.
    assert compartidos < 0.5, f"{compartidos:.0%} de pixeles negativos compartidos"


def test_realized_ratio_is_exposed(synthetic_datacube):
    """El ratio conseguido es un dato consultable, no solo un print. [R22]"""
    ds = synthetic_datacube
    mask = ds["is_spain"].values > 0.5
    dataset = IgnitionDataset(ds, _indices(ds), spatial_mask=mask,
                              samples_per_epoch=0, balance_ratio=2.0)

    assert dataset.n_positive > 0
    assert dataset.realized_ratio == pytest.approx(
        dataset.n_negative / dataset.n_positive
    )


def _clear_fire(ds):
    """Datacubo sin ningún fuego, para colocar a mano los casos del test."""
    ds = ds.copy(deep=True)
    ds["is_fire_firms"].values[:] = 0
    # Condiciones fisicas permisivas: el test mide la definicion de positivo,
    # no el filtro fisico, que ya tiene su propia prueba.
    ds["FWI"].values[:] = 50.0
    ds["SWI_001"].values[:] = 10.0
    ds["RH_min"].values[:] = 20.0
    return ds


def test_a_cell_burning_two_days_counts_as_one_positive(synthetic_datacube):
    """Positivo = arde en t+1 y NO ardía en t.

    is_fire marca presencia de fuego, no arranque. Sin esta distinción el 60 %
    de los positivos eran celdas que ya ardían el día anterior: el modelo
    aprende persistencia de un incendio activo, no riesgo de ignición. [R46]
    """
    ds = _clear_fire(synthetic_datacube)
    mask = ds["is_spain"].values > 0.5
    y, x = np.argwhere(mask)[0]

    # La misma celda arde en tres dias consecutivos: 10, 11 y 12.
    for t in (10, 11, 12):
        ds["is_fire_firms"].values[t, y, x] = 1

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask,
        samples_per_epoch=0, apply_physics_filter=True,
    )

    positivos = [s for s in dataset.samples
                 if s["label"] == 1.0 and s["y"] == y and s["x"] == x]
    dias = sorted(s["time_index"] + 1 for s in positivos)

    assert dias == [10], (
        f"solo el dia 10 es un arranque; 11 y 12 son continuaciones. Salieron: {dias}"
    )


def test_a_new_fire_after_a_gap_counts_again(synthetic_datacube):
    """Dos episodios separados en la misma celda son dos positivos. [R46]"""
    ds = _clear_fire(synthetic_datacube)
    mask = ds["is_spain"].values > 0.5
    y, x = np.argwhere(mask)[0]

    for t in (10, 11, 20):        # arde 10-11, se apaga, vuelve a arder el 20
        ds["is_fire_firms"].values[t, y, x] = 1

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask,
        samples_per_epoch=0, apply_physics_filter=True,
    )

    dias = sorted(s["time_index"] + 1 for s in dataset.samples
                  if s["label"] == 1.0 and s["y"] == y and s["x"] == x)
    assert dias == [10, 20], f"esperaba dos arranques, salieron: {dias}"


def test_negatives_still_avoid_continuation_cells(synthetic_datacube):
    """Una celda que arde no puede ser negativo aunque su fuego no sea nuevo.

    El cambio de definición afecta a los POSITIVOS. Si se hubiera propagado a
    raw_fire_coords, las continuaciones habrían quedado disponibles como
    negativos: la misma celda ardiendo, etiquetada 0. [R46]
    """
    ds = _clear_fire(synthetic_datacube)
    mask = ds["is_spain"].values > 0.5
    y, x = np.argwhere(mask)[0]
    for t in (10, 11, 12):
        ds["is_fire_firms"].values[t, y, x] = 1

    dataset = IgnitionDataset(
        ds, _indices(ds), spatial_mask=mask,
        samples_per_epoch=0, apply_physics_filter=True,
    )

    fuego = ds["is_fire_firms"].values
    for s in dataset.samples:
        if s["label"] == 0.0:
            assert fuego[s["time_index"] + 1, s["y"], s["x"]] == 0, (
                f"negativo en celda con fuego: t+1={s['time_index']+1}, "
                f"({s['y']},{s['x']})"
            )


def _celda_interior(mask, margen=4):
    """Una celda de Espanya con todo su entorno de 9x9 dentro del mapa."""
    for y, x in np.argwhere(mask):
        if margen <= y < mask.shape[0] - margen and margen <= x < mask.shape[1] - margen:
            return int(y), int(x)
    raise AssertionError("sin celda interior")


def test_el_fuego_que_avanza_desde_la_celda_vecina_no_es_ignicion(synthetic_datacube):
    """Arder en t+1 a <= 2 celdas de una que ya ardia en t es propagacion.

    Con FIRMS era el 24 % de los "fuegos nuevos" (36 % en 2022). Decidido el
    03-12: ignicion es un fuego que empieza lejos de cualquier fuego activo.
    """
    ds = _clear_fire(synthetic_datacube)
    mask = np.ones(ds["is_spain"].shape, bool)
    y, x = _celda_interior(mask)
    ds["is_fire_firms"].values[10, y, x] = 1          # fuego activo en t=10
    ds["is_fire_firms"].values[11, y, x + 2] = 1      # a 2 celdas en t+1: avanza
    ds["is_fire_firms"].values[11, y, x + 3] = 1      # a 3 celdas: otro arranque

    d = IgnitionDataset(ds, _indices(ds), spatial_mask=mask, samples_per_epoch=0)
    pos = {(s["time_index"] + 1, s["y"], s["x"]) for s in d.samples if s["label"] == 1.0}
    assert (11, y, x + 2) not in pos
    assert (11, y, x + 3) in pos
    assert (10, y, x) in pos, "el primero si arranca lejos de todo"


def test_los_negativos_tampoco_caen_junto_a_un_fuego_activo(synthetic_datacube):
    ds = _clear_fire(synthetic_datacube)
    mask = np.zeros(ds["is_spain"].shape, bool)
    y, x = _celda_interior(np.ones_like(mask))
    mask[y - 3:y + 4, x - 3:x + 4] = True               # solo un 7x7 alrededor
    ds["is_fire_firms"].values[10, y, x] = 1            # activo en t=10 (arranque)

    d = IgnitionDataset(ds, _indices(ds), spatial_mask=mask, samples_per_epoch=0,
                        balance_ratio=200.0)
    negativos_en_11 = [(s["y"], s["x"]) for s in d.samples
                       if s["label"] == 0.0 and s["time_index"] == 10]
    assert negativos_en_11, "con 200 negativos por positivo alguno cae en t=10"
    assert all(max(abs(yy - y), abs(xx - x)) > IgnitionDataset.RADIO_FUEGO_ACTIVO
               for yy, xx in negativos_en_11)
