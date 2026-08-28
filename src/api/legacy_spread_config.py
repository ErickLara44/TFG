"""Constantes del modelo de propagación heredado (ConvLSTM de 12 canales).

`get_spread_tensor` en `data_fetcher.py` construye el tensor para
`best_convlstm_v4_spread.pth`, un checkpoint entrenado con un conjunto de
canales sintético propio (`hydric_stress`, `solar_risk`, `fire_state`...) que
no tiene equivalente exacto en `src.features.REGISTRY` -- son 23 variables
físicas distintas, ninguna de ellas estas construcciones ad-hoc.

Task 10 reescribe el fetcher de ignición sobre el registro (F-07) pero deja
el camino de propagación intacto: migrarlo (reentrenar sobre
`SPREAD_FEATURES`, `SPREAD_CHANNELS`) requiere un nuevo checkpoint, igual
que la Task 14 hace para ignición con `IGNITION_NUM_CHANNELS` en
`inference.py`. A diferencia de esa, en
`docs/superpowers/plans/2026-08-26-correccion-iberfire.md` (Tasks 0-19,
verificado en el seguimiento de la Task 10) NO hay todavía una tarea
numerada que cubra esto -- si se planifica una, su número va aquí y este
módulo se retira junto con `get_spread_tensor`'s uso de estas constantes.

Hasta entonces, estas dos constantes viven aisladas en su propio módulo en
vez de repetidas sueltas dentro de `data_fetcher.py`, precisamente para que
`tests/test_no_duplicate_feature_lists.py` siga vigilando `data_fetcher.py`
e `inference.py` sin que este legado, todavía necesario y todavía sin
migrar, la haga saltar en falso. El propio archivo SÍ está en la lista de
ese test (con `xfail(strict=True)`, no omitido): 9 de las 12 entradas de
`SPREAD_CHANNELS` son claves de `REGISTRY`, así que el detector por
contenido lo marca a propósito, en vez de darle un pase libre por vivir
fuera de la lista de archivos vigilados.
"""

SPREAD_CHANNELS = [
    'elevation_mean', 'slope_mean',
    'wind_u', 'wind_v',
    'hydric_stress',
    'solar_risk',
    'CLC_current_forest_proportion',
    'CLC_current_scrub_proportion',
    'FWI', 'NDVI',
    'dist_to_roads_mean',
    'fire_state'
]

# Estadísticas para el modelo de Propagación (Training Script Stats)
SPREAD_STATS = {
    'elevation_mean': {'mean': 554.24, 'std': 418.34},
    'slope_mean': {'mean': 8.31, 'std': 6.72},
    'wind_u': {'mean': 0.0, 'std': 5.0},
    'wind_v': {'mean': 0.0, 'std': 5.0},
    'hydric_stress': {'mean': 0.0, 'std': 10.0},
    'solar_risk': {'mean': 15.0, 'std': 10.0},
    'CLC_current_forest_proportion': {'mean': 0.24, 'std': 0.32},
    'CLC_current_scrub_proportion': {'mean': 0.23, 'std': 0.31},
    'FWI': {'mean': 14.09, 'std': 16.41},
    'NDVI': {'mean': 0.47, 'std': 0.18},
    'dist_to_roads_mean': {'mean': 1.22, 'std': 1.28},
}
