# Ejecutar la ingesta 2025-2026 hasta el veredicto de la puerta — Plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar las tres funciones `proveer_mes` que faltan, reconstruir febrero, julio y octubre de 2024 con la cadena nueva, y obtener el veredicto de la puerta de validación.

**Architecture:** La cadena completa ya existe en `feat/ingesta-2025-2026` (35 commits, 344 tests verdes) pero nunca se ha ejecutado: `scripts/construir_cubo.py` importa `proveer_mes` de los tres módulos de descarga y ninguno la define. Este plan escribe esas tres piezas, añade el cliente de CDSE que CLMS necesita y que todavía no existe en ninguna forma, y ejecuta la puerta. **No construye el conjunto de 2025-2026 ni las evaluaciones**: eso depende del veredicto (ver "Por qué el plan acaba aquí").

**Tech Stack:** Python 3.13, xarray, netCDF4, numpy, pyproj, `cdsapi` (CDS y EWDS), `requests` (STAC/OData de CDSE), pytest.

**Spec:** `docs/superpowers/specs/2026-09-25-test-2025-2026-design.md`
**Plan anterior:** `docs/superpowers/plans/2026-09-25-ingesta-2025-2026.md` (la cadena que este ejecuta)
**Decisiones y medidas previas:** `docs/superpowers/notas/2026-09-28-decisiones-y-limitaciones-ingesta.md`, `docs/superpowers/notas/2026-09-25-via-clms.md`

## Por qué el plan acaba en el veredicto

La spec §5 es explícita: *"Es el criterio de aceptación de toda la spec. Si no pasa, no se interpreta nada de 2025-2026."* Y el criterio de NDVI/LAI tiene una rama que cambia el proyecto entero: por encima de 0,5 σ **se para y se pasa al enfoque B**, homogeneizar 2023-26 — lo que rehace también la línea base de 2023-24 contra la que se quiere comparar.

Planificar ahora la construcción del conjunto y las evaluaciones sería escribir tareas sobre una premisa que la puerta puede invalidar. El plan siguiente se escribe con el veredicto delante.

---

## Global Constraints

- **Rejilla de destino, exacta y verificada contra el cubo real:** `y=920, x=1188`, EPSG:3035, paso 1000,0 m, `x[0]=2674734.3466`, `y[0]=2492195.9911` (eje y decreciente). Sale de `rejilla_destino(estaticas)`; **nunca se cablea**.
- **Convención de celda: BORDE.** `ds.x[0]` es el borde izquierdo. Los centros son `x + res/2`, `y - res/2`. Ver la cabecera de `src/grid.py`: es la convención que construyó `is_fire_firms` y los 131.733 parches, y cambiarla los invalida.
- **Remallado:** vecino más próximo para todo lo más grueso que 1 km (ERA5-Land 9 km, SWI 12,5 km, FWI 0,25°, LST 3/5 km); **promedio** para los 300 m de vegetación (NDVI, LAI). Invertirlo cambia los valores de forma sutil y plausible.
- **La ingesta NO recorta.** Ni `clip_fill` ni recorte a rangos físicos: eso es cosa de `apply_transform`, al leer. Medido sobre el cubo publicado: `RH_max` llega a 100,0138 con 21.578 valores por encima de 100.
- **`t2m_range` se escribe desplazada −273,15**, reproduciendo el artefacto del cubo original. `rango_termico_crudo` ya lo hace.
- **Agregación diaria en UTC.** `HUSO_AGREGACION = "UTC"` en `src/ingesta/era5_derivadas.py`; hay una guarda que lanza `NotImplementedError` si se cambia sin escribir el conversor.
- **`total_precipitation`: el total diario es el valor acumulado en el ÚLTIMO paso del día**, que es el 00:00 del día siguiente, nunca la suma de los pasos horarios. `peticion_horaria` ya devuelve dos peticiones por ese motivo.
- **Máscara de España: `> 0.5`**, como el resto del proyecto.
- **Escrituras atómicas:** temporal + `Path.replace`. Nunca se escribe sobre la ruta final.
- **Espacio:** 474 GB libres en el disco externo, 13 GB en local. El área de paso va **en el disco externo**.
- Comentarios, docstrings y mensajes de commit en español, sin tildes en identificadores. Explican el *por qué*, no el *qué*.
- Atribución de commits: terminar con `Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`.

## Review Focus

1. **Un fichero global de 2,75 GiB por cada decena de NDVI, y 474 GB libres para ~531 GB de crudo.** Si `proveer_mes` acumula ficheros en vez de recortar y borrar uno a uno, la corrida llena el disco a mitad y muere — el modo de fallo que ya mató una corrida de 11 horas. Test: Task 4 comprueba que tras procesar N ficheros solo queda 1 en el área de paso.
2. **Una descarga interrumpida deja un fichero de tamaño completo y contenido corrupto**, porque la cadena de CDSE reanuda con Range HTTP sobre el truncado. Ya resuelto para CDS/EWDS en `descargar_a_temporal`; el cliente de CDSE es nuevo y tiene que heredarlo. Test: Task 1.
3. **El token OAuth de CDSE caduca a mitad de una corrida de horas.** Una descarga de 21 meses no cabe en la vida de un token. Si no se renueva, la corrida muere por 401 tras horas de trabajo válido. Test: Task 1.
4. **El techo de la ventana NO lo pone ERA5-Land.** Medido contra la API en vivo el 2026-09-28: NDVI y LAI se paran en **2026-09-01**, casi tres semanas antes que ERA5-Land (2026-09-19). Y el LST de 5 km V2 no va retrasado, esta **parado**: 116 dias de retraso el 2026-09-25 y 119 el 2026-09-28, o sea exactamente los tres dias transcurridos, sin avanzar ni uno. Cualquier codigo que asuma un techo unico esta mal. Test: Task 4 comprueba que se pide la cobertura real de CADA coleccion y se toma la mas restrictiva.
5. **Un día sin ningún paso horario válido de LST** (nubes en las 24 horas) debe dar NaN, no una media de cero observaciones. `media_diaria_desde_horaria` ya exige un mínimo de 0,25; Task 4 comprueba que `proveer_mes` respeta ese NaN en vez de rellenarlo.

---

## Estructura de ficheros

| Fichero | Responsabilidad | Estado |
|---|---|---|
| `src/ingesta/cdse.py` | **Nuevo.** Autenticación OAuth contra CDSE, búsqueda STAC, descarga OData atómica con renovación de token. | Crear (Task 1) |
| `src/ingesta/era5.py` | Añadir `proveer_mes`: abre los ficheros del mes, deriva las 11 variables, remalla. | Modificar (Task 2) |
| `src/ingesta/fwi_ewds.py` | Añadir `proveer_mes`: abre el fichero del mes, remalla FWI. | Modificar (Task 3) |
| `src/ingesta/clms.py` | Añadir `proveer_mes`: descarga→recorta→borra por fichero, expande decadal, promedia horario, remalla. | Modificar (Task 4) |
| `scripts/construir_cubo.py` | El nombre del fichero mensual lleva el día de cobertura cuando el mes es parcial. | Modificar (Task 5) |
| `scripts/validar_puerta_2024.py` | Sin cambios de código. Se **ejecuta**. | Ejecutar (Task 6) |

---

## Task 0: Cuenta de CDSE y prueba de humo de credenciales

**Esta tarea la hace el humano, no un subagente.** Crear la cuenta exige un formulario web y un clic en un correo de verificación; ningún comando lo sustituye.

**Files:**
- Modify: `.env` (gitignored, nunca se commitea). Las credenciales **no se pegan en el chat ni en ningun fichero con seguimiento**: acaban en el transcript de la sesion y en el historial de git respectivamente.
- Test: `tests/test_ingesta_cdse.py` (creado en Task 1; esta tarea solo deja las credenciales puestas)

- [ ] **Paso 1: crear la cuenta gratuita**

Registro en `https://dataspace.copernicus.eu/` → "Register". Verificar el correo.

- [ ] **Paso 2: crear un cliente OAuth y poner sus credenciales en `.env`**

En el panel de la cuenta de CDSE, *User Settings → OAuth clients → Create*. Da un `client_id` y un `client_secret`.

Se usa la concesión **`client_credentials`**, no usuario/contraseña. No es un capricho: la credencial de cliente no expone la contraseña de la cuenta, se revoca por separado sin cambiarla, y es la vía máquina-a-máquina que CDSE documenta para acceso programático.

```bash
# NO commitear. .env está en .gitignore (comprobado, sin seguimiento).
CDSE_CLIENT_ID=<el client id>
CDSE_CLIENT_SECRET=<el client secret>
```

- [ ] **Paso 3: comprobar que el token se obtiene de verdad**

```bash
set -a; . ./.env; set +a
curl -s -d "client_id=$CDSE_CLIENT_ID" \
     -d "client_secret=$CDSE_CLIENT_SECRET" \
     -d 'grant_type=client_credentials' \
     'https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token' \
  | head -c 200
```

Esperado: un JSON con `access_token` y `expires_in`. Si devuelve `invalid_client`, el secreto está mal copiado o el cliente se creó en otro realm.

**Criterio de terminación:** el comando devuelve un `access_token`. Sin esto, las Tasks 1 y 4 no se pueden ejercitar contra la fuente real y la Task 6 no puede correr.

---

## Task 1: Cliente de CDSE

**Files:**
- Create: `src/ingesta/cdse.py`
- Test: `tests/test_ingesta_cdse.py`

**Interfaces:**
- Consumes: `descargar_a_temporal(coleccion, peticion, destino, cliente)` de `src/ingesta/descarga.py` — **no vale tal cual**, porque espera un cliente con `.retrieve(coleccion, peticion, ruta)`. Este módulo reimplementa el mismo contrato de atomicidad sobre HTTP directo, y la docstring debe decir por qué no se reutiliza.
- Produces:
  - `token_cdse(client_id=None, client_secret=None) -> tuple[str, float]` — devuelve `(token, segundos_de_vida)`, que es lo que `TokenCache` espera de su emisor. Lee de `CDSE_CLIENT_ID`/`CDSE_CLIENT_SECRET` si no se le pasan, y lanza `RuntimeError` nombrando la variable que falta -- nunca intenta una peticion anonima que devolveria un 401 confuso.
  - `TokenCache` con `.vigente() -> str` (renueva si quedan menos de 60 s)
  - `buscar_items(coleccion: str, inicio: datetime.date, fin: datetime.date, bbox=BBOX_IBERIA) -> list[dict]`
  - `descargar_item(item: dict, destino: Path, cache: TokenCache) -> Path`
  - `cobertura_real(coleccion: str) -> tuple[datetime.date, datetime.date]`
  - `BBOX_IBERIA = [-11.0, 34.5, 5.5, 46.0]`

- [ ] **Paso 1: test que falla — el token se renueva antes de caducar**

```python
def test_el_token_se_renueva_cuando_le_quedan_menos_de_60_segundos():
    """Una corrida de 21 meses no cabe en la vida de un token de CDSE.

    Medido contra la API real el 2026-09-28: el token dura 1800 s (30 min).
    Descargar NDVI de un mes son 3 ficheros de 2,75 GiB; la ventana entera son
    ~15.500 ficheros y muchas horas. Sin renovacion, la corrida muere con un
    401 despues de horas de trabajo VALIDO, y lo que duele no es el 401 sino
    que se pierde el trabajo hecho.
    """
    from src.ingesta.cdse import TokenCache

    emitidos = []

    def emisor():
        emitidos.append(f"tok{len(emitidos)}")
        return emitidos[-1], 1800.0         # (token, segundos de vida) -- lo real son 1800

    reloj = {"t": 0.0}
    cache = TokenCache(emisor, reloj=lambda: reloj["t"])

    assert cache.vigente() == "tok0"
    reloj["t"] = 1700.0
    assert cache.vigente() == "tok0", "a 100 s del final todavia vale"
    reloj["t"] = 1750.0
    assert cache.vigente() == "tok1", "a 50 s del final hay que renovar"
    assert len(emitidos) == 2, "no se pide un token nuevo en cada llamada"
```

- [ ] **Paso 2: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_cdse.py::test_el_token_se_renueva_cuando_le_quedan_menos_de_60_segundos -v`
Expected: FAIL con `ImportError: cannot import name 'TokenCache'`

- [ ] **Paso 3: implementar `TokenCache` y `token_cdse`**

```python
MARGEN_DE_RENOVACION_S = 60.0


class TokenCache:
    """Un token de CDSE con renovacion automatica.

    `emisor` devuelve `(token, segundos_de_vida)`. Se inyecta para poder
    probar la caducidad sin red ni esperas reales: el reloj tambien.
    """

    def __init__(self, emisor, reloj=time.monotonic):
        self._emisor = emisor
        self._reloj = reloj
        self._token = None
        self._caduca_en = 0.0

    def vigente(self) -> str:
        if self._token is None or self._reloj() >= self._caduca_en - MARGEN_DE_RENOVACION_S:
            self._token, vida = self._emisor()
            self._caduca_en = self._reloj() + vida
        return self._token
```

- [ ] **Paso 4: ejecutar y ver que pasa**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_cdse.py -v`
Expected: PASS

- [ ] **Paso 5: test que falla — una descarga cortada no deja un fichero utilizable**

```python
def test_una_descarga_cortada_no_deja_el_fichero_en_la_ruta_final(tmp_path):
    """Mismo defecto que se arreglo para el CDS, en una cadena distinta.

    Si el stream se escribe sobre la ruta final, un corte deja un .nc
    truncado justo donde `exists()` mira, y la reanudacion lo da por bueno
    para siempre. Aqui el destino final solo existe cuando esta completo.
    """
    from src.ingesta.cdse import descargar_item

    destino = tmp_path / "swi_20240701.nc"

    class RespuestaQueSeCorta:
        status_code = 200
        headers = {"content-length": "1000"}

        def iter_content(self, chunk_size):
            yield b"x" * 400
            raise ConnectionError("el disco externo se desmonto")

        def raise_for_status(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    with pytest.raises(ConnectionError):
        descargar_item({"href": "https://ejemplo/x.nc"}, destino,
                       cache=_CacheDePega(), sesion=_SesionQueDevuelve(RespuestaQueSeCorta()))

    assert not destino.exists(), "la ruta final no puede existir tras un corte"
    assert list(tmp_path.glob("*.tmp")) == [], "el temporal tampoco se queda"
```

- [ ] **Paso 6: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_cdse.py::test_una_descarga_cortada_no_deja_el_fichero_en_la_ruta_final -v`
Expected: FAIL con `ImportError: cannot import name 'descargar_item'`

- [ ] **Paso 7: implementar `descargar_item` con temporal y borrado del rancio**

```python
def descargar_item(item: dict, destino: Path, cache: TokenCache, sesion=None) -> Path:
    """Descarga un item de CDSE al destino, atomicamente.

    Mismo contrato que `src.ingesta.descarga.descargar_a_temporal`, pero no
    se puede reutilizar aquella: espera un cliente con `.retrieve(coleccion,
    peticion, ruta)` al estilo de cdsapi, y aqui el transporte es HTTP
    directo contra OData con un Bearer que puede renovarse a mitad. Lo que si
    se reutiliza es la LECCION: temporal + rename, y borrar cualquier
    temporal previo antes de empezar, porque encajar un truncado sucio no se
    puede deshacer.
    """
    import requests

    sesion = sesion or requests.Session()
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(destino.suffix + ".tmp")
    temporal.unlink(missing_ok=True)
    try:
        cabeceras = {"Authorization": f"Bearer {cache.vigente()}"}
        with sesion.get(item["href"], headers=cabeceras, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(temporal, "wb") as f:
                for trozo in r.iter_content(chunk_size=1 << 20):
                    f.write(trozo)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
    temporal.replace(destino)
    return destino
```

- [ ] **Paso 8: ejecutar los tests**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_cdse.py -v`
Expected: PASS

- [ ] **Paso 9: implementar `buscar_items` y `cobertura_real`**

```python
STAC = "https://stac.dataspace.copernicus.eu/v1"
BBOX_IBERIA = [-11.0, 34.5, 5.5, 46.0]   # el mismo recuadro que RECUADRO_IBERIA, en orden STAC


def buscar_items(coleccion: str, inicio, fin, bbox=BBOX_IBERIA, sesion=None) -> list[dict]:
    """Items reales de la coleccion en la ventana. Pagina hasta agotarlos.

    Devuelve, por item, `{"id", "fecha", "href", "bytes"}`. El `href` es el
    `$value` de OData, que es lo que `descargar_item` sabe pedir.
    """
    ...


def cobertura_real(coleccion: str, sesion=None):
    """Primera y ultima fecha con items REALES, no la extension de la ficha.

    La ficha devuelve `[inicio, null]` para las cuatro colecciones, o sea
    "hasta ahora" en teoria. Medido el 2026-09-25, eso es falso para LST 5 km
    V2: su ultimo item es del 2026-06-01, 116 dias por detras. Asumir el
    `null` planifica una ventana que no existe.
    """
    ...
```

- [ ] **Paso 10: test de la cobertura medida, no supuesta**

```python
def test_la_cobertura_sale_de_items_reales_y_no_del_null_de_la_ficha():
    """Hallazgo de la nota de CLMS: la ficha miente por omision.

    `GET /collections/{id}` devuelve `[inicio, null]` para las cuatro
    colecciones. Para LST 5 km V2 eso significaria "hasta hoy" cuando su
    ultimo item medido es del 2026-06-01. Un plan que se fie del null pide
    meses que no existen y falla a mitad de corrida.
    """
    from src.ingesta.cdse import cobertura_real

    class SesionDePega:
        def get(self, url, **kw):
            assert "/collections/" not in url or "search" in url, (
                "la cobertura no puede salir de la ficha de la coleccion")
            return _respuesta_stac_con_ultimo_item("2026-06-01T06:30:00Z")

        def post(self, url, **kw):
            assert url.endswith("/search")
            return _respuesta_stac_con_ultimo_item("2026-06-01T06:30:00Z")

    _, fin = cobertura_real("clms_lst_global_5km_hourly_v2_nc", sesion=SesionDePega())
    assert fin == datetime.date(2026, 6, 1)
```

- [ ] **Paso 11: ejecutar toda la suite del módulo**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_cdse.py -v`
Expected: PASS

- [ ] **Paso 12: prueba de humo contra la fuente real**

```bash
./.venv/bin/python -c "
from src.ingesta.cdse import buscar_items, cobertura_real
import datetime
print('cobertura SWI:', cobertura_real('clms_swi_global_12.5km_daily_v4_nc'))
items = buscar_items('clms_swi_global_12.5km_daily_v4_nc',
                     datetime.date(2024,7,1), datetime.date(2024,7,3))
print(f'{len(items)} items, el primero {items[0][\"id\"]} de {items[0][\"bytes\"]/1e6:.1f} MB')
"
```

Esperado: 3 items de ~11 MB. **Si esto falla, parar**: lo demás depende de que la vía funcione.

- [ ] **Paso 13: commit**

```bash
git add src/ingesta/cdse.py tests/test_ingesta_cdse.py
git commit -m "feat: cliente de CDSE con token renovable y descarga atomica"
```

---

## Task 2: `proveer_mes` de ERA5-Land

**Files:**
- Modify: `src/ingesta/era5.py`
- Test: `tests/test_ingesta_era5.py`

**Interfaces:**
- Consumes: `descargar_mes(anyo, mes, destino, cliente, ultimo_dia) -> Path`, `dias_cubiertos`, `humedad_relativa(t2m_c, d2m_c)`, `velocidad_y_direccion(u, v)`, `rango_termico_crudo(t2m_max_c, t2m_min_c)`, `remallar_vecino(valores, lat_origen, lon_origen, lat_destino, lon_destino)`, `malla_latlon_destino(ds)`.
- Produces: `proveer_mes(anyo, mes, estaticas, cliente=None, ultimo_dia=None) -> dict[str, xr.DataArray]` con **11 claves**, cada una `(time, y, x)` sobre la rejilla de destino.

Las 11: `t2m_mean`, `t2m_max`, `t2m_min`, `t2m_range`, `RH_mean`, `RH_min`, `RH_max`, `wind_speed_mean`, `wind_direction_mean`, `wind_direction_at_max_speed`, `surface_pressure_mean`, `total_precipitation_mean`. (Comprobar contra `VARIABLES_DINAMICAS` de `src/ingesta/cubo.py` antes de escribir: la lista manda, no esta enumeración.)

- [ ] **Paso 1: test que falla — las claves producidas son exactamente las que el cubo espera de ERA5**

```python
def test_proveer_mes_de_era5_produce_exactamente_sus_variables():
    """El contrato entre `proveer_mes` y `ensamblar_mes`.

    `ensamblar_mes` exige que las 18 dinamicas esten presentes y falla
    nombrando la que falta. Si `proveer_mes` devuelve una clave de menos, el
    fallo aparece en el ensamblado, lejos de la causa; si devuelve una de mas
    (p.ej. una intermedia de calculo), se cuela en el cubo y el contrato de
    variables la marca como sobrante. Se fija aqui, en el origen.
    """
    from src.ingesta.era5 import proveer_mes, VARIABLES_QUE_PRODUCE

    estaticas = _estaticas_de_pega(y=6, x=7)
    salida = proveer_mes(2024, 7, estaticas, cliente=_ClienteEra5DePega())

    assert set(salida) == set(VARIABLES_QUE_PRODUCE)
    for nombre, da in salida.items():
        assert da.dims == ("time", "y", "x"), nombre
        assert da.shape[1:] == (6, 7), nombre
        assert len(da.time) == 31, nombre
```

- [ ] **Paso 2: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_era5.py::test_proveer_mes_de_era5_produce_exactamente_sus_variables -v`
Expected: FAIL con `ImportError: cannot import name 'proveer_mes'`

- [ ] **Paso 3: test que falla — la precipitación sale del paso de cierre, no de la suma**

```python
def test_la_precipitacion_diaria_es_el_acumulado_de_cierre_no_la_suma():
    """El defecto mas caro que puede tener esta funcion, y el mas invisible.

    ERA5-Land acumula desde las 00 UTC: el paso de las 13:00 lleva la lluvia
    de 13 horas, no la de esa hora. Sumar los 24 pasos cuenta la misma agua
    veinticuatro veces y multiplica la lluvia real por un factor que depende
    de como estuviera repartida. En un modelo de incendios la lluvia es la
    senyal mas fuerte hacia "no hay fuego": inflarla desplaza el riesgo hacia
    abajo de forma sistematica y plausible, que es justo lo que ninguna
    metrica agregada delata.

    Fixture: un dia en que llueve 1 mm cada hora. El acumulado de cierre
    (00:00 del dia siguiente) vale 24 mm. La suma de los 24 pasos, con el
    acumulado creciendo 1, 2, 3... 24, vale 300 mm. Doce veces mas.
    """
    from src.ingesta.era5 import proveer_mes

    salida = proveer_mes(2024, 7, _estaticas_de_pega(y=2, x=2),
                         cliente=_ClienteConLluviaAcumulativa(mm_por_hora=1.0))
    primer_dia = float(salida["total_precipitation_mean"].isel(time=0, y=0, x=0))

    assert primer_dia == pytest.approx(24.0, abs=1e-6), (
        f"{primer_dia:.1f} en vez de 24,0: se estan sumando los pasos horarios "
        "en vez de leer el acumulado de cierre")
```

- [ ] **Paso 4: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_era5.py::test_la_precipitacion_diaria_es_el_acumulado_de_cierre_no_la_suma -v`
Expected: FAIL con `ImportError`

- [ ] **Paso 5: implementar `proveer_mes`**

Estructura obligatoria (el detalle de cada derivada ya está escrito en `era5_derivadas.py`; aquí solo se orquesta):

```python
VARIABLES_QUE_PRODUCE = (
    "t2m_mean", "t2m_max", "t2m_min", "t2m_range",
    "RH_mean", "RH_min", "RH_max",
    "wind_speed_mean", "wind_direction_mean", "wind_direction_at_max_speed",
    "surface_pressure_mean", "total_precipitation_mean",
)


def proveer_mes(anyo, mes, estaticas, cliente=None, ultimo_dia=None):
    """Las 11 variables de ERA5-Land del mes, sobre la rejilla del cubo.

    Orquesta lo que ya existe: descarga (que ya es atomica y reanudable),
    derivadas (que ya fijan Magnus y la convencion de viento) y remallado
    (que ya reproyecta y no trata los ejes como separables). Lo unico propio
    de aqui es el orden y la lectura del acumulado de cierre.

    Kelvin -> Celsius se hace AQUI y no en las derivadas: las derivadas
    reciben Celsius por contrato, y la puerta caza un olvido por sesgo de
    273,15 (ver `sesgo_maximo_tolerado`).
    """
    ...
```

Puntos que el implementador debe respetar y que no son evidentes:
1. **Kelvin → Celsius** antes de llamar a `humedad_relativa` y a `rango_termico_crudo`.
2. **Pascal → hectopascal** para `surface_pressure_mean`.
3. **Metros → milímetros** para la precipitación.
4. El acumulado de cierre del día D es el paso `00:00` del día D+1, que vive en el **segundo** fichero horario. Para el último día del mes, es el único sitio donde está.
5. `wind_direction_at_max_speed` se toma en la hora de velocidad máxima de cada día, no es una media.
6. Remallado **vecino** para las 11 (ERA5-Land es de 9 km).

- [ ] **Paso 6: ejecutar los dos tests**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_era5.py -v`
Expected: PASS

- [ ] **Paso 7: commit**

```bash
git add src/ingesta/era5.py tests/test_ingesta_era5.py
git commit -m "feat: proveer_mes de ERA5-Land, las 11 meteorologicas"
```

---

## Task 3: `proveer_mes` del FWI

**Files:**
- Modify: `src/ingesta/fwi_ewds.py`
- Test: `tests/test_ingesta_fwi_ewds.py`

**Interfaces:**
- Consumes: `descargar_mes(anyo, mes, destino, cliente) -> Path`, `remallar_vecino`, `malla_latlon_destino`.
- Produces: `proveer_mes(anyo, mes, estaticas, cliente=None) -> dict[str, xr.DataArray]` con **una** clave, `"FWI"`, de forma `(time, y, x)`.

Es la más simple de las tres: un fichero, una variable, remallado vecino (0,25°).

- [ ] **Paso 1: test que falla — el FWI llega a la rejilla de destino sin perder días**

```python
def test_proveer_mes_de_fwi_da_un_dia_por_dia_del_mes():
    """El FWI es diario y de 0,25 grados: un fichero, una variable.

    Lo unico que puede salir mal aqui sin avisar es el eje temporal: el
    NetCDF del EWDS trae el tiempo como `valid_time` en algunas versiones y
    `time` en otras, y una seleccion silenciosa por el nombre equivocado
    devuelve un mes con menos dias, que `ensamblar_mes` detecta -- pero
    nombrando al FWI como "fuente corta" sin decir por que.
    """
    from src.ingesta.fwi_ewds import proveer_mes

    salida = proveer_mes(2024, 2, _estaticas_de_pega(y=5, x=6),
                         cliente=_ClienteFwiDePega())

    assert set(salida) == {"FWI"}
    assert salida["FWI"].dims == ("time", "y", "x")
    assert len(salida["FWI"].time) == 29, "2024 es bisiesto"
    assert salida["FWI"].shape[1:] == (5, 6)
```

- [ ] **Paso 2: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_fwi_ewds.py::test_proveer_mes_de_fwi_da_un_dia_por_dia_del_mes -v`
Expected: FAIL con `ImportError: cannot import name 'proveer_mes'`

- [ ] **Paso 3: implementar**

```python
def proveer_mes(anyo, mes, estaticas, cliente=None):
    """El FWI del mes, sobre la rejilla del cubo.

    El eje temporal se busca por los dos nombres que usa el EWDS
    (`valid_time` y `time`) y se falla nombrando los que hay si no aparece
    ninguno: una seleccion por el nombre equivocado devolveria un mes corto y
    el error saldria en el ensamblado, lejos de aqui.
    """
    ...
```

- [ ] **Paso 4: ejecutar y ver que pasa**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_fwi_ewds.py -v`
Expected: PASS

- [ ] **Paso 5: commit**

```bash
git add src/ingesta/fwi_ewds.py tests/test_ingesta_fwi_ewds.py
git commit -m "feat: proveer_mes del FWI"
```

---

## Task 4: `proveer_mes` de CLMS

La tarea más grande: cuatro productos, dos cadencias distintas, y ~531 GB de crudo en la ventana completa que **no caben en disco**.

**Files:**
- Modify: `src/ingesta/clms.py`
- Test: `tests/test_ingesta_clms.py`

**Interfaces:**
- Consumes: `buscar_items`, `descargar_item`, `cobertura_real`, `TokenCache` de `src/ingesta/cdse.py`; `decadal_a_diario(da_decadal, dias)`, `media_diaria_desde_horaria(da_horaria)`, `COLECCION_LST_PRODUCCION`, `COLECCION_LST_CONTROL`; `remallar_vecino`, `remallar_media(valores, lat_origen, lon_origen, ds_destino)`, `malla_latlon_destino`.
- Produces: `proveer_mes(anyo, mes, estaticas, coleccion_lst=COLECCION_LST_PRODUCCION, area_de_paso=None) -> dict[str, xr.DataArray]` con **5** claves: `NDVI`, `LAI`, `SWI_001`, `SWI_020`, `LST`.

Colecciones (verificadas contra la API real el 2026-09-25):

| Destino | Colección CDSE | Cadencia | Remallado |
|---|---|---|---|
| `NDVI` | `clms_ndvi_global_300m_10daily_v3_nc` | decadal (1, 11, 21) | **promedio** (300 m) |
| `LAI` | `clms_lai_global_300m_10daily_v2_nc` | decadal | **promedio** (300 m) |
| `SWI_001`, `SWI_020` | `clms_swi_global_12.5km_daily_v4_nc` | diaria, **un fichero con las 8 capas** | vecino |
| `LST` | `coleccion_lst` (parámetro) | horaria, 24 items/día | vecino |

- [ ] **Paso 1: test que falla — el área de paso nunca acumula más de un fichero**

```python
def test_el_area_de_paso_no_acumula_ficheros(tmp_path):
    """Medido: NDVI son 2,75 GiB por fichero global y ~189 GB en la ventana;
    los cuatro productos suman ~531 GB en crudo. El disco externo tiene 474 GB
    libres y el local 13 GB. O sea que el patron descarga->recorta->borra NO
    es una optimizacion: es la diferencia entre que la corrida termine o que
    llene el disco a mitad y muera, que es exactamente el fallo que ya mato
    una corrida de 11 horas en este proyecto.

    Se comprueba mirando el area de paso DURANTE el proceso, no al final:
    un `proveer_mes` que baje los 3 ficheros de NDVI y luego borre los tres
    pasaria un test que solo mire el estado final, y aun asi habria tenido
    8,25 GiB en vuelo.
    """
    from src.ingesta.clms import proveer_mes

    maximo_visto = {"n": 0}

    def espia(*a, **kw):
        maximo_visto["n"] = max(maximo_visto["n"], len(list(tmp_path.glob("*.nc"))))
        return _descarga_de_pega(*a, **kw)

    proveer_mes(2024, 7, _estaticas_de_pega(y=4, x=4),
                area_de_paso=tmp_path, _descargar=espia)

    assert maximo_visto["n"] <= 1, (
        f"llego a haber {maximo_visto['n']} ficheros a la vez en el area de paso")
    assert list(tmp_path.glob("*.nc")) == [], "y al final no queda ninguno"
```

- [ ] **Paso 2: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_clms.py::test_el_area_de_paso_no_acumula_ficheros -v`
Expected: FAIL con `ImportError: cannot import name 'proveer_mes'`

- [ ] **Paso 3: test que falla — SWI_001 y SWI_020 salen de UN fichero, no de dos descargas**

```python
def test_swi_001_y_swi_020_salen_del_mismo_fichero():
    """Verificado leyendo `cube:variables` de un item real: el NetCDF diario
    de SWI trae las 8 capas (`swi_001`..`swi_100`) mas sus qflag. Bajarlo dos
    veces duplicaria 7 GB de trafico y de tiempo para nada.
    """
    from src.ingesta.clms import proveer_mes

    descargas = []
    salida = proveer_mes(2024, 7, _estaticas_de_pega(y=4, x=4),
                         area_de_paso=None, _descargar=_contar_en(descargas))

    de_swi = [d for d in descargas if "swi" in d.lower()]
    assert len(de_swi) == 31, f"{len(de_swi)} descargas de SWI para 31 dias"
    assert {"SWI_001", "SWI_020"} <= set(salida)
```

- [ ] **Paso 4: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_clms.py -v`
Expected: FAIL

- [ ] **Paso 5: test que falla — un día sin pasos válidos de LST es NaN, no cero**

```python
def test_un_dia_de_lst_sin_pasos_validos_queda_NaN():
    """`media_diaria_desde_horaria` ya exige un minimo de 0,25 de horas
    validas y devuelve NaN por debajo. Lo que este test fija es que
    `proveer_mes` RESPETE ese NaN en vez de rellenarlo al remallar o al
    concatenar. Un dia enteramente nublado existe; un dia con LST = 0 K, no.
    Y aguas abajo `nan_fill_values` sustituye el NaN por la media del canal,
    asi que un cero colado no se distingue de un dato real en ninguna
    comprobacion automatica posterior.
    """
    from src.ingesta.clms import proveer_mes

    salida = proveer_mes(2024, 7, _estaticas_de_pega(y=4, x=4),
                         _descargar=_lst_con_dia_completamente_nublado(dia=5))
    dia_nublado = salida["LST"].isel(time=4)

    assert bool(np.isnan(dia_nublado).all()), "un dia sin pasos validos no es 0, es NaN"
    assert not bool(np.isnan(salida["LST"].isel(time=3)).all()), "los demas dias si tienen dato"
```

- [ ] **Paso 6: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_clms.py -v`
Expected: FAIL

- [ ] **Paso 7: implementar `proveer_mes`**

```python
def proveer_mes(anyo, mes, estaticas, coleccion_lst=COLECCION_LST_PRODUCCION,
                area_de_paso=None, _descargar=None):
    """Las 5 variables de CLMS del mes, sobre la rejilla del cubo.

    Patron obligatorio, por fichero: descargar -> abrir -> recortar a Iberia
    -> quedarse con lo recortado en memoria -> BORRAR el crudo. Nunca dos
    crudos a la vez. Medido: NDVI son 2,75 GiB por fichero y los cuatro
    productos ~531 GB en la ventana, contra 474 GB libres en el disco
    externo y 13 GB en el local.

    `area_de_paso` va en el disco EXTERNO por defecto (`processed_dir()`), no
    en local: 13 GB no dan ni para cinco ficheros de NDVI.

    `_descargar` se inyecta en los tests para no depender de la red.
    """
    ...
```

Puntos que no son evidentes:
1. **NDVI y LAI se remallan con `remallar_media`**, no con vecino. Son 300 m contra 1 km de destino: el vecino tiraría 10 de cada 11 píxeles.
2. La expansión decadal usa `decadal_a_diario`, que **exige que los días pedidos estén flanqueados** por observaciones a ambos lados y lanza si no. Para el primer mes de una corrida hay que pedir también la decena anterior.
3. `LST` se promedia con `media_diaria_desde_horaria` **antes** de remallar, no después: son 24 ficheros por día y remallar cada uno cuesta 24 veces más.
4. La cobertura de cada coleccion se pide con `cobertura_real`, no se asume, y el mes efectivo es el **minimo** de las cuatro. Medido el 2026-09-28: NDVI 2026-09-01, LAI 2026-09-01, SWI 2026-09-15, LST V3 2026-09-21, LST V2 2026-06-01 (parado). El techo de la ventana lo ponen NDVI y LAI, no ERA5-Land.

- [ ] **Paso 8: ejecutar los tres tests**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_clms.py -v`
Expected: PASS

- [ ] **Paso 9: prueba de humo contra la fuente real, UN día de SWI**

```bash
./.venv/bin/python -c "
from src.ingesta.clms import proveer_mes
import xarray as xr
from src.paths import processed_dir
est = xr.open_dataset(processed_dir()/'datacube_static.nc')
s = proveer_mes(2024, 7, est)
print({k: (v.shape, float(v.isel(time=0).mean())) for k,v in s.items()})
"
```

Esperado: 5 variables de forma `(31, 920, 1188)` con medias plausibles. **Es la primera vez que la cadena toca datos reales.** Si algo está mal, aparece aquí.

- [ ] **Paso 10: commit**

```bash
git add src/ingesta/clms.py tests/test_ingesta_clms.py
git commit -m "feat: proveer_mes de CLMS con descarga, recorte y borrado por fichero"
```

---

## Task 5: El mes parcial del cubo no se congela

El residuo que se aparcó a propósito en la revisión final de la rama anterior.

**Files:**
- Modify: `scripts/construir_cubo.py`
- Test: `tests/test_ingesta_cubo.py`

**Interfaces:**
- Consumes: `nombre_fichero_mes(anyo, mes, lst_coleccion)`, `mes_completo(anyo, mes, ultimo_dia)` de `src/ingesta/era5.py`.
- Produces: `nombre_fichero_mes(anyo, mes, lst_coleccion, ultimo_dia=None) -> str` — un argumento nuevo, opcional, que añade `_hastaDD` cuando el mes es parcial.

- [ ] **Paso 1: test que falla — un mes parcial no se salta cuando avanza la cobertura**

```python
def test_un_mes_del_cubo_construido_a_medias_no_se_salta_despues():
    """La misma trampa que I7 cerro un nivel mas abajo, en las descargas.

    Los ficheros de descarga llevan el ultimo dia cubierto en el nombre, asi
    que una corrida posterior con mas cobertura pide un nombre distinto y
    rehace el mes. El fichero MENSUAL del cubo no lo heredo: se llama
    `cubo_202609.nc` tanto si cubre 19 dias como 30, y `exists()` lo salta
    para siempre. Le pega justo al panel NRT de jul-sep 2026, que cae entero
    sobre meses a medio cubrir.
    """
    from scripts.construir_cubo import nombre_fichero_mes
    import datetime

    parcial = nombre_fichero_mes(2026, 9, "produccion", datetime.date(2026, 9, 19))
    completo = nombre_fichero_mes(2026, 9, "produccion", datetime.date(2026, 9, 30))

    assert parcial == "cubo_202609_hasta19.nc"
    assert completo == "cubo_202609.nc"
    assert parcial != completo, (
        "si coinciden, la corrida con mas cobertura salta el mes a medias")
    assert nombre_fichero_mes(2026, 9, "produccion") == "cubo_202609.nc", (
        "sin ultimo_dia se comporta como antes: no rompe a los llamadores viejos")
```

- [ ] **Paso 2: ejecutar y ver que falla**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_cubo.py::test_un_mes_del_cubo_construido_a_medias_no_se_salta_despues -v`
Expected: FAIL — `nombre_fichero_mes() takes 3 positional arguments but 4 were given`

- [ ] **Paso 3: implementar**

Añadir el parámetro opcional, reutilizando `mes_completo` en vez de reimplementar la condición, y pasarlo en los dos sitios que construyen el nombre (la comprobación de si ya existe y la escritura). Quitar de la docstring del módulo el aviso de borrado manual, que deja de hacer falta.

- [ ] **Paso 4: ejecutar y ver que pasa**

Run: `./.venv/bin/python -m pytest tests/test_ingesta_cubo.py -v`
Expected: PASS

- [ ] **Paso 5: commit**

```bash
git add scripts/construir_cubo.py tests/test_ingesta_cubo.py
git commit -m "fix: el mes del cubo a medio cubrir lleva el dia en el nombre"
```

---

## Task 6: Reconstruir los tres meses de control y ejecutar la puerta

**No es una tarea de código.** Es la ejecución que da el veredicto, y el criterio de aceptación de la spec entera.

**Files:**
- Ninguno que modificar. Se ejecutan `scripts/construir_cubo.py` y `scripts/validar_puerta_2024.py`.
- Salida: `<processed_dir>/puerta_2024.json` y el informe por consola.

- [ ] **Paso 1: comprobar el espacio antes de empezar**

```bash
df -h "/Volumes/Erick /fireeye"
```

Tres meses de control son ~70 GB de crudo en tránsito (que se borra sobre la marcha) y ~3 GB de salida. Con 474 GB libres sobra, pero confirmarlo antes de una corrida de horas es barato.

- [ ] **Paso 2: reconstruir los tres meses con la colección de producción**

```bash
./.venv/bin/python scripts/construir_cubo.py --meses 2024-02,2024-07,2024-10
```

Esperado: tres ficheros `cubo_2024MM.nc`. **Es una corrida larga**: el disco externo ya mató una corrida de 11 horas en este proyecto, así que conviene lanzarla cuando no se vaya a desconectar y comprobar que los tres ficheros existen al acabar.

- [ ] **Paso 3: reconstruir los mismos meses con la colección de control de LST**

```bash
./.venv/bin/python scripts/construir_cubo.py --meses 2024-02,2024-07,2024-10 --lst-coleccion control
```

Esperado: tres ficheros `cubo_2024MM_lst_control.nc`. La puerta los exige y **se para nombrándolos** si faltan — no cae en silencio al de producción.

- [ ] **Paso 4: ejecutar la puerta**

```bash
./.venv/bin/python scripts/validar_puerta_2024.py
```

Esperado: un informe por variable con correlación, sesgo, ratio de desviaciones, MAE y p95, y un veredicto global.

- [ ] **Paso 5: leer el veredicto y decidir**

| Veredicto | Qué significa | Qué se hace |
|---|---|---|
| `pasa` | La cadena reproduce el cubo publicado dentro de los umbrales. | Se escribe el plan de construcción y evaluación. |
| `pasa_con_aviso` | Desviación entre 0,25 y 0,5 σ en NDVI/LAI, o desviación de LST por cambio de producto. | Se sigue, **y la limitación va destacada en la memoria**. El aviso trae el número que hay que citar. |
| `para` por ERA5/FWI/`is_holiday` | **La cadena está mal.** Son fuentes deterministas: no hay tolerancia que valga. | Se arregla antes de seguir. El diagnóstico dice qué variable y por qué condición (correlación, sesgo o ratio). Un sesgo de 273,15 es Kelvin sin convertir; un ratio de 100 es Pascal; uno de 0,001 son metros. |
| `para` por NDVI/LAI > 0,5 σ | La versión nueva del producto se aparta demasiado. | **Enfoque B**: homogeneizar 2023-26 con la misma versión. Rehace también la línea base, así que es una decisión del humano, no automática. |

- [ ] **Paso 6: guardar el informe donde sobreviva**

```bash
cp "$(./.venv/bin/python -c 'from src.paths import processed_dir; print(processed_dir())')/puerta_2024.json" \
   outputs/puerta_2024.json
git add outputs/puerta_2024.json
git commit -m "docs: veredicto de la puerta de validacion de 2024"
```

El informe es la evidencia de que la reproducción es comparable, y va a la memoria.

---

## Qué NO entra en este plan

- Construir `IberFire_2025_2026.nc` y fusionar las estáticas.
- Regenerar `is_fire_firms` para 2025-2026.
- El mapeo 2025-2026 → `test` en `scripts/precompute_data.py`.
- Generar parches y correr las dos evaluaciones.
- El panel NRT de jul-sep 2026.
- Reconstruir `effis_fire_events.parquet` contra el eje temporal nuevo.

Todo eso depende del veredicto de la Task 6 y se planifica después. Si el veredicto manda al enfoque B, ese plan es distinto del que se escribiría si pasa.
