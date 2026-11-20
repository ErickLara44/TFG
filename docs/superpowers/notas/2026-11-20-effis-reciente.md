La subcapa de EFFIS reciente (2025-2026) no se construye
========================================================

El diseño de la interfaz de prueba (2026-11-20) pedía el área quemada de
2025-2026 por el servicio público de mapas de EFFIS «si lo permite sin clave»,
y decía que si no había vía estable la subcapa se caía y se declaraba.

Se cae. El servicio `https://maps.effis.emergency.copernicus.eu/effis`
responde sin clave y anuncia las capas, pero no devuelve geometrías:

| Petición | Fecha | Resultado |
|---|---|---|
| `GetCapabilities` | 20-11-2026 | 200; anuncia `modis.ba.poly.2025` y `modis.ba.poly.season` |
| `GetMap modis.ba.poly.2025`, EPSG:3857, noroeste | 20-11-2026 | 200, PNG vacío de 1.096 bytes |
| `GetMap modis.ba.poly.2025`, EPSG:4326, noroeste | 20-11-2026 | 200, PNG vacío de 1.096 bytes |
| `GetMap modis.ba.poly`, `time=2025`, noroeste | 20-11-2026 | 200, PNG vacío de 1.096 bytes |
| `GetFeature modis.ba.poly.season`, JSON | 20-11-2026 | 502, `application/json` no permitido |
| `GetMap modis.ba.poly.2025`, WMS 1.3.0, EPSG:3857 (Paso 1, 20:33) | 20-11-2026 | 200, PNG de 512 × 512 transparente, 1.096 bytes |
| `GetMap modis.ba.poly.season`, WMS 1.3.0, EPSG:3857 (Paso 1) | 20-11-2026 | 200, PNG de 512 × 512 transparente, 1.096 bytes |
| `GetMap modis.ba.poly.2025`, WMS 1.1.1, EPSG:4326 (Paso 1) | 20-11-2026 | 200, PNG de 512 × 512 transparente, 1.096 bytes |
| `GetMap effis.nrt.ba.poly`, `time=2025-08-01/2025-08-31`, EPSG:3857 (Paso 1) | 20-11-2026 | 200, PNG de 512 × 512 transparente, 1.096 bytes |

El criterio del plan era 3.000 bytes: un PNG vacío de ese tamaño pesa unos
1.100 y con polígonos, varios miles. Ninguna de las cuatro peticiones del
Paso 1 lo pasa, así que no se prueban más variantes.

El recuadro es el de los incendios de agosto de 2025 en Ourense, León y
Zamora: si la capa tuviera datos de 2025, ahí se verían.

No se rellena con otra fuente. La interfaz enseña los incendios registrados de
2023-2024 (el periodo de test) y las anomalías térmicas de las últimas 24 h.

Alternativa, para que la decida el autor del TFG (no se ha tomado)
------------------------------------------------------------------

El GeoJSON local de EFFIS
(`~/Erick/Uni/TFG/EFIIS BUENI/beac5b0981234e8c9d3109bb549a36cc.json`), el mismo
del que salen los incendios registrados de 2023-2024, trae también 2.671
perímetros de 2025-2026, hasta el 2026-04-29 (cifra medida al escribir el
plan, no comprobada aquí). Serviría de subcapa «recientes» estática.

No se ha hecho porque el diseño pide WMS/WFS y dice que la subcapa no se
rellena con otra fuente. Usarlo sería cambiar ese criterio, y eso lo decide el
autor. Quedaría además como capa estática, sin actualización, y cortada en abril
de 2026.
