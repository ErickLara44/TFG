# Graficas de datos de la memoria, en R con lattice. Las formas siguen los ejemplos de
# O. Perpinan (intro_R y «Displaying Time Series, Spatial, and Space-Time Data with R»).
#
#   r1  AUPRC de prueba de ignicion, con su IC 95 %             dotplot
#   r2  AUPRC de prueba de propagacion, con cada semilla        dotplot
#   r3  Curva de captura de ignicion a la proporcion real       xyplot
#   r4  Lo que pierde la ignicion si falta cada grupo           dotplot con paneles
#   r5  Igniciones detectadas por comunidad y por historial     xyplot + barchart
#   d4  Correlacion entre las 77 variables candidatas           levelplot
#   t1  Igniciones por mes y lugar                              mapas por paneles
#   t2  Igniciones y deteccion por epoca y latitud              diagrama de Hovmoller
#   t3  Propagacion predicha y observada en seis incendios      mapas por paneles
#
# El color dice siempre lo mismo: azul, redes; naranja, arboles; negro, su combinacion;
# gris, lineas base. La forma del simbolo lo repite, para que se lea en blanco y negro.
# Ninguna cifra se escribe a mano: todas salen de outputs/*.json con leer(), que aborta
# si una clave no existe. contornos_para_r.py y espaciotemporal_para_r.py preparan los
# dos JSON que no salen de una evaluacion.
#
# Uso, desde la raiz del proyecto (necesita el paquete jsonlite; lattice viene con R):
#     Rscript scripts/figuras/graficas.R [r1 r2 ...]

library(lattice)
library(grid)
library(jsonlite)

guion <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
RAIZ <- normalizePath(file.path(dirname(guion), "..", ".."))
DESTINO <- Sys.getenv("FIG_DESTINO", file.path(RAIZ, "docs", "memoria", "figuras"))

# --- Estilo ----------------------------------------------------------------

AZUL <- "#2a78d6"; NARANJA <- "#eb6834"; TINTA <- "#0b0b0b"; TINTA2 <- "#52514e"
GRIS <- "#898781"; GUIA <- "#e1e0d9"; CABECERA <- "#fdeedd"

familias <- data.frame(
    row.names = c("red", "arbol", "ensamble", "base"),
    nombre = c("Redes neuronales", "Árboles de decisión", "Combinación de modelos", "Líneas base"),
    color = c(AZUL, NARANJA, TINTA, GRIS),
    pch = c(21, 22, 23, 24))

tema <- list(
    fontsize = list(text = 9, points = 6),
    axis.line = list(col = TINTA2, lwd = 0.7),
    axis.text = list(col = TINTA, cex = 1),
    axis.components = list(left = list(tck = 0.5), bottom = list(tck = 0.5),
                           top = list(tck = 0), right = list(tck = 0)),
    par.xlab.text = list(col = TINTA, cex = 1), par.ylab.text = list(col = TINTA, cex = 1),
    strip.background = list(col = CABECERA), strip.border = list(col = TINTA2, lwd = 0.7),
    par.strip.text = list(cex = 1), clip = list(panel = "off"),
    layout.heights = list(top.padding = 0, main.key.padding = 0, key.axis.padding = 0.3, axis.xlab.padding = 0.3,
                          xlab.key.padding = 1.4, key.sub.padding = 0, bottom.padding = 0.5),
    layout.widths = list(left.padding = 0, right.padding = 0.3))

con <- function(...) modifyList(tema, list(...))

coma <- function(x, d = 2) sub("-", "−", formatC(x, format = "f", digits = d, decimal.mark = ","), fixed = TRUE)

leer <- function(fichero, ...) {
    nodo <- fromJSON(file.path(RAIZ, "outputs", fichero), simplifyVector = FALSE)
    for (clave in list(...)) {
        if (is.null(nodo[[clave]])) stop(fichero, ": no existe ", paste(c(...), collapse = " > "))
        nodo <- nodo[[clave]]
    }
    nodo
}

guardar <- function(nombre, ancho, alto, dibujo) {
    ruta <- file.path(DESTINO, paste0(nombre, ".pdf"))
    cairo_pdf(ruta, width = ancho, height = alto, family = "Arial")
    on.exit(dev.off())
    dibujo()
    cat("  ✓", ruta, "\n")
}

enx <- function(x) unit(x, "native")

clave <- function(fams, semillas = FALSE) {
    f <- familias[fams, ]
    k <- list(space = "bottom", columns = length(fams) + semillas, between = 0.8, between.columns = 1.4,
              points = list(pch = c(f$pch, if (semillas) 21), fill = c(f$color, if (semillas) "white"),
                            col = c(f$color, if (semillas) AZUL), cex = c(rep(1.35, nrow(f)), if (semillas) 0.7)),
              text = list(c(f$nombre, if (semillas) "Cada semilla")))
    k
}

# --- r1 y r2: un punto por modelo, con su intervalo y la cifra al lado ------

modelo <- function(nombre, familia, valor, ic = c(NA, NA)) {
    ic <- unlist(ic)
    data.frame(nombre, familia, valor, desde = ic[1], hasta = ic[2])
}

puntos <- function(d, azar, rotulo, xlim, marcas, semillas = NULL) {
    d <- d[order(d$valor), ]
    d$nombre <- factor(d$nombre, levels = d$nombre)
    f <- familias[d$familia, ]
    n <- nrow(d)
    dotplot(nombre ~ valor, data = d, xlim = xlim, ylim = c(0.4, n + 0.6),
            xlab = "AUPRC en prueba (2023–2024)",
            scales = list(x = list(at = marcas, labels = coma(marcas, 1)), y = list(labels = d$nombre, at = 1:n)),
            key = clave(rownames(familias)[rownames(familias) %in% d$familia], !is.null(semillas)),
            par.settings = con(layout.widths = list(right.padding = 19.5), layout.heights = list(top.padding = 2)),
            panel = function(x, y, ...) {
                i <- as.numeric(y)
                panel.abline(v = marcas, col = GUIA, lwd = 0.7)
                panel.abline(h = i, col = GUIA, lwd = 0.7)
                panel.abline(v = azar, col = TINTA2, lty = 2, lwd = 1.1)
                panel.segments(d$desde, i, d$hasta, i, col = f$color, lwd = 2.6, lineend = "butt")
                for (k in names(semillas)) {
                    s <- semillas[[k]]
                    panel.points(s, match(k, d$nombre) - 0.3, pch = 21, col = AZUL, fill = "white", cex = 0.7)
                }
                panel.points(x, i, pch = f$pch, col = "white", fill = f$color, cex = 1.55)
                negrita <- ifelse(i == n, "bold", "plain")
                grid.text(coma(d$valor, 3), unit(1, "npc") + unit(8, "pt"), enx(i), just = "left",
                          gp = gpar(fontsize = 9, col = TINTA, fontface = negrita))
                ic <- ifelse(is.na(d$desde), "sin intervalo", sprintf("[%s; %s]", coma(d$desde, 3), coma(d$hasta, 3)))
                grid.text(ic, unit(1, "npc") + unit(44, "pt"), enx(i), just = "left", gp = gpar(fontsize = 8.5, col = TINTA2))
                arriba <- unit(1, "npc") + unit(7, "pt")
                grid.text(c("AUPRC", "IC 95 %"), unit(1, "npc") + unit(c(8, 44), "pt"), arriba, just = "left",
                          gp = gpar(fontsize = 8.5, col = TINTA2))
                grid.text(rotulo, enx(azar), arriba, just = if (azar < xlim[1] + 0.1 * diff(xlim)) "left" else "centre",
                          gp = gpar(fontsize = 8.5, col = TINTA2))
            })
}

r1 <- function() {
    m <- leer("remuestreo_pareado.json", "ignicion", "dia", "modelos")
    fila <- function(n, fam, k) modelo(n, fam, m[[k]]$auprc$valor, m[[k]]$auprc$ic95)
    d <- rbind(fila("Umbral sobre el FWI", "base", "fwi_solo"),
               fila("Logística, píxel central", "base", "logistica"),
               fila("XGBoost, píxel central", "arbol", "xgboost_central"),
               fila("Random Forest, píxel central", "arbol", "random_forest"),
               fila("XGBoost, tres instantes", "arbol", "xgboost_temporal"),
               fila("LSTM (3 semillas)", "red", "lstm"),
               fila("CNN (1 semilla)", "red", "cnn"),
               fila("ConvLSTM (2 semillas)", "red", "convlstm"),
               fila("XGBoost, parche", "arbol", "xgboost_parche_ajustado"),
               fila("Combinación elegida", "ensamble", "ensamble_elegido"))
    stopifnot(nrow(d) == 10, !anyNA(d))
    guardar("r1_auprc_ignicion", 6.5, 3.7, function()
        print(puntos(d, 1 / 3, "azar (1/3)", c(0.3, 0.82), seq(0.3, 0.8, 0.1))))
}

r2 <- function() {
    m <- leer("remuestreo_pareado.json", "propagacion", "incendio", "modelos")
    bs <- "baselines_spread_firms_a3.json"
    fila <- function(n, fam, k) modelo(n, fam, m[[k]]$auprc$valor, m[[k]]$auprc$ic95)
    d <- rbind(fila("Dilatación calibrada", "base", "dilatacion_calibrada"),
               fila("Logística por píxel", "base", "logistica_por_pixel"),
               fila("XGBoost, vista rica", "arbol", "xgboost_rico"),
               modelo("XGBoost, 10 rasgos", "arbol", leer(bs, "xgboost_10_rasgos", "test", "auprc")),
               modelo("Random Forest, vista rica", "arbol", leer(bs, "random_forest_rico", "test", "auprc")),
               fila("LSTM", "red", "lstm"), fila("CNN", "red", "cnn"), fila("ConvLSTM", "red", "convlstm"))
    stopifnot(nrow(d) == 8, !anyNA(d$valor))
    semillas <- lapply(c(LSTM = "lstm", CNN = "cnn", ConvLSTM = "convlstm"), function(k)
        sapply(c(42, 1, 2, 3), function(s) leer(sprintf("resultados_spread_firms_a3_%s_s%d.json", k, s), "auprc")))
    guardar("r2_auprc_propagacion", 6.5, 3.4, function()
        print(puntos(d, leer(bs, "prevalencia", "test"), "azar (0,005)", c(-0.008, 0.4), seq(0, 0.4, 0.1), semillas)))
}

# --- r3: curva de captura ---------------------------------------------------

r3 <- function() {
    curvas <- data.frame(
        nombre = c("XGBoost, parche", "Combinación elegida", "ConvLSTM", "Logística", "Umbral sobre el FWI"),
        k = c("xgboost_parche_ajustado", "ensamble_elegido", "convlstm", "logistica", "fwi_solo"),
        color = c(NARANJA, TINTA, AZUL, GRIS, GRIS), lty = c(2, 1, 1, 1, 2), pch = c(22, 23, 21, 24, 25))
    x <- c(1, 5, 10, 20)
    d <- do.call(rbind, lapply(seq_len(nrow(curvas)), function(i) {
        cap <- leer("prevalencia_real_ignicion.json", "modelos_test", curvas$k[i], "captura_real")
        data.frame(nombre = curvas$nombre[i], x, y = 100 * unlist(cap[c("top_1pct", "top_5pct", "top_10pct", "top_20pct")]))
    }))
    stopifnot(nrow(d) == 20)
    d$nombre <- factor(d$nombre, levels = curvas$nombre)
    uno <- d$y[d$nombre == "Combinación elegida" & d$x == 1]
    fin <- rbind(data.frame(nombre = curvas$nombre, y = d$y[d$x == 20], color = curvas$color),
                 data.frame(nombre = "Al azar", y = 20, color = GRIS))
    fin <- fin[order(-fin$y), ]
    fin$yt <- fin$y
    for (i in 2:nrow(fin)) fin$yt[i] <- min(fin$y[i], fin$yt[i - 1] - 4.6)
    g <- xyplot(y ~ x, groups = nombre, data = d, xlim = c(0, 20.6), ylim = c(0, 75),
                xlab = "Celdas y días de mayor riesgo que se vigilan (%)", ylab = "Igniciones que caen dentro (%)",
                scales = list(x = list(at = c(0, x)), y = list(at = seq(0, 70, 10))),
                par.settings = con(layout.widths = list(right.padding = 18.5)),
                panel = function(...) {
                    panel.abline(h = seq(10, 70, 10), v = x, col = GUIA, lwd = 0.7)
                    panel.segments(0, 0, 20, 20, col = GRIS, lty = 3, lwd = 1.2)
                    for (i in rev(seq_len(nrow(curvas)))) {
                        p <- d[d$nombre == curvas$nombre[i], ]
                        panel.lines(c(0, p$x), c(0, p$y), col = curvas$color[i], lty = curvas$lty[i], lwd = 2)
                        panel.points(p$x, p$y, pch = curvas$pch[i], col = "white", fill = curvas$color[i], cex = 1.35)
                    }
                    borde <- unit(1, "npc")
                    grid.segments(enx(20.25), enx(fin$y), borde + unit(9, "pt"), enx(fin$yt), gp = gpar(col = fin$color, lwd = 0.9))
                    grid.text(fin$nombre, borde + unit(12, "pt"), enx(fin$yt), just = "left", gp = gpar(fontsize = 9, col = TINTA))
                    panel.segments(1, uno + 2, 1.3, 58, col = TINTA2, lwd = 0.9)
                    panel.text(0.9, 64, sprintf("Con el 1 %% de mayor riesgo,\nel %s %% de las igniciones", coma(uno, 0)),
                               adj = c(0, 0.5), col = TINTA)
                })
    guardar("r3_captura_ignicion", 6.3, 3.7, function() print(g))
}

# --- r4: un panel por modelo, una fila por grupo de variables ---------------

r4 <- function() {
    grupos <- c(relieve_e_hidrografia = "Relieve e hidrografía", cobertura_y_combustible = "Cobertura del suelo",
                meteorologia = "Meteorología", presencia_humana = "Presencia humana", calendario = "Calendario",
                vegetacion = "Vegetación", humedad_del_suelo = "Humedad del suelo")
    casos <- data.frame(fichero = c("convlstm_s42", "convlstm_s1", "entrenado", "reentrenado"),
                        panel = c("ConvLSTM, ya entrenada", "ConvLSTM, ya entrenada", "XGBoost, ya entrenado", "XGBoost, reentrenado"),
                        serie = c("aplicacion", "segunda", "arbol", "arbol"))
    d <- do.call(rbind, lapply(seq_len(nrow(casos)), function(i) {
        v <- leer(sprintf("ignicion_sin_variables_%s.json", casos$fichero[i]), "por_familia")
        do.call(rbind, lapply(names(grupos), function(g)
            data.frame(grupo = grupos[[g]], panel = casos$panel[i], serie = casos$serie[i], dif = v[[g]]$diferencia,
                       desde = v[[g]]$ic95[[1]], hasta = v[[g]]$ic95[[2]])))
    }))
    stopifnot(nrow(d) == 28, !anyNA(d))
    d$grupo <- factor(d$grupo, levels = rev(grupos))
    d$panel <- factor(d$panel, levels = unique(casos$panel))
    est <- data.frame(row.names = c("aplicacion", "segunda", "arbol"), color = c(AZUL, AZUL, NARANJA), pch = c(21, 23, 22),
                      dentro = c(AZUL, "white", NARANJA), fuera = c("white", AZUL, "white"), dy = c(0.17, -0.17, 0),
                      cex = c(1.35, 1.1, 1.35))
    g <- dotplot(grupo ~ dif | panel, data = d, layout = c(3, 1), between = list(x = 0.6), xlim = c(-0.12, 0.014),
                 xlab = "Cambio del AUPRC al faltar el grupo, con IC 95 %",
                 scales = list(alternating = 1, x = list(at = c(-0.1, -0.05, 0), labels = c("−0,10", "−0,05", "0"))),
                 key = list(space = "bottom", columns = 3, between = 0.8, between.columns = 1.4,
                            points = list(pch = c(21, 23, 22), fill = c(AZUL, "white", NARANJA), col = c(AZUL, AZUL, NARANJA),
                                          cex = c(1.3, 1.1, 1.3)),
                            text = list(c("ConvLSTM de la aplicación", "ConvLSTM, segunda semilla", "XGBoost"))),
                 par.settings = con(par.strip.text = list(cex = 0.95)), subscripts = TRUE,
                 panel = function(x, y, subscripts, ...) {
                     p <- d[subscripts, ]; e <- est[p$serie, ]; i <- as.numeric(y) + e$dy
                     panel.abline(v = c(-0.1, -0.05), col = GUIA, lwd = 0.7)
                     panel.abline(h = unique(as.numeric(y)), col = GUIA, lwd = 0.7)
                     panel.abline(v = 0, col = TINTA2, lwd = 1.1)
                     panel.segments(p$desde, i, p$hasta, i, col = e$color, lwd = 2.2, lineend = "butt")
                     panel.points(x, i, pch = e$pch, fill = e$dentro, col = e$fuera, cex = e$cex)
                 })
    guardar("r4_sin_variables", 6.5, 3.3, function() print(g))
}

# --- r5: mapa por comunidad y barras por historial --------------------------

r5 <- function() {
    alias <- c("Asturias" = "Principado de Asturias", "Illes Balears" = "Islas Baleares",
               "Castilla-La Mancha" = "Castilla - La Mancha", "Comunitat Valenciana" = "Comunidad Valenciana",
               "Madrid" = "Comunidad de Madrid", "Murcia" = "Región de Murcia", "Navarra" = "Comunidad Foral de Navarra")
    fallos <- "fallos_ignicion.json"
    datos <- leer(fallos, "comunidades")
    cambia <- names(datos) %in% names(alias)
    names(datos)[cambia] <- alias[names(datos)[cambia]]
    bordes <- leer("contornos_ccaa.json")
    stopifnot(all(names(datos) %in% names(bordes)))
    bordes <- bordes[names(datos)]
    minimo <- leer(fallos, "spearman_densidad_deteccion", "min_igniciones")
    rampa <- colorRamp(c("#e3edf9", "#9cc0ec", "#2a78d6", "#123f78"), space = "Lab")
    azul <- function(v) rgb(rampa(v), maxColorValue = 255)

    xy <- do.call(rbind, lapply(bordes, function(b) do.call(rbind, lapply(b$anillos, function(a) matrix(unlist(a), ncol = 2, byrow = TRUE)))))
    lim <- function(v) range(v) + c(-20, 20)
    ajuste <- list("Castilla - La Mancha" = c(25, -10), "Aragón" = c(0, 10), "Comunidad Valenciana" = c(-8, 0),
                   "Galicia" = c(0, 5), "Cantabria" = c(5, 52))
    mapa <- xyplot(xy[, 2] ~ xy[, 1] | factor("Igniciones detectadas, por comunidad (%)"), aspect = "iso",
                   xlim = lim(xy[, 1]), ylim = lim(xy[, 2]), scales = list(draw = FALSE),
                   xlab = list(sprintf("En gris, menos de %d igniciones de prueba", minimo), cex = 1), ylab = NULL,
                   par.settings = con(),
                   panel = function(...) {
                       for (n in names(datos)) {
                           basta <- datos[[n]]$igniciones >= minimo
                           for (a in bordes[[n]]$anillos) {
                               m <- matrix(unlist(a), ncol = 2, byrow = TRUE)
                               panel.polygon(m[, 1], m[, 2], border = "white", lwd = 0.9,
                                             col = if (basta) azul(datos[[n]]$deteccion$valor) else "#e6e4de")
                           }
                       }
                       for (n in names(datos)) if (datos[[n]]$igniciones >= minimo) {
                           v <- datos[[n]]$deteccion$valor
                           p <- unlist(bordes[[n]]$rotulo) + if (is.null(ajuste[[n]])) 0 else ajuste[[n]]
                           panel.text(p[1], p[2], coma(100 * v, 0), font = 2, cex = if (bordes[[n]]$area_km2 < 11000) 0.8 else 1,
                                      col = if (v > 0.52 && n != "Cantabria") "white" else TINTA)
                       }
                   })

    tramos <- leer(fallos, "por_igniciones_cercanas")
    b <- do.call(rbind, lapply(tramos, function(t) data.frame(
        nombre = if (is.null(t$hasta)) paste("Más de", t$desde - 1) else if (t$hasta == 0) "Ninguna" else paste(t$desde, "a", t$hasta),
        valor = 100 * t$deteccion$valor, desde = 100 * t$deteccion$ic95[[1]], hasta = 100 * t$deteccion$ic95[[2]])))
    b$nombre <- factor(b$nombre, levels = rev(b$nombre))
    barras <- barchart(nombre ~ valor | factor("Según el historial (%)"), data = b,
                       xlim = c(0, 125), xlab = "La línea es el IC 95 %", scales = list(x = list(at = c(0, 50, 100))),
                       ylab = sprintf("Igniciones a %d km o menos, 2012–2020", leer(fallos, "radio_km")), par.settings = con(),
                       panel = function(x, y, ...) {
                           i <- as.numeric(y)
                           panel.abline(v = c(50, 100), col = GUIA, lwd = 0.7)
                           panel.rect(0, i - 0.32, x, i + 0.32, col = azul(x / 100), border = NA)
                           panel.segments(b$desde, i, b$hasta, i, col = TINTA2, lwd = 1.2)
                           panel.text(b$hasta + 2, i, paste(coma(x, 0), "%"), adj = c(0, 0.5), font = 2, col = TINTA)
                       })
    guardar("r5_deteccion_territorio", 6.6, 3.1, function() {
        print(mapa, position = c(0, 0, 0.54, 1), more = TRUE)
        print(barras, position = c(0.555, 0, 1, 1.045))
    })
}

# --- d4: matriz de correlacion ----------------------------------------------
# Se dibuja |r|: la pregunta es si dos variables dicen lo mismo, y -0,95 es tan redundante como +0,95.

FAMILIAS <- list(
    "Temperatura" = c(t2m_mean = "T media", t2m_max = "T máxima", t2m_min = "T mínima", t2m_range = "T rango",
        LST = "LST"),
    "Humedad del aire" = c(RH_mean = "HR media", RH_max = "HR máxima", RH_min = "HR mínima", RH_range = "HR rango"),
    "Presión" = c(surface_pressure_mean = "Presión media", surface_pressure_max = "Presión máx.",
        surface_pressure_min = "Presión mín.", surface_pressure_range = "Presión rango"),
    "Viento y lluvia" = c(wind_speed_mean = "Viento medio", wind_speed_max = "Viento máximo",
        wind_direction_mean_sin = "Dir. viento (sen)", wind_direction_mean_cos = "Dir. viento (cos)",
        wind_direction_at_max_speed_sin = "Dir. racha (sen)", wind_direction_at_max_speed_cos = "Dir. racha (cos)",
        total_precipitation_mean = "Precipitación"),
    "Vegetación" = c(NDVI = "NDVI", LAI = "LAI", FAPAR = "FAPAR"),
    "Suelo y FWI" = c(SWI_001 = "SWI 001", SWI_005 = "SWI 005", SWI_010 = "SWI 010", SWI_020 = "SWI 020", FWI = "FWI"),
    "Topografía" = c(elevation_mean = "Elevación", elevation_stdev = "Elevación (desv.)", slope_mean = "Pendiente",
        slope_stdev = "Pendiente (desv.)", roughness_mean = "Rugosidad", roughness_stdev = "Rugosidad (desv.)",
        aspect_1 = "Orientación 1", aspect_2 = "Orientación 2", aspect_3 = "Orientación 3", aspect_4 = "Orientación 4",
        aspect_5 = "Orientación 5", aspect_6 = "Orientación 6", aspect_7 = "Orientación 7", aspect_8 = "Orientación 8",
        aspect_NODATA = "Sin orientación"),
    "Cobertura (CLC 2018)" = c(CLC_2018_forest_proportion = "Bosque", CLC_2006_forest_proportion = "Bosque (CLC 2006)",
        CLC_2018_scrub_proportion = "Matorral", CLC_2018_open_space_proportion = "Espacios abiertos",
        CLC_2018_forest_and_semi_natural_proportion = "Forestal y seminatural",
        CLC_2018_arable_land_proportion = "Tierra arable", CLC_2018_permanent_crops_proportion = "Cultivos permanentes",
        CLC_2018_heterogeneous_agriculture_proportion = "Agrícola heterogénea",
        CLC_2018_agricultural_proportion = "Agrícola", CLC_2018_urban_fabric_proportion = "Tejido urbano",
        CLC_2018_industrial_proportion = "Industrial", CLC_2018_mine_proportion = "Minería",
        CLC_2018_artificial_vegetation_proportion = "Vegetación artificial",
        CLC_2018_artificial_proportion = "Artificial", CLC_2018_inland_wetlands_proportion = "Humedal interior",
        CLC_2018_maritime_wetlands_proportion = "Humedal marítimo", CLC_2018_wetlands_proportion = "Humedales",
        CLC_2018_inland_waters_proportion = "Aguas interiores", CLC_2018_marine_waters_proportion = "Aguas marinas",
        CLC_2018_waterbody_proportion = "Masas de agua (CLC)"),
    "Antrópicas" = c(dist_to_roads_mean = "Dist. carreteras", dist_to_roads_stdev = "Dist. carreteras (desv.)",
        dist_to_railways_mean = "Dist. ferrocarril", dist_to_railways_stdev = "Dist. ferrocarril (desv.)",
        dist_to_waterways_mean = "Dist. cauces", dist_to_waterways_stdev = "Dist. cauces (desv.)",
        popdens_2020 = "Densidad pobl.", popdens_2008 = "Densidad pobl. 2008", is_natura2000 = "Natura 2000",
        is_waterbody = "Masa de agua"),
    "Calendario" = c(is_holiday = "Festivo", is_weekend = "Fin de semana", day_of_year_sin = "Día del año (sen)",
        day_of_year_cos = "Día del año (cos)"))

d4 <- function() {
    cc <- "correlacion_candidatas.json"
    vars <- unlist(leer(cc, "variables"))
    r <- abs(matrix(unlist(leer(cc, "pearson")), nrow = length(vars), dimnames = list(vars, vars)))
    orden <- unlist(lapply(FAMILIAS, names), use.names = FALSE)
    rotulos <- unlist(FAMILIAS, use.names = FALSE)
    stopifnot(!anyDuplicated(orden), setequal(orden, vars), isSymmetric(r))
    n <- length(orden)
    r <- r[orden, orden]
    r[upper.tri(r, diag = TRUE)] <- NA
    ign <- orden %in% unlist(leer(cc, "en_ignicion"))
    pro <- orden %in% unlist(leer(cc, "en_propagacion"))
    color <- ifelse(ign | pro, TINTA, GRIS)
    fin <- cumsum(lengths(FAMILIAS))
    ini <- c(1, head(fin, -1) + 1)
    rampa <- colorRampPalette(c("#f0efec", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"))
    marcas <- seq(0, 1, 0.25)
    chica <- function(...) gpar(fontsize = 5.6, ...)
    g <- levelplot(t(r), at = seq(0, 1, 0.01), col.regions = rampa(100), aspect = "fill",
                   xlab = NULL, ylab = NULL, ylim = c(n + 0.5, 0.5), xlim = c(0.5, n + 0.5), scales = list(draw = FALSE),
                   colorkey = FALSE,
                   par.settings = con(axis.line = list(col = "transparent"),
                                      layout.widths = list(left.padding = 17.5, right.padding = 5), layout.heights = list(bottom.padding = 14.5, top.padding = 2)),
                   panel = function(...) {
                       panel.levelplot(...)
                       panel.segments(0.5, 1:n + 0.5, pmin(1:n + 0.5, n), 1:n + 0.5, col = "white", lwd = 0.4)
                       panel.segments(1:n + 0.5, 1:n + 0.5, 1:n + 0.5, n + 0.5, col = "white", lwd = 0.4)
                       k <- head(fin, -1) + 0.5
                       panel.segments(0.5, k, k, k, col = TINTA2, lwd = 0.6)
                       panel.segments(k, k, k, n + 0.5, col = TINTA2, lwd = 0.6)
                       izq <- unit(0, "npc")
                       grid.text(rotulos, izq - unit(19, "pt"), enx(1:n), just = "right", gp = chica(col = color))
                       grid.text(rotulos, enx(1:n), unit(0, "npc") - unit(4, "pt"), rot = 90, just = "right", gp = chica(col = color))
                       for (m in list(list(ign, 13, "I"), list(pro, 6, "P"))) {
                           grid.rect(izq - unit(m[[2]], "pt"), enx(which(m[[1]])), unit(3.6, "pt"), unit(3.6, "pt"),
                                     gp = gpar(fill = TINTA, col = NA))
                           grid.text(m[[3]], izq - unit(m[[2]], "pt"), unit(1, "npc") + unit(5, "pt"),
                                     gp = gpar(fontsize = 7, fontface = "bold", col = TINTA))
                       }
                       grid.text(names(FAMILIAS), enx(ini + 0.4), enx(ini - 0.1), just = c("left", "bottom"),
                                 gp = gpar(fontsize = 7.5, fontface = "italic", col = TINTA2))
                       x0 <- 0.58; ancho <- 0.38; y0 <- unit(0.9, "npc")
                       grid.raster(matrix(rampa(100), nrow = 1), x0, y0, ancho, unit(8, "pt"), just = c("left", "bottom"),
                                   interpolate = FALSE)
                       grid.text(c("0", coma(marcas[2:4], 2), "1"), x0 + ancho * marcas, y0 - unit(7, "pt"), gp = gpar(fontsize = 8, col = TINTA))
                       grid.text("|r| de Pearson", x0 + ancho / 2, y0 + unit(16, "pt"), gp = gpar(fontsize = 9, col = TINTA))
                       grid.text("I, P: entra en el modelo de ignición\no en el de propagación.\nEn gris: candidata descartada.",
                                 x0, y0 - unit(20, "pt"), just = c("left", "top"), gp = gpar(fontsize = 8, col = TINTA2, lineheight = 1.1))
                   })
    guardar("d4_correlacion_candidatas", 6.3, 7.9, function() print(g))
}

# --- Espacio y tiempo: t1, t2 y t3 -------------------------------------------
# Las formas son las de rasterVis (mapas por mes y diagrama de Hovmoller), hechas con lattice.
# Datos: outputs/espaciotemporal.json, que escribe espaciotemporal_para_r.py.

MESES <- c("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
           "noviembre", "diciembre")
NARANJAS <- colorRampPalette(c("#fff1e3", "#fdc896", "#f98e45", "#d8500f", "#8a2b04"))
AZULES <- colorRampPalette(c("#e3edf9", "#9cc0ec", "#2a78d6", "#123f78"))

tramos <- function(cortes, colores, rotulos, extra = NULL, ...) {
    n <- length(rotulos) + !is.null(extra)
    k <- list(space = "bottom", columns = n, between = 0.5, between.columns = 1,
              rectangles = list(col = c(colores, extra$color), border = GRIS, lwd = 0.5, size = 1.8, height = 0.75),
              text = list(c(rotulos, extra$rotulo), cex = 0.95))
    modifyList(k, list(...))
}

contorno <- function(bordes, relleno = NA, ...) for (b in bordes) for (a in b$anillos) {
    m <- matrix(unlist(a), ncol = 2, byrow = TRUE)
    panel.polygon(m[, 1], m[, 2], col = relleno, ...)
}

t1 <- function() {
    e <- leer("espaciotemporal.json")
    bordes <- leer("contornos_ccaa.json")
    d <- data.frame(mes = unlist(e$mes_cuadro$mes), x = unlist(e$mes_cuadro$x), y = unlist(e$mes_cuadro$y), n = unlist(e$mes_cuadro$n))
    stopifnot(sum(d$n) == e$igniciones, all(d$mes %in% 1:12))
    total <- tapply(d$n, factor(d$mes, 1:12), sum)
    d$panel <- factor(d$mes, 1:12, sprintf("%s (%s)", MESES, format(total, big.mark = ".", decimal.mark = ",", trim = TRUE)))
    cortes <- c(1, 3, 6, 11, 26, Inf)
    rot <- c("1 o 2", "3 a 5", "6 a 10", "11 a 25", "más de 25")
    col <- NARANJAS(length(rot))
    xy <- do.call(rbind, lapply(bordes, function(b) do.call(rbind, lapply(b$anillos, function(a) matrix(unlist(a), ncol = 2, byrow = TRUE)))))
    lim <- function(v) range(v) + c(-25, 25)
    medio <- e$cuadro_km / 2
    g <- xyplot(y ~ x | panel, data = d, layout = c(4, 3), as.table = TRUE, aspect = "iso", between = list(x = 0.3, y = 0.3),
                xlim = lim(xy[, 1]), ylim = lim(xy[, 2]), scales = list(draw = FALSE), xlab = NULL, ylab = NULL, subscripts = TRUE,
                key = tramos(cortes, col, rot, title = "", space = "bottom"), par.settings = con(clip = list(panel = "on")),
                panel = function(x, y, subscripts, ...) {
                    contorno(bordes, "#f3f2ee", border = "transparent")
                    panel.rect(x - medio, y - medio, x + medio, y + medio, border = NA, col = col[findInterval(d$n[subscripts], cortes)])
                    contorno(bordes, border = TINTA2, lwd = 0.4)
                })
    guardar("t1_igniciones_por_mes", 6.5, 4.85, function() print(g))
}

t2 <- function() {
    e <- leer("espaciotemporal.json")
    lat <- unlist(e$latitudes)
    m <- do.call(rbind, lapply(e$decena_latitud_por_1000_km2, unlist))
    stopifnot(dim(m) == c(length(lat), 36))
    d <- expand.grid(lat = lat + 0.25, decena = 1:36)
    d$v <- as.vector(m)
    cortes <- c(0, 0.5, 1, 2, 4, 8, 16, Inf)
    rot <- c("< 0,5", "0,5 a 1", "1 a 2", "2 a 4", "4 a 8", "8 a 16", "> 16")
    col <- NARANJAS(length(rot))
    inicio <- c(1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335)
    ejey <- list(at = 36:44, labels = paste0(36:44, "° N"))
    izq <- xyplot(lat ~ decena | factor("Igniciones de 2012–2024 por 1.000 km²"), data = d, xlim = c(0, 366), ylim = c(36, 44),
                  xlab = NULL, ylab = "Latitud", scales = list(x = list(at = inicio + 15, labels = toupper(substr(MESES, 1, 1)), tck = 0), y = ejey),
                  key = tramos(cortes, col, rot, columns = 4), par.settings = con(clip = list(panel = "on")),
                  panel = function(x, y, ...) {
                      panel.rect(10 * (x - 1), y - 0.25, ifelse(x == 36, 366, 10 * x), y + 0.25, border = NA, col = col[findInterval(d$v, cortes)])
                      panel.abline(v = inicio[-1] - 1, col = "white", lwd = 0.5)
                  })
    minimo <- 20
    q <- do.call(rbind, lapply(e$deteccion_mes_latitud, as.data.frame))
    stopifnot(sum(q$igniciones) == e$igniciones_prueba)
    q$pct <- ifelse(q$igniciones >= minimo, 100 * q$detectadas / q$igniciones, NA)
    cp <- c(0, 20, 40, 60, 80, 100.1)
    rp <- c("< 20", "20 a 40", "40 a 60", "60 a 80", "> 80")
    cb <- AZULES(length(rp))
    der <- xyplot(lat ~ mes | factor("Detectadas en 2023–2024 (%)"), data = q, xlim = c(0.5, 12.5), ylim = c(36, 44), xlab = NULL, ylab = NULL,
                  scales = list(x = list(at = 1:12, labels = toupper(substr(MESES, 1, 1)), tck = 0), y = ejey),
                  key = tramos(cp, cb, rp, list(color = "#f0efeb", rotulo = sprintf("< %d casos", minimo)), columns = 3),
                  par.settings = con(clip = list(panel = "on")),
                  panel = function(x, y, ...) {
                      hay <- !is.na(q$pct)
                      k <- findInterval(q$pct, cp)
                      panel.rect(x - 0.5, y, x + 0.5, y + 1, border = "white", lwd = 0.8, col = ifelse(hay, cb[k], "#f0efeb"))
                      panel.text(x[hay], y[hay] + 0.5, coma(q$pct[hay], 0), cex = 0.85, col = ifelse(k[hay] >= 3, "white", TINTA))
                  })
    guardar("t2_hovmoller_igniciones", 6.6, 3.5, function() {
        print(izq, position = c(0, 0, 0.52, 1), more = TRUE)
        print(der, position = c(0.52, 0, 1, 1))
    })
}

t3 <- function() {
    inc <- leer("espaciotemporal.json", "incendios")
    lado <- length(inc[[1]]$p)
    d <- do.call(rbind, lapply(seq_along(inc), function(k) {
        f <- inc[[k]]
        mat <- function(z) as.vector(t(do.call(rbind, lapply(z, unlist))))
        data.frame(k, x = rep(seq_len(lado), lado), y = rep(seq_len(lado), each = lado), p = mat(f$p), arde = mat(f$arde) == 1,
                   evaluada = mat(f$evaluada) == 1)
    }))
    nuevas <- sapply(inc, function(f) f$nuevas)
    stopifnot(tapply(d$arde, d$k, sum) == nuevas)
    cortes <- c(0, 0.01, 0.05, 0.1, 0.2, 0.4, 1.01)
    rot <- c("< 1 %", "1 a 5 %", "5 a 10 %", "10 a 20 %", "20 a 40 %", "> 40 %")
    col <- c("#ffffff", NARANJAS(length(rot) - 1))
    titulos <- sprintf("%d celdas nuevas", nuevas)
    g <- xyplot(y ~ x | factor(k), data = d, layout = c(3, 2), as.table = TRUE, aspect = 1, between = list(x = 0.5, y = 0.5),
                xlim = c(0.5, lado + 0.5), ylim = c(lado + 0.5, 0.5), scales = list(draw = FALSE), xlab = NULL, ylab = NULL, subscripts = TRUE,
                strip = strip.custom(factor.levels = titulos), par.settings = con(clip = list(panel = "on")),
                key = tramos(cortes, col, rot, list(color = "#c9c7c0", rotulo = "no se evalúa"), columns = 4),
                panel = function(x, y, subscripts, ...) {
                    s <- d[subscripts, ]
                    panel.rect(x - 0.5, y - 0.5, x + 0.5, y + 0.5, border = NA, col = ifelse(s$evaluada, col[findInterval(s$p, cortes)], "#c9c7c0"))
                    # borde de las celdas que ardieron al dia siguiente: solo los lados que dan fuera
                    z <- matrix(FALSE, lado + 2, lado + 2)
                    a <- s[s$arde, ]
                    z[cbind(a$x + 1, a$y + 1)] <- TRUE
                    for (q in list(c(-1, 0), c(1, 0), c(0, -1), c(0, 1))) {
                        fuera <- a[!z[cbind(a$x + 1 + q[1], a$y + 1 + q[2])], ]
                        if (nrow(fuera)) panel.segments(fuera$x + q[1] / 2 - abs(q[2]) / 2, fuera$y + q[2] / 2 - abs(q[1]) / 2,
                                                        fuera$x + q[1] / 2 + abs(q[2]) / 2, fuera$y + q[2] / 2 + abs(q[1]) / 2, col = AZUL, lwd = 1.9)
                    }
                })
    guardar("t3_propagacion_mapas", 6.3, 4.9, function() print(g))
}

# ---------------------------------------------------------------------------

todas <- list(r1 = r1, r2 = r2, r3 = r3, r4 = r4, r5 = r5, d4 = d4, t1 = t1, t2 = t2, t3 = t3)
pedidas <- commandArgs(TRUE)
for (n in if (length(pedidas)) pedidas else names(todas)) todas[[n]]()
