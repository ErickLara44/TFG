"use client";

import { useEffect, useState } from "react";
import { FECHA_MIN, fechaMaxima } from "@/lib/api";
import { coordenadaDesde, numero } from "@/lib/formato";

interface ConsultaProps {
    fecha: string;
    onFecha: (fecha: string) => void;
    punto: { lat: number; lon: number } | null;
    onPunto: (lat: number, lon: number) => void;
}

/**
 * Fecha y coordenadas: lo que fija la consulta.
 *
 * La fecha es el dia PARA EL QUE se predice. El selector llega hasta mañana:
 * el modelo predice el dia siguiente al ultimo con datos, y ese es hoy. Hasta
 * la fecha objetivo 01-01-2025 (cuya ventana acaba el 31-12-2024, el ultimo dia
 * del cubo) la API responde con el datacubo; despues, con datos en vivo, y el
 * collar dice con cual de las dos.
 */
export default function Consulta({ fecha, onFecha, punto, onPunto }: ConsultaProps) {
    const [lat, setLat] = useState("");
    const [lon, setLon] = useState("");

    // El click en el mapa es la via principal; los campos le siguen.
    useEffect(() => {
        if (!punto) return;
        setLat(numero(punto.lat, 4));
        setLon(numero(punto.lon, 4));
    }, [punto]);

    function enviar(evento: React.FormEvent) {
        evento.preventDefault();
        const valorLat = coordenadaDesde(lat);
        const valorLon = coordenadaDesde(lon);
        if (valorLat === null || valorLon === null) return;
        onPunto(valorLat, valorLon);
    }

    return (
        <form className="bloque" onSubmit={enviar}>
            <label className="consulta-fila">
                <span className="pareja-nombre">fecha</span>
                <input
                    className="campo"
                    type="date"
                    value={fecha}
                    min={FECHA_MIN}
                    max={fechaMaxima()}
                    onChange={(e) => {
                        // Al borrar el campo el navegador manda "": no es una fecha.
                        if (e.target.value) onFecha(e.target.value);
                    }}
                />
            </label>

            <div className="consulta-fila">
                <span className="pareja-nombre">celda</span>
                <div className="consulta-coords">
                    <input
                        className="campo"
                        inputMode="decimal"
                        aria-label="latitud"
                        value={lat}
                        onChange={(e) => setLat(e.target.value)}
                    />
                    <input
                        className="campo"
                        inputMode="decimal"
                        aria-label="longitud"
                        value={lon}
                        onChange={(e) => setLon(e.target.value)}
                    />
                </div>
            </div>

            {/* El envio va por Enter; el boton existe para que el formulario
                sea usable con teclado y lector de pantalla. */}
            <button className="accion" type="submit">
                consultar
            </button>
        </form>
    );
}
