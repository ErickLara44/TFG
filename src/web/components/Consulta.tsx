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
 * panel dice con cual de las dos.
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
        <form className="consulta" onSubmit={enviar}>
            <label className="consulta-campo">
                <span className="consulta-etiqueta">Fecha</span>
                <input
                    className="campo"
                    type="date"
                    value={fecha}
                    min={FECHA_MIN}
                    max={fechaMaxima()}
                    onChange={(e) => {
                        if (e.target.value) onFecha(e.target.value);
                    }}
                />
            </label>
            <div className="consulta-coords">
                <label className="consulta-campo">
                    <span className="consulta-etiqueta">Latitud</span>
                    <input
                        className="campo"
                        inputMode="decimal"
                        required
                        value={lat}
                        onChange={(e) => setLat(e.target.value)}
                    />
                </label>
                <label className="consulta-campo">
                    <span className="consulta-etiqueta">Longitud</span>
                    <input
                        className="campo"
                        inputMode="decimal"
                        required
                        value={lon}
                        onChange={(e) => setLon(e.target.value)}
                    />
                </label>
            </div>
            <button className="accion" type="submit">
                Consultar
            </button>
            <p className="consulta-pista">También puedes pinchar en el mapa.</p>
        </form>
    );
}
