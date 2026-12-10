"use client";

import { useEffect, useRef, useState } from "react";
import Collar from "@/components/Collar";
import MapaContainer from "@/components/MapaContainer";
import { consultarIgnicion, fechaDeHoy, type Ignicion } from "@/lib/api";
import { coordenadaDesde } from "@/lib/formato";

/**
 * El único sitio con estado: qué se consulta y qué ha contestado la API.
 *
 * Se carga solo en el navegador (ver app/page.tsx), y por eso puede arrancar
 * con la fecha de hoy y traer Leaflet con un import normal. Con la fecha de
 * hoy la primera consulta va por la ruta en vivo, que no necesita el disco
 * externo.
 */
export default function Tablero() {
    const [fecha, setFecha] = useState(fechaDeHoy);
    const [punto, setPunto] = useState<{ lat: number; lon: number } | null>(null);
    const [ignicion, setIgnicion] = useState<Ignicion | null>(null);
    const [aviso, setAviso] = useState<string | null>(null);
    const [consultando, setConsultando] = useState(false);

    // Dos clicks seguidos en el mapa lanzan dos peticiones; la primera puede
    // volver despues de la segunda y pisar el resultado bueno. El contador
    // descarta las respuestas que ya no corresponden a la consulta vigente.
    const consultaVigente = useRef(0);

    async function consultar(lat: number, lon: number, cuando: string) {
        const mia = ++consultaVigente.current;
        setPunto({ lat, lon });
        setIgnicion(null);
        setAviso(null);
        setConsultando(true);

        const respuesta = await consultarIgnicion(lat, lon, cuando);
        if (mia !== consultaVigente.current) return;

        setConsultando(false);
        if (respuesta.ok) setIgnicion(respuesta.datos);
        else setAviso(respuesta.aviso);
    }

    // Una consulta se puede traer escrita en la dirección:
    // `/?lat=40.2534&lon=-5.14&fecha=2024-08-15`. Sirve para repetir una
    // captura de la memoria con la misma celda y el mismo día, y para pasarle
    // a alguien un caso concreto. Solo se mira al cargar.
    useEffect(() => {
        const pedido = new URLSearchParams(window.location.search);
        const lat = coordenadaDesde(pedido.get("lat") ?? "");
        const lon = coordenadaDesde(pedido.get("lon") ?? "");
        if (lat === null || lon === null) return;
        const dia = pedido.get("fecha") ?? "";
        const cuando = /^\d{4}-\d{2}-\d{2}$/.test(dia) ? dia : fechaDeHoy();
        setFecha(cuando);
        void consultar(lat, lon, cuando);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    function cambiarFecha(nueva: string) {
        setFecha(nueva);
        if (punto) void consultar(punto.lat, punto.lon, nueva);
    }

    return (
        <main className="tablero">
            <Collar
                fecha={fecha}
                onFecha={cambiarFecha}
                punto={punto}
                onPunto={(lat, lon) => void consultar(lat, lon, fecha)}
                ignicion={ignicion}
                aviso={aviso}
                consultando={consultando}
                // El cuadrado se pide en la Tarea 7 del plan del 09-12.
                alrededor={null}
                calculandoAlrededor={false}
                avisoAlrededor={null}
            />
            <MapaContainer
                punto={punto}
                onPunto={(lat, lon) => void consultar(lat, lon, fecha)}
                onIncendio={(incendio) => {
                    // La fecha de inicio pasa al selector, y se consulta con
                    // ella: la ventana acaba la vispera del incendio.
                    setFecha(incendio.inicio);
                    void consultar(incendio.lat, incendio.lon, incendio.inicio);
                }}
                // El cuadrado se pide en la Tarea 7 del plan del 09-12.
                alrededor={null}
                calculandoAlrededor={false}
            />
        </main>
    );
}
