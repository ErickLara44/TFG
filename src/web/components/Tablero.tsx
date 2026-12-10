"use client";

import { useEffect, useRef, useState } from "react";
import Collar from "@/components/Collar";
import MapaContainer from "@/components/MapaContainer";
import {
    consultarAlrededor,
    consultarIgnicion,
    fechaDeHoy,
    idDePestanya,
    type Alrededor,
    type Ignicion,
} from "@/lib/api";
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
    const [alrededor, setAlrededor] = useState<Alrededor | null>(null);
    const [calculandoAlrededor, setCalculandoAlrededor] = useState(false);
    const [avisoAlrededor, setAvisoAlrededor] = useState<string | null>(null);

    // Dos clicks seguidos en el mapa lanzan dos peticiones; la primera puede
    // volver despues de la segunda y pisar el resultado bueno. El contador
    // descarta las respuestas que ya no corresponden a la consulta vigente.
    const consultaVigente = useRef(0);

    // La API deja a medias el cuadrado anterior de esta pestaña cuando llega
    // otro; para no tocar el de otras pestañas, cada una manda el suyo.
    const [pestanya] = useState(idDePestanya);

    /**
     * La celda y su cuadrado de alrededor se piden a la vez: el cuadrado
     * tarda unos segundos más y así no espera a la celda. Se pinta solo si
     * la celda fue bien (si la celda da un aviso, el cuadrado no se mira) y
     * solo si sigue siendo la consulta vigente.
     */
    async function consultar(lat: number, lon: number, cuando: string) {
        const mia = ++consultaVigente.current;
        setPunto({ lat, lon });
        setIgnicion(null);
        setAviso(null);
        setConsultando(true);
        setAlrededor(null);
        setAvisoAlrededor(null);
        setCalculandoAlrededor(true);

        const pedidaCelda = consultarIgnicion(lat, lon, cuando);
        const pedidoCuadrado = consultarAlrededor(lat, lon, cuando, pestanya);

        const respuesta = await pedidaCelda;
        if (mia !== consultaVigente.current) return;

        setConsultando(false);
        if (!respuesta.ok) {
            setAviso(respuesta.aviso);
            setCalculandoAlrededor(false);
            return;
        }
        setIgnicion(respuesta.datos);

        const cuadrado = await pedidoCuadrado;
        if (mia !== consultaVigente.current) return;

        setCalculandoAlrededor(false);
        if (cuadrado.ok) setAlrededor(cuadrado.datos);
        else setAvisoAlrededor(cuadrado.aviso);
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
                alrededor={alrededor}
                calculandoAlrededor={calculandoAlrededor}
                avisoAlrededor={avisoAlrededor}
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
                alrededor={alrededor}
                calculandoAlrededor={calculandoAlrededor}
            />
        </main>
    );
}
