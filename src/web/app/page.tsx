"use client";

import dynamic from "next/dynamic";

/**
 * Toda la interfaz se monta en el navegador, nunca en el servidor.
 *
 * Dos motivos. Leaflet toca `window` al importarse. Y la fecha inicial es la
 * de hoy: prerenderizada, quedaria fijada al dia en que se construyo la pagina
 * y no coincidiria con la del navegador al hidratar.
 */
const Tablero = dynamic(() => import("@/components/Tablero"), {
    ssr: false,
    loading: () => <main className="tablero" />,
});

export default function Pagina() {
    return <Tablero />;
}
