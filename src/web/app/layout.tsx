import type { Metadata } from "next";
import { Archivo } from "next/font/google";
import "./globals.css";

/**
 * Una sola familia, con el eje `wdth` usado como significado: ancho normal
 * para las lecturas, condensado (75) para rotulos de margen y metadatos. Es
 * como rotula un mapa -- estrecho donde no cabe.
 *
 * Comprobado el 21-09-2026: Google Fonts sirve Archivo como variable con
 * `font-stretch: 62% 125%`, y next/font la declara con el eje `wdth` (62-125).
 * El plan B de `Archivo` + `Archivo Narrow` como dos familias no hace falta.
 */
const archivo = Archivo({
    subsets: ["latin"],
    axes: ["wdth"],
    variable: "--font-archivo",
    display: "swap",
});

export const metadata: Metadata = {
    title: "IberFire",
    description:
        "Consulta de la probabilidad de ignición que da el modelo de IberFire para una celda de 1 km y un día, con los datos que ha usado.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
    return (
        <html lang="es" className={archivo.variable}>
            <body>{children}</body>
        </html>
    );
}
