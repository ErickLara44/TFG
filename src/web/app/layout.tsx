import type { Metadata } from "next";
import { Source_Sans_3 } from "next/font/google";
import "./globals.css";

/**
 * Source Sans 3, en tres pesos. Sustituye a Archivo (20-11-2026): Erick rechazó
 * el aspecto anterior por oscuro, poco legible y por la fuente. Es una humanista
 * de trazo abierto, pensada para leer texto de interfaz a tamaño de cuerpo.
 */
const fuente = Source_Sans_3({
    subsets: ["latin"],
    weight: ["400", "600", "700"],
    variable: "--font-source",
    display: "swap",
});

export const metadata: Metadata = {
    title: "PIRA",
    description:
        "PIRA (Predicción de Ignición y Riesgo de Avance): el nivel de riesgo de ignición que da el modelo para una celda de 1 km y un día, el de las 11 × 11 celdas de alrededor y los datos que ha usado.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
    return (
        <html lang="es" className={fuente.variable}>
            <body>{children}</body>
        </html>
    );
}
