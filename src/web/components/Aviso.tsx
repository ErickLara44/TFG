/**
 * El estado de error, explicito.
 *
 * Sustituye a las dos formas que tenia el frontend de mentir: el `catch` que
 * rellenaba `probability: 0.12, risk_level: "Low"` y lo pintaba como si fuera
 * del modelo, y el objeto `{"error": ...}` con HTTP 200 que entraba en el
 * estado y salia como `undefined%`.
 *
 * No lleva cifra: un aviso no puede parecerse a un resultado. Va en un recuadro
 * con una línea roja a la izquierda.
 */
export default function Aviso({ mensaje }: { mensaje: string }) {
    return (
        <p className="aviso" role="alert">
            {mensaje}
        </p>
    );
}
