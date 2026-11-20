"""El endpoint de propagacion se retira hasta que haya un modelo defendible.

Medido en docs/auditoria_propagacion.md, lo que servia hasta hoy:

  - perdia contra copiar el fuego de ayer: IoU 0,2695 contra 0,5523
  - recibia el vector viento girado 180 grados respecto al entrenamiento
  - lo normalizaba con una tabla que no coincide en NINGUNA variable con la
    medida del proyecto (viento: std 5,0 servida contra 1,99 medida)
  - le fabricaba un `fire_state` cuadrado de 5x5 en el centro
  - devolvia ROS = 0 en el 96,3 % de los casos, por restar el radio de ese
    cuadrado inventado

Y desde que `spread_head` devuelve logits, umbralizar su salida a 0,5 ya no
significa "probabilidad 0,5". Servir eso seria mentir con mas precision.
"""
import pytest

from src.api import inference


def test_el_endpoint_de_propagacion_falla_explicitamente():
    """Un error que se ve, no un `DUMMY` que sigue respondiendo.

    inference.py:150 atrapaba cualquier fallo de carga y asignaba
    `__spread_model = "DUMMY"`, de modo que el endpoint seguia vivo devolviendo
    un dict de error indistinguible de un fallo de red.
    """
    with pytest.raises(RuntimeError) as e:
        inference.get_spread_model()

    mensaje = str(e.value)
    assert "auditoria_propagacion" in mensaje, "el error debe decir DONDE esta el porque"
    assert "0,2695" in mensaje or "0.2695" in mensaje, "y traer el numero que lo justifica"


def test_no_queda_ningun_camino_que_sirva_el_checkpoint_heredado():
    """La retirada no vale si otro camino lo carga por detras."""
    with pytest.raises(RuntimeError):
        inference.get_spread_model()


def test_el_endpoint_contesta_la_retirada_sin_pedir_meteorologia(monkeypatch):
    """Con la meteo caida o incompleta no puede acabar en un 500: la retirada
    se contesta antes de pedir nada."""
    import asyncio

    from src.api import main

    llamadas = []

    async def _no_debe_llamarse(*args, **kwargs):
        llamadas.append(args)
        raise AssertionError("no se debe pedir meteorologia")

    monkeypatch.setattr(main, "get_spread_tensor_for_point", _no_debe_llamarse)
    req = main.SpreadRequest(lat=40.0, lon=-3.7, date="2024-08-15")
    respuesta = asyncio.run(main.spread(req))

    assert llamadas == []
    assert "auditoria_propagacion" in respuesta["error"]
    assert respuesta["error"] == _mensaje_de_retirada()


def _mensaje_de_retirada():
    with pytest.raises(RuntimeError) as e:
        inference.get_spread_model()
    return str(e.value)
