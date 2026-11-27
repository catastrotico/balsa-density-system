estacion_web.py y web/index.html: tablero web de supervisión. Ejecuta el mismo flujo de estacion_completa.py y publica una página en http://localhost:8080 con resumen del proceso, imagen de las dos cámaras, control de la luz, resultados, tendencias, alarmas y bitácora de eventos.

Sigue principios de ISA-101 (pantallas de operación) e ISA-18.2 (alarmas); no es una certificación. Hay dos roles: el visitante solo ve la pantalla Resumen y el operador ve todas las pantallas, cambia la luz y reconoce alarmas. La clave del operador se crea al arrancar y se guarda en clave_operador.txt, que no se sube al repositorio.

Se probó con una estación simulada; falta una validación larga con el montaje real.
