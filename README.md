# Manual de operación y mantenimiento

Sistema de estimación de densidad aparente de madera balsa por visión artificial y celda de carga.

## 1. Descripción general

El sistema estima la densidad aparente de una probeta de balsa. Pesa la probeta con una celda de carga, la mide con dos iPhone y calcula el volumen con las dimensiones obtenidas. La densidad es la masa dividida entre el volumen.

Tiene dos partes que trabajan juntas:

- La Arduino UNO Q controla la báscula (celda de carga con HX711) y la iluminación (PCA9685 con módulo MOSFET). Responde por WiFi en el puerto 8000.

- El computador corre el programa estacion_web.py. Recibe el video de las dos cámaras, segmenta la cara de la probeta con el modelo U-Net, mide, calcula volumen y densidad, manda a la UNO Q las órdenes de luz y muestra todo en un tablero web.

Cada cámara ve una cara distinta de la probeta. El iPhone 11 ve la cara más grande y el iPhone 15 Pro Max la cara lateral. Las dos comparten una arista, que se promedia para reducir el error.

## 2. Preparación y encendido

Antes de empezar, revisa que el rig esté en su sitio, que los iPhone no se hayan movido y que la plataforma de la báscula esté libre y limpia.

1.  Enciende el interruptor de la fuente de 12 V. De ahí salen las dos ramas con fusible de 1 A y el regulador LM2596, ajustado a 3.3 V, que alimenta el PCA9685 y el HX711.

2.  Después de la fuente, conecta el powerbank a la UNO Q. Va aparte para proteger el microcontrolador de las cargas de 12 V.

3.  Espera a que la UNO Q arranque y se conecte a la red WiFi. Abre Arduino App Lab y pulsa Run en la aplicación estacion_balsa. La aplicación no arranca sola. App Lab también permite probar cada parte por separado.

4.  Anota la IP de la UNO Q. Si cambió respecto a la última vez, actualiza la línea ESTACION del programa. El puerto es el 8000.

5.  Conecta los dos iPhone y el computador a la misma red. Las IP de los iPhone cambian según la red, así que hay que revisarlas siempre. Abre DroidCam en cada iPhone, apaga el flash y anota la IP que muestra.

6.  En el computador, abre la terminal en la carpeta del proyecto y corre python estacion_web.py.

7.  Abre http://localhost:8080 en el navegador. Desde un celular u otro equipo de la red, usa la dirección que imprime la consola. La primera vez, Windows puede preguntar por el firewall: permite redes privadas.

## 3. Procedimiento de calibración

La calibración se hizo una sola vez y se mantiene, porque los iPhone no cambian de posición. Solo hay que repetirla si mueves los celulares o el rig, o si cambias la celda de carga, el módulo HX711 o la alimentación.

### 3.1 Cámaras

1.  Imprime el patrón de ajedrez de 9x6 esquinas internas con cuadros de 2.9 cm y pégalo en una superficie plana.

2.  Con DroidCam abierto, corre calibrar_stream.py para cada cámara. La calibración se hace con cuadros del stream (resolución cercana a 1280x720) y no con fotos nativas, porque la calibración de fotos no se transfiere a la resolución del stream.

3.  Mueve el patrón en distintas posiciones e inclinaciones hasta reunir las capturas que pide el programa. El error de reproyección debe quedar por debajo de 1 px. Se guarda en un archivo `calibracion_stream_<camara>.npz`.

4.  Los iPhone van fijos: el iPhone 15 Pro Max a 30.5 cm de la cara y el iPhone 11 a 36 cm.

5.  Ajusta la escala de cada cámara con ajustar_escala_modelo.py y una probeta de medidas conocidas. El factor queda en `ajuste_escala_<camara>.json`. Los valores actuales son 1.0812 para el iPhone 15 y 1.0525 para el iPhone 11.

### 3.2 Celda de carga

1.  Con la plataforma vacía, deja que el sistema haga la tara automática.

2.  Pon sobre la plataforma la probeta de referencia de 121.62 g.

3.  Ajusta el factor de calibración hasta que la masa leída coincida con la de la balanza de referencia. El factor actual es 705.5 cuentas por gramo, con una plataforma de 336 g. Se obtuvo con el HX711 a 3.3 V, que es la tensión final.

### 3.3 Iluminación

No necesita calibración. El programa busca solo el nivel de luz de cada cámara. Lo único que se configura es qué canales del PCA9685 pertenecen a cada cámara.

## 4. Colocación correcta de las muestras

El rig no tiene tope mecánico, así que la posición depende del cuidado al colocar la probeta. Por eso hay que trabajar con una muestra definida, de dimensiones parecidas a las de la probeta con la que se calibró el sistema (la Probeta_01, de unos 19.4 × 7.65 × 6.98 cm).

1.  Usa probetas limpias, con caras planas y sin astillas en los bordes.

2.  Ponla en el centro de la plataforma, con la cara más grande hacia el iPhone 11 y la cara lateral hacia el iPhone 15 Pro Max.

3.  Alinea la probeta de modo que las dos caras queden de frente a su cámara y sin giros grandes.

4.  Colócala siempre en el mismo lugar, usando como guía la imagen de las cámaras. Sin tope, la posición cambia la medida cerca de un 1 %.

5.  Suéltala con cuidado y no la toques mientras el sistema pesa y mide.

6.  Mantén libre el fondo detrás del rig. Las personas moviéndose detrás pueden impedir que la medición se estabilice.

## 5. Ejecución de la medición

El proceso es automático. No hace falta usar el mouse ni el teclado durante la medición, salvo para bloquear los ajustes de las cámaras al inicio.

1.  La báscula detecta la probeta cuando pesa más de 20 g y espera a que el peso se estabilice.

2.  Con la primera probeta, el programa pide las IP de las cámaras. Escríbelas y se guardan solas en config.json. Se piden cada vez que cambia la red.

3.  Los LED se encienden al 50 %. Con esa luz puesta, bloquea exposición (EV), balance de blancos (WB) y enfoque (AF) en cada iPhone desde DroidCam. Luego pulsa ENTER en la ventana de video.

4.  El programa busca la luz de cada cámara en pasos de 10 %. Se queda en el primer nivel donde ve la cara bien y quieta.

5.  Cuando el modelo ve la probeta quieta durante 10 cuadros seguidos, con saltos de las esquinas de 1.5 px o menos, mide.

6.  Calcula las dimensiones, promedia la arista compartida, obtiene el volumen y calcula la densidad con la masa de la báscula.

7.  Apaga las luces, guarda la medición en el CSV y espera a que retires la probeta. Cuando la retiras, queda lista para la siguiente.

Para terminar el programa, pulsa Q en la ventana de video.

El tablero web muestra en vivo:

- El video de los dos iPhone con la detección de la cara y su estado, por ejemplo Estabilizando o Medido.

- La masa de la báscula y el avance del pesaje.

- Los dos módulos LED, con un deslizador para variar la potencia. El deslizador se bloquea mientras el programa busca la luz y mide. En las demás fases se puede mover.

- La última medición, la estadística y el historial, con descarga del CSV.

El video sale del programa del computador y no directo de los celulares, porque DroidCam solo permite una conexión por cámara. Por eso el tablero solo funciona mientras estacion_web.py está corriendo.

## 6. Interpretación de resultados

Cada medición muestra:

- La masa en gramos, leída por la báscula.

- El volumen en cm³, calculado con las tres dimensiones.

- La densidad aparente en g/cm³.

- La arista compartida promedio y la diferencia entre las dos cámaras sobre esa misma arista. Si la diferencia es grande, la medición es dudosa.

- La calidad de la medición. Si no dice Buena, repite la medición.

Cada medición queda en un archivo CSV. En el tablero web puedes ver la última medición, la media, la desviación estándar, el coeficiente de variación y el historial, y descargar el CSV.

Como referencia, la Probeta_01 de 121.62 g dio una densidad de 0.1165 g/cm³ con una desviación de 0.59 % en 10 mediciones.

## 7. Solución de errores frecuentes

- **El script no abre la cámara o aparece DroidCam is Busy.** Otro cliente tiene tomada la cámara. DroidCam solo permite una conexión por cámara. Cierra pestañas del navegador y programas de Python que apunten a esa cámara. Para comprobarlo, corre curl.exe http://IP:4747/video --max-time 5 en la terminal. Si sigue igual, cierra y vuelve a abrir DroidCam en el iPhone.

- **La cámara no conecta.** La IP del iPhone cambió. Vuelve a abrir DroidCam, mira la IP nueva y escríbela cuando el programa la pida.

- **La estación no responde.** Revisa que la aplicación esté corriendo en App Lab y que la IP de la UNO Q sea la que está en el programa. El puerto 8000 debe estar declarado en app.yaml.

- **La báscula marca cero o no cambia.** El HX711 necesita reiniciarse de forma periódica. Revisa el cableado y reinicia la aplicación en App Lab.

- **El peso no vuelve a cero.** Retira la probeta y espera a que se haga la tara automática. Si se desvía mucho, vuelve a calibrar.

- **Se queda en ESTABILIZANDO.** La cara se mueve entre cuadros. Revisa si hay personas moviéndose detrás de la probeta, si el soporte de algún celular está flojo o si la probeta no está bien apoyada. Cuando mejore la estabilidad, el programa sigue.

- **El modelo no reconoce la cara.** Con luz amarilla fallaba. Con luz blanca funciona. Revisa que los módulos LED sean blancos y que los canales estén bien conectados.

- **La densidad sale rara.** Compara la diferencia de la arista compartida. Si es alta, la probeta está mal colocada o una cámara se movió. Repite la medición.

- **El tablero no abre desde otro equipo.** Revisa que el equipo esté en la misma red y que Windows haya permitido el firewall para redes privadas.

## 8. Recomendaciones de mantenimiento

- Antes de cada sesión, limpia los lentes de los iPhone con un paño de microfibra y la plataforma de la báscula, y retira el polvo y las astillas de balsa.

- Antes de cada sesión, revisa el cableado y los fusibles de 1 A. No muevas cables con el sistema energizado.

- Verifica la calibración con verificar_calibracion.py si mueves los celulares o el rig.

- Comprueba la celda de carga con la probeta patrón si notas que la masa se desvía.

- No conectes 5 V a los pines de la UNO Q. Son de 3.6 V y se dañan.

- Haz respaldo del código, de los archivos de calibración y de los CSV de resultados al terminar cada sesión de pruebas.

- Mantén los iPhone cargados o conectados durante la sesión y evita que se bloqueen o se actualicen.

- Si los módulos LED se calientan, apágalos entre mediciones largas.
