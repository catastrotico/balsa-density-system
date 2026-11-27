# Sistema de estimación de la densidad aparente de madera de balsa

Sistema mecatrónico que mide, sin contacto, las dimensiones de una probeta de madera de balsa con dos celulares como cámaras, la pesa con una celda de carga y calcula su densidad aparente (masa dividida entre volumen). Proyecto Integrador, Ingeniería Mecatrónica, Universidad Santo Tomás Bucaramanga, 2026.

## Cómo funciona

1. La probeta se coloca sobre la plataforma de la celda de carga.
2. Dos celulares (iPhone 15 Pro Max y iPhone 11) con la app DroidCam envían video por WiFi al computador.
3. Un modelo U-Net separa la probeta del fondo en cada imagen y se miden sus dimensiones en centímetros con la calibración de cada cámara.
4. Las medidas de las dos cámaras se combinan en el volumen.
5. El Arduino UNO Q pesa la probeta y controla la iluminación LED. El computador le pide la masa y las luces por WiFi.
6. La densidad se calcula como masa dividida entre volumen.

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| linux/captura | Conexión con las cámaras IP |
| linux/calibracion | Calibración de cámaras (método de Zhang) y ajuste de escala |
| linux/segmentacion | Prueba en vivo del modelo U-Net |
| linux/medicion_dimensional | Medición del ancho y el alto de la cara de la probeta |
| linux/calculo_densidad | Medición con las dos cámaras, volumen y densidad |
| linux/estacion_completa | Programa final: flujo automático con balanza, luces y las dos cámaras |
| linux/interfaz_web | Tablero web de supervisión, con roles de visitante y operador |
| linux/registro | Registro de las mediciones y de los eventos |
| entrenamiento | Cuaderno de Colab que entrena la U-Net y programas para crear el dataset |
| bridge | App del UNO Q en Python: servidor web, balanza y luces por el Bridge |
| stm32 | Sketch del microcontrolador: balanza HX711 e iluminación PCA9685 |
| tests | Programa de prueba de la estación |
| docs | Requisitos, matrices QFD y Pugh, diagramas |

## Requisitos

- Computador con Windows y Python 3.
- Librerías: opencv-python, numpy y onnxruntime.
- Dos celulares con DroidCam, en la misma red WiFi que el computador.
- Arduino UNO Q con App Lab, celda de carga de 1 kg con HX711 y driver PCA9685 con módulo MOSFET y 4 módulos LED.

## Instalación

pip install opencv-python numpy onnxruntime

## Ejecución del lado del computador

Los programas se importan entre sí y leen sus archivos desde su propia carpeta, así que se ejecutan juntos en una carpeta de trabajo. Desde la raíz del repositorio, en CMD:

mkdir trabajo
for /r linux %f in (*.py) do copy "%f" trabajo

Copie también a la carpeta trabajo el modelo unet_balsa.onnx. Luego, dentro de trabajo:

1. python calibrar_stream.py : calibra cada cámara y guarda un archivo .npz. La primera vez se crea config.json, donde se escribe la IP de cada celular.
2. python ajustar_escala_modelo.py : ajusta la escala de cada cámara con una probeta de medidas conocidas.
3. python medir_dos_camaras_modelo.py : mide con las dos cámaras, calcula el volumen y la densidad y guarda un CSV.
4. python estacion_completa.py : flujo automático. Espera la probeta en la balanza, busca la luz de cada cámara, mide y guarda el CSV. Antes, escribir la IP del UNO Q en la variable ESTACION.
5. python estacion_web.py : lo mismo y además el tablero web en http://localhost:8080. Crear la carpeta trabajo\web y copiar allí linux\interfaz_web\web\index.html. Al arrancar imprime la clave de operador, que se guarda en clave_operador.txt.

## Ejecución del lado del UNO Q

1. En App Lab, crear la app estacion_balsa y copiar en ella stm32/celda_carga/sketch.ino, bridge/main.py y bridge/app.yaml.
2. Pulsar Run. La app abre un servidor en el puerto 8000.
3. En el computador, escribir la IP del UNO Q en tests/probar_estacion.py y ejecutarlo para probar las luces y la balanza.

## Estado actual

Hecho: calibración de las dos cámaras, segmentación con U-Net, medición dimensional con dos cámaras, balanza calibrada con la probeta de referencia, control de la iluminación por cámara comunicación de la masa por WiFi, flujo automático completo (estacion_completa.py) con búsqueda de luz por cámara y reconexión, y tablero web de supervisión (estacion_web.py).

Pendiente: guardar la imagen de cada medición, validar con varias probetas y revisar la calibración de la balanza cuando se mueve el montaje.

## Autores

Catalina Alarcón Zabala, Kizzye Vanessa Hidalgo Ariza y Marlon Yesid Rodríguez Mateus.
