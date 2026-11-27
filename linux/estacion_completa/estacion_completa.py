"""
estacion_completa.py
Paso 26: estacion completa en el PC. Une la balanza, las luces y las dos camaras.

Flujo:
  1. Espera a que la balanza (UNO Q) pese la probeta (estado 3).
  2. Conecta las dos camaras (solo con la primera probeta) y da tiempo para
     configurar EV, WB y AF. Se pulsa ENTER en la ventana del video para seguir.
  3. Busca la luz de cada camara: la sube de a poco hasta que el modelo ve la cara bien.
  4. Mide con las dos camaras y calcula volumen y densidad con la masa de la balanza.
  5. Apaga las luces, espera a que retires la probeta y queda lista para la siguiente.

Teclas (ventana del video activa):
  ENTER : terminar la configuracion de camaras (solo con la primera probeta)
  Q     : terminar y ver el resumen
"""
import json
import os
import time
import traceback
import urllib.request

import cv2
import numpy as np

import medir_dos_camaras_modelo as md
import medir_con_modelo as mc
import probar_modelo_vivo as pm
from camara import cargar_configuracion

# IP de la UNO Q en la red. Si cambia, actualiza esta linea.
ESTACION = "http://10.12.2.202:8000"

# True = el programa decide las luces. False = luces siempre apagadas (solo luz del cuarto)
LUCES_AUTOMATICAS = True

# Busqueda de luz: se sube de a PASO_LUZ % y en cada nivel el modelo mira unos cuadros.
# Se queda en el primer nivel donde ve la cara completa y quieta.
PASO_LUZ = 10              # % que sube la luz en cada intento
ESPERA_LUZ = 1.0           # s para que la camara vea el cambio de luz
CUADROS_EVALUACION = 12    # cuadros que se evaluan en cada nivel de luz (el disparador pide 10 seguidos)
LUZ_CONFIGURACION = 50     # % de luz mientras configuras EV, WB y AF (y primer nivel que se prueba)
REAJUSTE_SIN_MEDIR = 25.0  # s sin medir (camara sin medicion) antes de buscar otra luz
AVISO_SIN_MEDIR = 10.0     # s sin medir para imprimir el diagnostico
REVISION_BALANZA = 2.0     # s entre revisiones de la balanza durante la medicion
VENTANA = "Estacion completa"


# ------------------------------------------------------------ estacion (UNO Q)
def pedir(ruta):
    with urllib.request.urlopen(ESTACION + ruta, timeout=5) as respuesta:
        return json.loads(respuesta.read().decode("utf-8"))


def leer_estado():
    """Devuelve (estado, masa) de la balanza, o (None, None) si no hay conexion."""
    try:
        datos = pedir("/estado")
        return datos["estado"], datos["masa"]
    except Exception:
        return None, None


def poner_luz(grupo, pct):
    try:
        pedir("/luz?grupo=" + grupo + "&pct=" + str(int(pct)))
    except Exception as error:
        print("  AVISO: no pude cambiar la luz de", grupo, "->", error)


# ------------------------------------------------------------ interfaz
# Mientras se busca la luz se sigue mostrando el video en vivo de las dos camaras
vista_viva = {"estaciones": None, "texto": ""}


def esperar(segundos):
    """Espera sin congelar la ventana: si hay camaras activas, muestra su video en vivo."""
    t0 = time.time()
    while time.time() - t0 < segundos:
        estaciones = vista_viva["estaciones"]
        if estaciones:
            paneles = []
            for e in estaciones:
                frame, _n = e.lector.ultimo()
                if frame is None:
                    break
                paneles.append(e.panel(frame))
            if len(paneles) == len(estaciones):
                cv2.imshow(VENTANA, np.vstack([np.hstack(paneles),
                                               md.barra(vista_viva["texto"], "Q = terminar")]))
        cv2.waitKey(30)


def mostrar_mensaje(texto1, texto2=""):
    """Muestra un mensaje en la ventana. Devuelve True si se pulso Q."""
    cv2.imshow(VENTANA, md.barra(texto1, texto2))
    return (cv2.waitKey(30) & 0xFF) == ord("q")


# ------------------------------------------------------------ luces
def brillo(frame):
    """Brillo promedio (gris, 0 a 255) de un cuadro. Solo se usa para informar."""
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def evaluar(e):
    """Mira unos cuadros con el modelo y dice si el nivel de luz sirve para medir.
    Imita al disparador de medicion: este necesita CUADROS_ESTABLES cuadros SEGUIDOS
    donde la cara se ve y ninguna esquina salta mas de MOVIMIENTO_MAXIMO. Un solo
    salto reinicia la cuenta, asi que aqui se cuenta la racha mas larga de cuadros
    quietos seguidos. Devuelve (buena, puntaje, cuadros_validos, racha)."""
    quads = []                      # un q por cuadro, o None si no vio la cara
    for _ in range(CUADROS_EVALUACION):
        q = None
        frame, _n = e.lector.ultimo()
        if frame is not None:
            mask = pm.predecir(e.sesion, e.entrada, frame)
            contorno, mask = pm.mayor_region(mask)
            e.q = None
            e.mask = mask
            if contorno is not None:
                area = cv2.contourArea(contorno)
                if area >= pm.AREA_MINIMA * frame.shape[0] * frame.shape[1]:
                    q, _r = pm.cuadrilatero(contorno)
                    e.q = q
        quads.append(q)
        esperar(0.1)

    validos = sum(1 for q in quads if q is not None)
    racha = 0
    mejor_racha = 0
    anterior = None
    for q in quads:
        if q is None:
            racha = 0
        elif anterior is not None and float(np.abs(q - anterior).max()) <= mc.MOVIMIENTO_MAXIMO:
            racha += 1
        else:
            racha = 1
        anterior = q
        mejor_racha = max(mejor_racha, racha)
    buena = mejor_racha >= mc.CUADROS_ESTABLES
    puntaje = mejor_racha / CUADROS_EVALUACION
    return buena, puntaje, validos, mejor_racha


def ajustar_luz(e, pct_anterior=None, malos=None):
    """Busca la luz del grupo de la camara: sube de a PASO_LUZ % hasta que el modelo
    ve la cara bien. Si hay un valor de la probeta anterior, prueba ese primero.
    'malos' es el conjunto de niveles que ya no sirvieron con esta probeta (no se vuelven
    a probar); aqui se le agregan los que fallen. Si ningun nivel sirve, deja el que
    mejor puntaje dio. Devuelve el % elegido."""
    grupo = e.nombre_corto          # iphone15 o iphone11, igual que en la UNO Q

    def probar(pct):
        vista_viva["texto"] = "Buscando luz: %s al %d %%" % (e.nombre, pct)
        e.estado = "LUZ %d %%" % pct
        poner_luz(grupo, pct)
        esperar(ESPERA_LUZ)
        buena, puntaje, validos, racha = evaluar(e)
        frame, _n = e.lector.ultimo()
        b = brillo(frame) if frame is not None else 0.0
        print("  %s: luz %3d %% | cara en %d/%d cuadros | racha quieta %d (necesita %d) | brillo %.0f%s"
              % (e.nombre, pct, validos, CUADROS_EVALUACION, racha, mc.CUADROS_ESTABLES, b,
                 "  -> BUENA" if buena else ""))
        return buena, puntaje

    if malos is None:
        malos = set()
    if len(malos) >= len(range(0, 101, PASO_LUZ)):
        malos.clear()               # todos fallaron: se vuelve a empezar
    if pct_anterior is not None and pct_anterior not in malos:
        buena, _p = probar(pct_anterior)
        if buena:
            return pct_anterior
        malos.add(pct_anterior)
        print("  %s: la luz anterior ya no sirve, se busca de nuevo" % e.nombre)

    mejor_pct, mejor_puntaje = 0, -1.0
    for pct in range(0, 101, PASO_LUZ):
        if pct == pct_anterior or pct in malos:
            continue
        buena, puntaje = probar(pct)
        if buena:
            return pct
        malos.add(pct)
        if puntaje > mejor_puntaje:
            mejor_pct, mejor_puntaje = pct, puntaje
    print("  AVISO: %s no vio la cara bien con ningun nivel de luz; usa %d %%"
          % (e.nombre, mejor_pct))
    poner_luz(grupo, mejor_pct)
    return mejor_pct


# ------------------------------------------------------------ balanza
def esperar_masa(con_ventana):
    """Espera a que la balanza termine de pesar. Devuelve la masa en g, o None si se pulso Q.
    Con la primera probeta todavia no hay ventana de video: se espera en la consola."""
    ultimo = None
    sin_conexion = False
    nombres = {0: "armando balanza (no toques la plataforma)",
               1: "balanza lista, pon la probeta",
               2: "pesando...",
               3: "peso listo"}
    print("\nEsperando la probeta en la balanza...")
    while True:
        estado, masa = leer_estado()
        if estado is None:
            if not sin_conexion:
                print("  Sin conexion con la estacion, reintentando...")
                sin_conexion = True
        else:
            sin_conexion = False
            if estado != ultimo:
                print("  Balanza:", nombres.get(estado, estado))
                ultimo = estado
            if estado == 3 and masa is not None and masa > 0:
                return masa
        if con_ventana:
            if mostrar_mensaje("Esperando la probeta en la balanza...", "Q = terminar"):
                return None
        else:
            time.sleep(0.3)


def esperar_retiro():
    """Espera a que la probeta se retire de la balanza. Devuelve True si se pulso Q."""
    print("Retira la probeta para medir otra.")
    while True:
        estado, _ = leer_estado()
        if estado is not None and estado != 3:
            return False
        if mostrar_mensaje("Retira la probeta de la balanza", "Q = terminar"):
            return True


# ------------------------------------------------------------ reconexion
def conectar_sin_preguntar(config, clave, sesion, entrada):
    """Igual que md.conectar pero usa la IP que ya quedo en config, sin preguntar."""
    from camara import CamaraIP
    datos = config[clave]
    cam = CamaraIP(datos)
    print("Conectando con %s (%s) ..." % (datos["nombre"], cam.base_url))
    cam.iniciar_sesion()
    return md.Estacion(cam, datos, sesion, entrada)


def reconectar(config, claves, sesion, entrada):
    """Reintenta sin parar hasta conectar las dos camaras.
    Devuelve la lista de estaciones, o None si se pulso Q."""
    while True:
        estaciones = []
        try:
            for clave in claves[:2]:
                estaciones.append(conectar_sin_preguntar(config, clave, sesion, entrada))
            for e in estaciones:
                e.abrir()
            return estaciones
        except Exception as error:
            print("  No pude conectar las camaras:", error)
            for e in estaciones:
                e.cerrar()
            print("  Reintentando en 3 s... (Q = terminar)")
            for _ in range(100):
                if mostrar_mensaje("Reconectando las camaras...", "Q = terminar"):
                    return None


# ------------------------------------------------------------ medicion
def medir_probeta(estaciones, masa, memoria_luz):
    """Ajusta luces, mide con las dos camaras y apaga las luces.
    Devuelve (resultado, salir). resultado es None si no se logro medir."""
    e1, e2 = estaciones
    for e in estaciones:
        e.disp = mc.Disparador()      # disparador nuevo para la probeta nueva
        e.nueva = False
        e.ultima = None
        e.estado = "ESPERANDO"

    luces = {}
    malos = {e.nombre: set() for e in estaciones}    # niveles que no sirvieron con esta probeta
    if LUCES_AUTOMATICAS:
        for e in estaciones:
            poner_luz(e.nombre_corto, memoria_luz.get(e.nombre, LUZ_CONFIGURACION))
    else:
        poner_luz("todas", 0)
    vista_viva["estaciones"] = estaciones
    if LUCES_AUTOMATICAS:
        print("Buscando la mejor luz para cada camara...")
        for e in estaciones:
            luces[e.nombre] = ajustar_luz(e, memoria_luz.get(e.nombre, LUZ_CONFIGURACION),
                                          malos[e.nombre])
            memoria_luz[e.nombre] = luces[e.nombre]
        print("Luz elegida: " + "  ".join("%s %d %%" % (n, p) for n, p in luces.items()))
    else:
        print("Luces automaticas desactivadas, solo luz del cuarto.")
        for e in estaciones:
            luces[e.nombre] = 0

    vista_viva["estaciones"] = None
    print("Midiendo...")
    resultado = None
    salir = False
    t_inicio = time.time()
    t_aviso = t_inicio
    t_reajuste = t_inicio
    foto_guardada = False
    t_balanza = time.time()
    while True:
        # si retiran la probeta antes de medir, se cancela y se espera la siguiente
        if time.time() - t_balanza > REVISION_BALANZA:
            t_balanza = time.time()
            estado, _ = leer_estado()
            if estado is not None and estado != 3:
                print("Probeta retirada antes de medir, se cancela.")
                break
        f1 = e1.procesar()
        f2 = e2.procesar()
        if f1 is None or f2 is None:
            for e in estaciones:
                if not e.lector.vivo:
                    raise ConnectionError("Se perdio la conexion con " + e.nombre)
            time.sleep(0.01)
            continue

        # si una camara no logra estabilizar con esta luz, se prueba otra distinta
        if LUCES_AUTOMATICAS and time.time() - t_reajuste > REAJUSTE_SIN_MEDIR:
            atascadas = [e for e in estaciones if e.ultima is None]
            if atascadas:
                print("  No logro estabilizar en %d s, se busca otra luz." % REAJUSTE_SIN_MEDIR)
                vista_viva["estaciones"] = estaciones
                for e in atascadas:
                    malos[e.nombre].add(luces[e.nombre])      # fallo al medir
                    luces[e.nombre] = ajustar_luz(e, None, malos[e.nombre])
                    memoria_luz[e.nombre] = luces[e.nombre]
                    e.disp = mc.Disparador()
                vista_viva["estaciones"] = None
                print("Luz elegida: " + "  ".join("%s %d %%" % (n, p) for n, p in luces.items()))
            t_reajuste = time.time()
            t_aviso = time.time()
            continue

        # diagnostico: si pasa tiempo sin medir, se imprime lo que ve cada camara
        if time.time() - t_aviso > AVISO_SIN_MEDIR:
            t_aviso = time.time()
            print("  Sin medir hace %d s:" % (time.time() - t_inicio))
            for e, f in ((e1, f1), (e2, f2)):
                g = brillo(f)
                print("    %s: %s | brillo %.1f | luz %d %%"
                      % (e.nombre, e.estado, g, luces[e.nombre]))
            if not foto_guardada:
                foto_guardada = True
                for e, f in ((e1, f1), (e2, f2)):
                    ruta = os.path.join(mc.CARPETA_SALIDA, "sin_medir_%s.jpg" % e.nombre_corto)
                    os.makedirs(mc.CARPETA_SALIDA, exist_ok=True)
                    cv2.imwrite(ruta, f)
                print("  Guarde una foto de cada camara en", mc.CARPETA_SALIDA)

        par = md.emparejar(e1, e2, time.time())
        if par is not None:
            resultado = md.volumen_y_densidad(par[0], par[1], masa)
            md.guardar_csv(e1, e2, resultado, round(masa, 2))
            break

        t1 = "Masa %.2f g   Midiendo con las dos camaras" % masa
        t2 = "%.0f + %.0f ms   Q = terminar" % (e1.ms, e2.ms)
        cv2.imshow(VENTANA, np.vstack([np.hstack([e1.panel(f1), e2.panel(f2)]),
                                       md.barra(t1, t2)]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            salir = True
            break

    poner_luz("todas", 0)
    return resultado, salir


def main():
    if not os.path.exists(pm.RUTA_MODELO):
        print("No encuentro", pm.RUTA_MODELO)
        return

    estado, masa = leer_estado()
    if estado is None:
        print("No pude conectar con la estacion en", ESTACION)
        print("Revisa que estacion_balsa este corriendo en App Lab y la IP de la UNO Q.")
        return
    print("Estacion conectada. Balanza en estado", estado)
    poner_luz("todas", 0)

    sesion, entrada = pm.cargar_modelo()
    config = cargar_configuracion()
    claves = list(config.keys())
    print("Camara 1 =", config[claves[0]]["nombre"], "| Camara 2 =", config[claves[1]]["nombre"])

    estaciones = []
    registros = []
    primera_vez = True
    memoria_luz = {}
    try:
        while True:
            masa = esperar_masa(len(estaciones) > 0)
            if masa is None:
                break
            print("Masa de la balanza: %.2f g" % masa)

            try:
                if not estaciones:
                    if primera_vez:
                        for clave in claves[:2]:
                            estaciones.append(md.conectar(config, clave, sesion, entrada))
                        for e in estaciones:
                            e.abrir()
                        primera_vez = False
                    else:
                        estaciones = reconectar(config, claves, sesion, entrada)
                        if estaciones is None:
                            estaciones = []
                            break
                    if LUCES_AUTOMATICAS:
                        print("Luces al %d %% para configurar." % LUZ_CONFIGURACION)
                        poner_luz("todas", LUZ_CONFIGURACION)
                    print("Conectadas. Fija EV, WB y AF y pulsa ENTER en la ventana del video.")
                    if not md.configurar(estaciones, VENTANA):
                        break

                resultado, salir = medir_probeta(estaciones, masa, memoria_luz)
            except Exception:
                # cualquier falla (camara caida, red, etc.): se muestra y se reconecta.
                # El programa no termina solo, solo con Q.
                traceback.print_exc()
                print("Se reconectan las camaras y se sigue con la misma probeta.")
                poner_luz("todas", 0)
                for e in estaciones:
                    e.cerrar()
                estaciones = []
                time.sleep(3)
                continue

            if resultado is not None:
                registros.append(resultado)
                print("Medicion %d: masa %.2f g  volumen %.2f cm3  densidad %.4f g/cm3"
                      % (len(registros), masa, resultado["volumen_cm3"], resultado["densidad"]))
                if resultado["dif_compartida"] > md.DIF_COMPARTIDA_MAX:
                    print("  AVISO: las dos caras no comparten una medida parecida "
                          "(%.1f %% de diferencia). Revisa la probeta."
                          % (100 * resultado["dif_compartida"]))
            if salir:
                break
            if esperar_retiro():
                break
    except KeyboardInterrupt:
        print("Terminado con Ctrl+C")
    finally:
        poner_luz("todas", 0)
        for e in estaciones:
            e.cerrar()
        cv2.destroyAllWindows()
        md.resumen(registros, True)


if __name__ == "__main__":
    main()
