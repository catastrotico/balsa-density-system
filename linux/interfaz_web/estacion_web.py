"""
estacion_web.py  (v2)
Tablero web de la estacion de densidad de madera balsa.

Corre el mismo programa de estacion_completa.py (sin modificarlo) y ademas publica
una pagina en  http://localhost:8080  con pantallas de supervision:
  Resumen, Medicion, Tendencias, Alarmas y Sistema.

Criterios de diseno (principios, no certificacion):
  - ISA-101: fondo gris neutro, color solo para condiciones anormales, jerarquia de pantallas
  - ANSI/ISA-18.2 e IEC 62682: estados de alarma, prioridades, reconocimiento y bitacora
  - ISA-5.1: etiquetas de instrumento (WT-101, QT-201 ...)
  - ISO 8601: marcas de tiempo con zona horaria

Uso (en la carpeta adquisicion_imagenes, en lugar de estacion_completa.py):
    python estacion_web.py

El video sale de este programa y no directo de los celulares porque DroidCam solo
permite una conexion por camara.

Acceso remoto: cualquiera que abra la pagina entra como VISITANTE y solo ve la pantalla
Resumen (sin historial completo, bitacora, configuracion ni descargas).
Para ver el resto, cambiar la luz o reconocer alarmas hay que iniciar sesion como OPERADOR
con una clave.
La clave se toma de la variable de entorno BALSA_CLAVE o del archivo clave_operador.txt
(junto a este programa); si no existe ninguno, se crea con una clave al azar y se imprime.
Para publicar la pagina use un tunel (Cloudflare Tunnel, Tailscale) y no abra puertos
del router.
"""
import csv
import hmac
import json
import os
import secrets
import socket
import threading
import time
from collections import deque
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

import estacion_completa as ec
import medir_dos_camaras_modelo as md

VERSION = "2.2"
PUERTO_WEB = 8080
CARPETA_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

# Los dos modulos LED que quedan al final. Cada uno es el grupo de una camara en la UNO Q:
# el grupo iphone15 es CH1 y CH3 y el grupo iphone11 es CH2 y CH4. Con solo CH2 y CH3
# conectados, cada deslizador mueve un unico modulo.
MODULOS = {
    "iphone15": {"canal": "CH3", "camara": "iPhone 15 Pro Max", "tag_luz": "XC-301",
                 "tag_cam": "QT-201"},
    "iphone11": {"canal": "CH2", "camara": "iPhone 11", "tag_luz": "XC-302",
                 "tag_cam": "QT-202"},
}

# Mientras el programa busca la luz o mide, el control es automatico y la pagina no lo toca
FASES_AUTOMATICAS = ("Buscando luz", "Midiendo")

TIEMPO_CICLO_MAX = 120.0        # s: una medicion que tarda mas genera aviso
TIEMPO_SIN_DETECCION = 15.0     # s sin detectar la probeta en una camara

# ------------------------------------------------------------ alarmas (ISA-18.2)
PRIORIDADES = {0: "Diagnóstico", 1: "Baja", 2: "Media", 3: "Alta", 4: "Crítica"}

# Estados: normal, activa_sin_reconocer, activa_reconocida, normal_sin_reconocer
DEFINICIONES = {
    "AL-BAL-01": dict(tag="WT-101", prioridad=3,
                      texto="Báscula sin comunicación con la UNO Q",
                      consecuencia="No se registra la masa y no se calcula la densidad.",
                      accion="Revisar alimentación y red de la UNO Q y que la app estacion_balsa esté en ejecución."),
    "AL-CAM-15": dict(tag="QT-201", prioridad=3,
                      texto="Cámara iPhone 15 Pro Max desconectada",
                      consecuencia="Sin imagen de esa cámara; la medición no puede completarse.",
                      accion="Revisar DroidCam en el celular y la red. El programa reintenta solo."),
    "AL-CAM-11": dict(tag="QT-202", prioridad=3,
                      texto="Cámara iPhone 11 desconectada",
                      consecuencia="Sin imagen de esa cámara; la medición no puede completarse.",
                      accion="Revisar DroidCam en el celular y la red. El programa reintenta solo."),
    "AL-DET-15": dict(tag="QT-201", prioridad=1,
                      texto="Sin detección de la probeta en iPhone 15 Pro Max",
                      consecuencia="La medición se retrasa hasta que el modelo detecte las caras.",
                      accion="Revisar que la probeta esté a la vista, la luz y que el celular no se mueva."),
    "AL-DET-11": dict(tag="QT-202", prioridad=1,
                      texto="Sin detección de la probeta en iPhone 11",
                      consecuencia="La medición se retrasa hasta que el modelo detecte las caras.",
                      accion="Revisar que la probeta esté a la vista, la luz y que el celular no se mueva."),
    "AL-LUZ-01": dict(tag="XC-301/302", prioridad=2,
                      texto="Fallo al cambiar la iluminación",
                      consecuencia="La luz puede no corresponder al valor mostrado.",
                      accion="Revisar la comunicación con la UNO Q y el módulo PCA9685."),
    "AL-DIF-01": dict(tag="QT-201/202", prioridad=2,
                      texto="Diferencia alta en la arista compartida",
                      consecuencia="La última densidad tiene menor confianza.",
                      accion="Repetir la medición; revisar enfoque, luz y posición de la probeta."),
    "AL-CIC-01": dict(tag="SYS", prioridad=1,
                      texto="Medición sin completar por más de %d s" % int(TIEMPO_CICLO_MAX),
                      consecuencia="Menor cantidad de probetas por hora.",
                      accion="Revisar la detección en ambas cámaras y la estabilidad del montaje."),
}

ALARMAS = {}
for _id, _d in DEFINICIONES.items():
    ALARMAS[_id] = dict(_d, id=_id, estado="normal", t_activa=None, t_reconocida=None,
                        t_normal=None, cuenta=0, valor="")
CONDICION_DESDE = {}

ESTADO = {
    "fase": "Esperando probeta",
    "fase_desde": time.time(),
    "luces": {"iphone15": 0, "iphone11": 0},
    "historial": [],
    "balanza": {"estado": None, "masa": None, "t": 0.0},
    "inicio": time.time(),
}
SERIE_MASA = deque(maxlen=150)
EVENTOS = deque(maxlen=500)
CONTADOR_EVENTO = [0]
CAMARA_VISTA_ALGUNA_VEZ = {}
estaciones_activas = {}          # nombre_corto -> Estacion (la camara conectada)

# ------------------------------------------------------------ acceso (visitante / operador)
DURACION_SESION = 3600           # s sin acciones antes de que la sesion de operador venza
MAX_VIDEOS = 8                   # conexiones de video simultaneas (protege CPU y ancho de banda)
SESIONES = {}                    # token -> instante de vencimiento
INTENTOS = []                    # instantes de intentos fallidos recientes
BLOQUEO = [0.0]                  # instante hasta el que no se aceptan claves
CLAVE_OPERADOR = [""]
videos_abiertos = [0]
candado = threading.RLock()
candado_archivo = threading.Lock()


def ahora_iso():
    """ISO 8601 con zona horaria, milisegundos."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def ruta_bitacora():
    carpeta = os.path.dirname(getattr(md, "RUTA_CSV", "") or "") or os.path.dirname(
        os.path.abspath(__file__))
    return os.path.join(carpeta, "bitacora_eventos.csv")


def preparar_clave():
    """Clave del operador: variable BALSA_CLAVE, archivo clave_operador.txt o una al azar."""
    clave = os.environ.get("BALSA_CLAVE", "").strip()
    origen = "variable de entorno BALSA_CLAVE"
    if not clave:
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clave_operador.txt")
        try:
            with open(ruta, encoding="utf-8") as f:
                clave = f.read().strip()
        except OSError:
            clave = ""
        origen = "archivo " + ruta
        if not clave:
            alfabeto = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
            clave = "".join(secrets.choice(alfabeto) for _ in range(8))
            try:
                with open(ruta, "w", encoding="utf-8") as f:
                    f.write(clave + "\n")
                origen = "archivo nuevo " + ruta
            except OSError:
                origen = "generada solo para esta ejecucion"
    CLAVE_OPERADOR[0] = clave
    if len(clave) < 6:
        print("  AVISO: la clave del operador es corta; use al menos 6 caracteres.")
    return clave, origen


def iniciar_sesion(clave, ip):
    """Devuelve (token, codigo, espera). Tras 5 fallos en 60 s se bloquea el inicio 30 s."""
    ahora = time.time()
    with candado:
        if ahora < BLOQUEO[0]:
            return None, 429, int(BLOQUEO[0] - ahora) + 1
        correcta = CLAVE_OPERADOR[0] != "" and hmac.compare_digest(
            clave.encode("utf-8"), CLAVE_OPERADOR[0].encode("utf-8"))
        if correcta:
            for t in [t for t, exp in SESIONES.items() if exp < ahora]:
                SESIONES.pop(t, None)
            token = secrets.token_urlsafe(24)
            SESIONES[token] = ahora + DURACION_SESION
            del INTENTOS[:]
        else:
            INTENTOS.append(ahora)
            INTENTOS[:] = [t for t in INTENTOS if ahora - t < 60]
            token = None
            if len(INTENTOS) >= 5:
                BLOQUEO[0] = ahora + 30
                del INTENTOS[:]
    if token:
        registrar("Sistema", "Inicio de sesión de operador desde %s" % ip, usuario="operador")
        return token, 200, 0
    registrar("Sistema", "Intento fallido de inicio de sesión desde %s" % ip, usuario="visitante")
    return None, 401, 0


def sesion_valida(token, extender=False):
    if not token:
        return False
    ahora = time.time()
    with candado:
        vence = SESIONES.get(token)
        if vence is None or vence < ahora:
            SESIONES.pop(token, None)
            return False
        if extender:
            SESIONES[token] = ahora + DURACION_SESION
        return True


def cerrar_sesion(token):
    with candado:
        return SESIONES.pop(token, None) is not None


def registrar(categoria, mensaje, usuario="sistema", prioridad=None):
    """Anota un evento en memoria y en bitacora_eventos.csv (auditoria)."""
    with candado:
        CONTADOR_EVENTO[0] += 1
        ev = {"n": CONTADOR_EVENTO[0], "t": ahora_iso(), "cat": categoria, "msg": mensaje,
              "usuario": usuario, "prio": prioridad}
        EVENTOS.append(ev)
    try:
        ruta = ruta_bitacora()
        with candado_archivo:
            nuevo = not os.path.exists(ruta)
            os.makedirs(os.path.dirname(ruta), exist_ok=True)
            with open(ruta, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if nuevo:
                    w.writerow(["n", "marca_tiempo", "categoria", "mensaje", "usuario",
                                "prioridad"])
                w.writerow([ev["n"], ev["t"], categoria, mensaje, usuario,
                            "" if prioridad is None else PRIORIDADES.get(prioridad, prioridad)])
    except OSError:
        pass
    return ev


def establecer_alarma(id_alarma, condicion, valor="", retardo=0.0):
    """Maquina de estados ISA-18.2 con retardo de activacion (anti-rebote)."""
    ahora = time.time()
    mensaje = None
    with candado:
        a = ALARMAS[id_alarma]
        if condicion:
            desde = CONDICION_DESDE.setdefault(id_alarma, ahora)
            if ahora - desde < retardo:
                return
            a["valor"] = valor
            if a["estado"] in ("normal", "normal_sin_reconocer"):
                a["estado"] = "activa_sin_reconocer"
                a["t_activa"] = ahora_iso()
                a["t_reconocida"] = None
                a["t_normal"] = None
                a["cuenta"] += 1
                mensaje = "ACTIVA: %s [%s] %s" % (a["texto"], a["tag"], valor)
        else:
            CONDICION_DESDE.pop(id_alarma, None)
            if a["estado"] == "activa_sin_reconocer":
                a["estado"] = "normal_sin_reconocer"
                a["t_normal"] = ahora_iso()
                mensaje = "VUELVE A NORMAL (sin reconocer): %s [%s]" % (a["texto"], a["tag"])
            elif a["estado"] == "activa_reconocida":
                a["estado"] = "normal"
                a["t_normal"] = ahora_iso()
                mensaje = "VUELVE A NORMAL: %s [%s]" % (a["texto"], a["tag"])
        prioridad = a["prioridad"]
    if mensaje:
        registrar("Alarma", mensaje, prioridad=prioridad)


def reconocer_alarmas(id_alarma=None):
    """Reconoce una alarma o todas. Una alarma activa sigue activa hasta que la condicion
    se normalice; reconocer no la borra."""
    hechas = 0
    with candado:
        for a in ALARMAS.values():
            if id_alarma and a["id"] != id_alarma:
                continue
            if a["estado"] == "activa_sin_reconocer":
                a["estado"] = "activa_reconocida"
                a["t_reconocida"] = ahora_iso()
                hechas += 1
                texto = "RECONOCIDA: %s [%s]" % (a["texto"], a["tag"])
            elif a["estado"] == "normal_sin_reconocer":
                a["estado"] = "normal"
                a["t_reconocida"] = ahora_iso()
                hechas += 1
                texto = "RECONOCIDA (ya normal): %s [%s]" % (a["texto"], a["tag"])
            else:
                continue
            registrar("Alarma", texto, usuario="operador", prioridad=a["prioridad"])
    return hechas


# ------------------------------------------------------------ ganchos al programa
def con_fase(nombre, funcion, despues=None):
    """Envuelve una funcion del programa para que la pagina sepa en que fase va."""
    def envuelta(*args, **kwargs):
        with candado:
            antes = ESTADO["fase"]
            ESTADO["fase"] = nombre
        try:
            return funcion(*args, **kwargs)
        finally:
            with candado:
                ESTADO["fase"] = despues if despues else antes
    return envuelta


def poner_luz_web(grupo, pct, origen="programa", final=True):
    """Cambia la luz en la UNO Q y la anota para mostrarla en la pagina."""
    try:
        ec.pedir("/luz?grupo=%s&pct=%d" % (grupo, int(pct)))
    except Exception as error:
        print("  AVISO: no pude cambiar la luz de", grupo, "->", error)
        establecer_alarma("AL-LUZ-01", True, "grupo %s: %s" % (grupo, error))
        if origen == "operador":
            registrar("Operador", "Falló el ajuste de %s a %d %%" % (grupo, int(pct)),
                      usuario="operador")
        return False
    establecer_alarma("AL-LUZ-01", False)
    with candado:
        if grupo == "todas":
            for g in ESTADO["luces"]:
                ESTADO["luces"][g] = int(pct)
        elif grupo in ESTADO["luces"]:
            ESTADO["luces"][grupo] = int(pct)
    if origen == "operador" and final:
        nombre = "todos los módulos" if grupo == "todas" else MODULOS[grupo]["tag_luz"]
        registrar("Operador", "Ajuste manual de potencia: %s = %d %%" % (nombre, int(pct)),
                  usuario="operador")
    return True


def instalar_ganchos():
    ec.poner_luz = poner_luz_web

    ec.esperar_masa = con_fase("Esperando probeta", ec.esperar_masa, "Preparando medición")
    ec.esperar_retiro = con_fase("Retira la probeta", ec.esperar_retiro)
    ec.medir_probeta = con_fase("Midiendo", ec.medir_probeta)
    ec.ajustar_luz = con_fase("Buscando luz", ec.ajustar_luz, "Midiendo")
    md.configurar = con_fase("Configurando cámaras", md.configurar, "Preparando medición")

    # camaras conectadas: se registran al conectar y se quitan al cerrar
    conectar_original = md.conectar

    def conectar_registrando(config, clave, sesion, entrada):
        e = conectar_original(config, clave, sesion, entrada)
        estaciones_activas[e.nombre_corto] = e
        return e
    md.conectar = con_fase("Conectando cámaras", conectar_registrando, "Preparando medición")

    sin_preguntar_original = ec.conectar_sin_preguntar

    def sin_preguntar_registrando(config, clave, sesion, entrada):
        e = sin_preguntar_original(config, clave, sesion, entrada)
        estaciones_activas[e.nombre_corto] = e
        return e
    ec.conectar_sin_preguntar = sin_preguntar_registrando
    ec.reconectar = con_fase("Reconectando cámaras", ec.reconectar, "Preparando medición")

    cerrar_original = md.Estacion.cerrar

    def cerrar_registrando(self):
        estaciones_activas.pop(self.nombre_corto, None)
        cerrar_original(self)
    md.Estacion.cerrar = cerrar_registrando

    # cada medicion completa queda en el historial de la pagina
    guardar_original = md.guardar_csv

    def guardar_registrando(e1, e2, r, masa):
        guardar_original(e1, e2, r, masa)
        limite = getattr(md, "DIF_COMPARTIDA_MAX", 0.08)
        dif = r["dif_compartida"]
        dudosa = dif is not None and dif > limite
        with candado:
            numero = len(ESTADO["historial"]) + 1
            registro = {
                "n": numero,
                "t": ahora_iso(),
                "hora": time.strftime("%H:%M:%S"),
                "masa": masa,
                "volumen": r["volumen_cm3"],
                "densidad": r["densidad"],
                "dif": dif,
                "calidad": "Revisar" if dudosa else "Buena",
                "arista_comp": r.get("compartida_cm"),
                "arista_1": r.get("otra_cam1_cm"),
                "arista_2": r.get("otra_cam2_cm"),
                "cam1": {"nombre": e1.nombre, "largo": e1.ultima["largo_cm"],
                         "ancho": e1.ultima["ancho_cm"]},
                "cam2": {"nombre": e2.nombre, "largo": e2.ultima["largo_cm"],
                         "ancho": e2.ultima["ancho_cm"]},
            }
            ESTADO["historial"].append(registro)
        registrar("Proceso", "Medición %d: densidad %.4f g/cm³, masa %.2f g, calidad %s" % (
            numero, registro["densidad"] or 0.0, masa or 0.0, registro["calidad"]))
        establecer_alarma("AL-DIF-01", dudosa,
                          "diferencia %.3f cm (límite %.2f cm)" % (dif or 0.0, limite))
    md.guardar_csv = guardar_registrando


# ------------------------------------------------------------ balanza y vigilancia
def sondear_balanza():
    """Pregunta a la UNO Q por la balanza en segundo plano, para no frenar la pagina."""
    while True:
        estado, masa = ec.leer_estado()
        with candado:
            ESTADO["balanza"] = {"estado": estado, "masa": masa, "t": time.time()}
            if estado == 3 and masa is not None and masa > 0:
                SERIE_MASA.append(round(float(masa), 2))
            else:
                SERIE_MASA.append(None)
        time.sleep(0.4)


def ciclo_vigilancia(memoria):
    ahora = time.time()
    with candado:
        fase = ESTADO["fase"]
        luces = dict(ESTADO["luces"])
        estado_bal = ESTADO["balanza"]["estado"]
        t_bal = ESTADO["balanza"]["t"]

    # cambios de fase -> bitacora
    if fase != memoria.get("fase"):
        anterior = memoria.get("fase")
        if anterior is not None:
            registrar("Proceso", "Fase: %s" % fase)
        if anterior == "Buscando luz":
            registrar("Proceso", "Luz fijada: iPhone 15 = %d %%, iPhone 11 = %d %%" % (
                luces["iphone15"], luces["iphone11"]))
        if fase in FASES_AUTOMATICAS and anterior not in FASES_AUTOMATICAS:
            memoria["inicio_auto"] = ahora
        with candado:
            ESTADO["fase_desde"] = ahora
        memoria["fase"] = fase

    # balanza
    sin_respuesta = t_bal > 0 and estado_bal is None
    establecer_alarma("AL-BAL-01", sin_respuesta, "sin respuesta de %s" % ec.ESTACION,
                      retardo=3.0)
    if estado_bal is not None and estado_bal != memoria.get("estado_bal"):
        nombres = {0: "armando", 1: "lista", 2: "pesando", 3: "masa lista"}
        registrar("Proceso", "Báscula: %s" % nombres.get(estado_bal, estado_bal))
        memoria["estado_bal"] = estado_bal

    # camaras
    for clave, alarma_cam, alarma_det in (("iphone15", "AL-CAM-15", "AL-DET-15"),
                                           ("iphone11", "AL-CAM-11", "AL-DET-11")):
        e = estaciones_activas.get(clave)
        if e is not None:
            CAMARA_VISTA_ALGUNA_VEZ[clave] = True
        establecer_alarma(alarma_cam, CAMARA_VISTA_ALGUNA_VEZ.get(clave, False) and e is None,
                          "sin conexión", retardo=4.0)
        sin_det = (e is not None and fase == "Midiendo" and not e.ultima)
        establecer_alarma(alarma_det, sin_det,
                          "más de %d s sin detectar" % int(TIEMPO_SIN_DETECCION),
                          retardo=TIEMPO_SIN_DETECCION)
        conectada = e is not None
        if conectada != memoria.get("cam_" + clave):
            if memoria.get("cam_" + clave) is not None or conectada:
                registrar("Sistema", "%s %s" % (MODULOS[clave]["camara"],
                                                 "conectada" if conectada else "desconectada"))
            memoria["cam_" + clave] = conectada

    # ciclo largo
    largo = (fase in FASES_AUTOMATICAS and
             ahora - memoria.get("inicio_auto", ahora) > TIEMPO_CICLO_MAX)
    establecer_alarma("AL-CIC-01", largo, "%d s" % int(ahora - memoria.get("inicio_auto", ahora)))


def vigilar():
    memoria = {}
    registrar("Sistema", "Tablero web v%s iniciado" % VERSION)
    while True:
        try:
            ciclo_vigilancia(memoria)
        except Exception as error:
            print("  AVISO (vigilancia):", error)
        time.sleep(0.5)


# ------------------------------------------------------------ estado para la pagina
def recortar_para_visitante(d):
    """El visitante solo recibe lo que necesita la pantalla Resumen."""
    ultimo = d["historial"][-1] if d["historial"] else None
    d["historial"] = [{k: ultimo[k] for k in ("n", "t", "hora", "masa", "volumen", "densidad",
                                              "calidad")}] if ultimo else []
    d["alarmas"] = [{"id": a["id"], "tag": a["tag"], "prioridad": a["prioridad"],
                     "texto": a["texto"], "estado": a["estado"], "t_activa": a["t_activa"],
                     "cuenta": a["cuenta"], "valor": ""} for a in d["alarmas"]]
    d["eventos"] = []
    d["serie_masa"] = []
    d["sistema"] = {}
    return d


def armar_estado(operador=False, restante=0):
    ahora = time.time()
    with candado:
        fase = ESTADO["fase"]
        fase_desde = ESTADO["fase_desde"]
        luces = dict(ESTADO["luces"])
        historial = list(ESTADO["historial"])
        balanza = dict(ESTADO["balanza"])
        serie = list(SERIE_MASA)
        alarmas = [dict(a) for a in ALARMAS.values()]
        eventos = list(EVENTOS)[-80:]
        inicio = ESTADO["inicio"]

    estado = balanza["estado"]
    masa = balanza["masa"]
    if estado != 3 or masa is None or masa <= 0:
        masa = None

    densidades = [h["densidad"] for h in historial if h["densidad"]]
    estadisticas = None
    if densidades:
        d = np.array(densidades)
        estadisticas = {"n": int(len(d)), "media": float(d.mean()),
                        "desviacion": float(d.std()), "minimo": float(d.min()),
                        "maximo": float(d.max())}

    camaras = {}
    for clave, modulo in MODULOS.items():
        e = estaciones_activas.get(clave)
        ultima = e.ultima if (e is not None and e.ultima) else None
        camaras[clave] = {
            "nombre": modulo["camara"],
            "tag": modulo["tag_cam"],
            "conectada": e is not None,
            "estado": e.estado if e is not None else "Sin conexión",
            "detectando": ultima is not None,
            "largo": ultima["largo_cm"] if ultima else None,
            "ancho": ultima["ancho_cm"] if ultima else None,
            "ms": getattr(e, "ms", None) if e is not None else None,
        }

    pendientes = [a for a in alarmas if a["estado"] in ("activa_sin_reconocer",
                                                           "normal_sin_reconocer")]
    activas = [a for a in alarmas if a["estado"] in ("activa_sin_reconocer",
                                                       "activa_reconocida")]
    resumen_alarmas = {
        "activas": len(activas),
        "sin_reconocer": len(pendientes),
        "prioridad_maxima": max([a["prioridad"] for a in activas], default=None),
    }

    estado_completo = {
        "version": VERSION,
        "sesion": {"operador": bool(operador), "restante": int(restante)},
        "ahora": ahora_iso(),
        "tiempo_activo": int(ahora - inicio),
        "fase": fase,
        "fase_segundos": int(ahora - fase_desde),
        "bloqueado": fase in FASES_AUTOMATICAS,
        "balanza": {"tag": "WT-101", "conectada": estado is not None, "estado": estado,
                    "masa": masa, "edad": round(ahora - balanza["t"], 1) if balanza["t"] else None},
        "serie_masa": serie,
        "luces": {clave: {"pct": luces[clave], "canal": MODULOS[clave]["canal"],
                          "tag": MODULOS[clave]["tag_luz"],
                          "camara": MODULOS[clave]["camara"],
                          "modo": "AUTO" if fase in FASES_AUTOMATICAS else "MAN"}
                  for clave in MODULOS},
        "camaras": camaras,
        "historial": historial[-100:],
        "estadisticas": estadisticas,
        "alarmas": alarmas,
        "resumen_alarmas": resumen_alarmas,
        "prioridades": PRIORIDADES,
        "eventos": eventos,
        "sistema": {
            "estacion": ec.ESTACION,
            "puerto_web": PUERTO_WEB,
            "luces_automaticas": getattr(ec, "LUCES_AUTOMATICAS", None),
            "paso_luz": getattr(ec, "PASO_LUZ", None),
            "cuadros_evaluacion": getattr(ec, "CUADROS_EVALUACION", None),
            "luz_configuracion": getattr(ec, "LUZ_CONFIGURACION", None),
            "limite_dif_cm": getattr(md, "DIF_COMPARTIDA_MAX", None),
            "ruta_csv": getattr(md, "RUTA_CSV", None),
        },
    }
    return estado_completo if operador else recortar_para_visitante(estado_completo)


# ------------------------------------------------------------ video
def cuadro_de_espera(clave):
    img = np.full((md.ALTO_PANEL, md.ANCHO_PANEL, 3), 28, np.uint8)
    cv2.putText(img, MODULOS[clave]["camara"], (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (230, 230, 230), 2)
    cv2.putText(img, "Camara sin conexion", (20, md.ALTO_PANEL // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (150, 150, 255), 2)
    return img


def cuadro_camara(clave):
    e = estaciones_activas.get(clave)
    if e is not None and e.lector is not None:
        frame, _n = e.lector.ultimo()
        if frame is not None:
            try:
                return e.panel(frame)
            except Exception:
                return cv2.resize(frame, (md.ANCHO_PANEL, md.ALTO_PANEL))
    return cuadro_de_espera(clave)


# ------------------------------------------------------------ servidor
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; "
       "base-uri 'none'; form-action 'self'")


class Manejador(BaseHTTPRequestHandler):
    def cabeceras_seguras(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)

    def token(self):
        galleta = self.headers.get("Cookie")
        if not galleta:
            return None
        try:
            c = SimpleCookie(galleta)
        except Exception:
            return None
        return c["balsa_sesion"].value if "balsa_sesion" in c else None

    def es_operador(self, extender=False):
        return sesion_valida(self.token(), extender)

    def ip_cliente(self):
        crudo = (self.headers.get("CF-Connecting-IP")
                 or (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
                 or self.client_address[0])
        return "".join(ch for ch in crudo if ch.isalnum() or ch in ".:-")[:45]

    def responder_json(self, codigo, contenido, cabeceras=None):
        cuerpo = json.dumps(contenido).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        self.cabeceras_seguras()
        for k, v in (cabeceras or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(cuerpo)

    def enviar_archivo(self, ruta, tipo, descarga=None):
        try:
            with open(ruta, "rb") as f:
                cuerpo = f.read()
        except OSError:
            self.responder_json(404, {"error": "no encontrado"})
            return
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        self.cabeceras_seguras()
        if descarga:
            self.send_header("Content-Disposition", 'attachment; filename="%s"' % descarga)
        self.end_headers()
        self.wfile.write(cuerpo)

    def enviar_video(self, clave):
        with candado:
            if videos_abiertos[0] >= MAX_VIDEOS:
                lleno = True
            else:
                lleno = False
                videos_abiertos[0] += 1
        if lleno:
            self.responder_json(503, {"error": "demasiadas conexiones de video"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=cuadro")
        self.send_header("Cache-Control", "no-store")
        self.cabeceras_seguras()
        self.end_headers()
        try:
            while True:
                ok, buf = cv2.imencode(".jpg", cuadro_camara(clave),
                                       [cv2.IMWRITE_JPEG_QUALITY, 78])
                if ok:
                    datos = buf.tobytes()
                    self.wfile.write(b"--cuadro\r\nContent-Type: image/jpeg\r\n"
                                     b"Content-Length: " + str(len(datos)).encode() + b"\r\n\r\n")
                    self.wfile.write(datos)
                    self.wfile.write(b"\r\n")
                time.sleep(0.12)
        except OSError:
            pass            # el navegador cerro la pestana
        finally:
            with candado:
                videos_abiertos[0] -= 1

    def accion_luz(self, consulta):
        grupo = consulta.get("grupo", [""])[0]
        try:
            pct = int(consulta.get("pct", [""])[0])
        except ValueError:
            self.responder_json(400, {"error": "pct no es un numero"})
            return
        if grupo not in MODULOS and grupo != "todas":
            self.responder_json(400, {"error": "grupo desconocido"})
            return
        if ESTADO["fase"] in FASES_AUTOMATICAS:
            self.responder_json(409, {"error": "El programa controla la luz ahora"})
            return
        pct = max(0, min(100, pct))
        final = consulta.get("final", ["1"])[0] != "0"
        ok = poner_luz_web(grupo, pct, origen="operador", final=final)
        self.responder_json(200 if ok else 502, {"ok": ok, "grupo": grupo, "pct": pct})

    def accion_ack(self, consulta):
        id_alarma = consulta.get("id", [""])[0] or None
        if id_alarma and id_alarma not in ALARMAS:
            self.responder_json(400, {"error": "alarma desconocida"})
            return
        hechas = reconocer_alarmas(id_alarma)
        self.responder_json(200, {"ok": True, "reconocidas": hechas})

    def do_POST(self):
        url = urlparse(self.path)
        consulta = parse_qs(url.query)
        largo = min(int(self.headers.get("Content-Length") or 0), 2048)
        cuerpo = self.rfile.read(largo) if largo else b""
        # defensa contra CSRF: un formulario de otro sitio no puede poner esta cabecera
        if self.headers.get("X-Balsa") != "1":
            self.responder_json(403, {"error": "solicitud no permitida"})
            return
        if url.path == "/api/login":
            try:
                clave = str(json.loads(cuerpo.decode("utf-8") or "{}").get("clave", ""))
            except (ValueError, AttributeError):
                clave = ""
            token, codigo, espera = iniciar_sesion(clave, self.ip_cliente())
            if token:
                galleta = "balsa_sesion=%s; Path=/; HttpOnly; SameSite=Strict; Max-Age=%d" % (
                    token, DURACION_SESION)
                if self.headers.get("X-Forwarded-Proto") == "https":
                    galleta += "; Secure"
                self.responder_json(200, {"ok": True}, {"Set-Cookie": galleta})
            elif codigo == 429:
                self.responder_json(429, {"error": "demasiados intentos", "espera": espera})
            else:
                self.responder_json(401, {"error": "clave incorrecta"})
        elif url.path == "/api/logout":
            if cerrar_sesion(self.token()):
                registrar("Sistema", "Cierre de sesión de operador", usuario="operador")
            self.responder_json(200, {"ok": True}, {
                "Set-Cookie": "balsa_sesion=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"})
        elif url.path in ("/api/luz", "/api/ack"):
            if not self.es_operador(extender=True):
                self.responder_json(401, {"error": "se requiere sesión de operador"})
                return
            if url.path == "/api/luz":
                self.accion_luz(consulta)
            else:
                self.accion_ack(consulta)
        else:
            self.responder_json(404, {"error": "ruta desconocida"})

    def do_GET(self):
        url = urlparse(self.path)
        ruta = url.path

        if ruta in ("/", "/index.html"):
            self.enviar_archivo(os.path.join(CARPETA_WEB, "index.html"),
                                "text/html; charset=utf-8")
        elif ruta == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        elif ruta == "/api/estado":
            token = self.token()
            operador = sesion_valida(token)
            restante = 0
            if operador:
                with candado:
                    restante = max(0, SESIONES.get(token, 0) - time.time())
            self.responder_json(200, armar_estado(operador, restante))
        elif ruta in ("/api/luz", "/api/ack"):
            self.responder_json(405, {"error": "usar POST"})
        elif ruta in ("/api/csv", "/api/bitacora") and not self.es_operador():
            self.responder_json(401, {"error": "se requiere sesión de operador"})
        elif ruta == "/api/csv":
            self.enviar_archivo(md.RUTA_CSV, "text/csv; charset=utf-8",
                                descarga="mediciones_dual_modelo.csv")
        elif ruta == "/api/bitacora":
            self.enviar_archivo(ruta_bitacora(), "text/csv; charset=utf-8",
                                descarga="bitacora_eventos.csv")
        elif ruta.startswith("/video/") and ruta[len("/video/"):] in MODULOS:
            self.enviar_video(ruta[len("/video/"):])
        else:
            self.responder_json(404, {"error": "ruta desconocida"})

    def log_message(self, formato, *args):
        pass


def ip_local():
    """IP del PC en la red, para abrir el tablero desde otro dispositivo."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "localhost"


def iniciar_web():
    clave, origen = preparar_clave()
    servidor = ThreadingHTTPServer(("0.0.0.0", PUERTO_WEB), Manejador)
    servidor.daemon_threads = True
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    threading.Thread(target=sondear_balanza, daemon=True).start()
    threading.Thread(target=vigilar, daemon=True).start()
    print("Tablero web listo:")
    print("  en este PC:      http://localhost:%d" % PUERTO_WEB)
    print("  desde la red:    http://%s:%d" % (ip_local(), PUERTO_WEB))
    print("  Todos entran como visitante (solo lectura).")
    print("  Clave de operador: %s   (%s)" % (clave, origen))


if __name__ == "__main__":
    instalar_ganchos()
    iniciar_web()
    try:
        ec.main()
    finally:
        with candado:
            ESTADO["fase"] = "Detenido"
        registrar("Sistema", "Programa detenido")
