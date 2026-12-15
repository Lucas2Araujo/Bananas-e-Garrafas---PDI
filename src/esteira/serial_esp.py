"""Comunicação Dual (Wi-Fi AP HTTP + Fallback Serial USB) com ESP32, auto-reconexão e modo simulador."""

from __future__ import annotations

import glob
import os
import queue
import threading
import time
import urllib.parse
import urllib.request

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

WIFI_URL_PADRAO = "http://192.168.4.1"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _eh_porta_usb_provavel(porta: str) -> bool:
    dev = porta.lower()
    return (
        dev.startswith("com")
        or any(k in dev for k in ("ttyusb", "ttyacm", "cu.usb", "cu.slab", "wch"))
    )


def listar_portas_seriais() -> list[str]:
    """Lista portas seriais priorizando ESP32/ESP8266 USB (ttyUSB*, ttyACM*, COM*)."""
    usb: list[str] = []
    outras: list[str] = []
    vistos: set[str] = set()

    if list_ports is not None:
        for p in list_ports.comports():
            dev = p.device
            vistos.add(dev)
            desc = (p.description or "").lower()
            if _eh_porta_usb_provavel(dev) or any(
                k in desc for k in ("cp210", "ch340", "ftdi", "usb", "uart", "esp")
            ):
                usb.append(dev)
            elif not dev.startswith("/dev/ttyS"):
                outras.append(dev)

    # Fallback direto via /dev no Linux (garante detecção após hot-plug)
    if os.name == "posix":
        for padrao in ("/dev/ttyUSB*", "/dev/ttyACM*"):
            for dev in sorted(glob.glob(padrao)):
                if dev not in vistos:
                    usb.append(dev)
                    vistos.add(dev)

    return sorted(usb) + sorted(outras)


def verificar_esp_wifi(wifi_url: str = WIFI_URL_PADRAO, timeout_s: float = 1.2) -> bool:
    """Verifica se o ESP32 está acessível via HTTP (/status), ignorando proxy do sistema."""
    base = wifi_url.rstrip("/")
    try:
        req = urllib.request.Request(f"{base}/status", method="GET")
        with _NO_PROXY_OPENER.open(req, timeout=timeout_s) as resp:
            corpo = resp.read().decode("ascii", errors="ignore").strip().upper()
            return resp.status == 200 and ("OK" in corpo or "ESP" in corpo)
    except Exception:
        return False


class PonteSerialESP:
    """
    Gerencia envio de comandos para ESP32 com suporte Dual e reconexão automática:
      - modo='auto' (padrão): tenta Wi-Fi HTTP primeiro; se indisponível, tenta Serial USB;
        se desconectado, tenta reconectar automaticamente em background a cada 3s (ou na hora via reconectar_agora()).
      - modo='wifi': somente Wi-Fi HTTP (envio não-bloqueante em thread).
      - modo='serial': somente Serial USB.
      - modo='simulador': apenas imprime comandos no console.
    """

    def __init__(
        self,
        porta: str | None = None,
        baud: int = 115200,
        intervalo_min_s: float = 0.25,
        wifi_url: str | None = WIFI_URL_PADRAO,
        modo: str = "auto",
        wifi_timeout_s: float = 0.85,
        auto_reconectar_s: float = 3.0,
    ):
        self.porta_config = porta
        self.porta = porta
        self.baud = baud
        self.intervalo_min_s = intervalo_min_s
        self.wifi_url = wifi_url.rstrip("/") if wifi_url else None
        self.modo_solicitado = modo.lower()
        self.wifi_timeout_s = wifi_timeout_s
        self.auto_reconectar_s = max(1.0, float(auto_reconectar_s))

        self._lock = threading.Lock()
        self._conn_lock = threading.Lock()
        self._ser = None
        self._wifi_ativo = False
        self._falhas_wifi_seq = 0
        self._ultimo_cmd = ""
        self._ultimo_envio = 0.0
        self.ultimo_erro: str = ""
        self.tentando_reconectar: bool = False

        # Fila de tamanho 1 + thread daemon para envio Wi-Fi não-bloqueante
        self._fila_wifi: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._reconectar_event = threading.Event()
        self._thread_wifi: threading.Thread | None = None
        self._thread_recon: threading.Thread | None = None

        if self.modo_solicitado != "simulador":
            self._tentar_conectar(silencioso=False)
            if not self.conectado:
                print(
                    "ℹ️ ESP32 não encontrada agora (Wi-Fi/Serial). "
                    "Rodando em SIMULADOR — tentando reconectar automaticamente em segundo plano..."
                )
            self._iniciar_worker_reconexao()
        else:
            print("ℹ️ ESP32 em modo SIMULADOR no console.")

    def _iniciar_worker_wifi(self):
        if self._thread_wifi is not None and self._thread_wifi.is_alive():
            return
        self._thread_wifi = threading.Thread(target=self._loop_worker_wifi, daemon=True)
        self._thread_wifi.start()

    def _iniciar_worker_reconexao(self):
        if self._thread_recon is not None and self._thread_recon.is_alive():
            return
        self._thread_recon = threading.Thread(target=self._loop_reconexao, daemon=True)
        self._thread_recon.start()

    def reconectar_agora(self):
        """Dispara uma tentativa imediata de reconexão em background (sem travar a UI)."""
        if self.modo_solicitado == "simulador":
            return
        with self._lock:
            self._wifi_ativo = False
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
        self._reconectar_event.set()
        self._iniciar_worker_reconexao()

    def _enviar_keepalive(self):
        """Mantém o ESP32 ciente de que o app Python continua conectado e detecta quedas."""
        if self._wifi_ativo and self.wifi_url:
            if not verificar_esp_wifi(self.wifi_url, timeout_s=max(0.9, self.wifi_timeout_s)):
                with self._lock:
                    self._wifi_ativo = False
                    self.ultimo_erro = "Wi-Fi caiu"
                print("🔄 Keepalive Wi-Fi falhou — tentando reconectar...")
                self._reconectar_event.set()
            return

        with self._lock:
            ser = self._ser
        if ser is not None and ser.is_open:
            try:
                ser.write(b"PING\n")
                ser.flush()
            except Exception as exc:
                print(f"🔄 Keepalive Serial falhou ({exc}) — tentando reconectar...")
                with self._lock:
                    try:
                        ser.close()
                    except Exception:
                        pass
                    self._ser = None
                    self.ultimo_erro = "USB desconectado"
                self._reconectar_event.set()

    def _loop_reconexao(self):
        ultimo_keepalive = time.perf_counter()
        while not self._stop_event.is_set():
            disparado = self._reconectar_event.wait(timeout=self.auto_reconectar_s)
            if self._stop_event.is_set():
                break
            self._reconectar_event.clear()
            if self.conectado and not disparado:
                agora = time.perf_counter()
                if (agora - ultimo_keepalive) >= 4.5:
                    ultimo_keepalive = agora
                    self._enviar_keepalive()
                continue
            self._tentar_conectar(silencioso=not disparado)
            ultimo_keepalive = time.perf_counter()

    def _tentar_conectar(self, silencioso: bool = True) -> bool:
        if self.modo_solicitado == "simulador":
            return False
        if not self._conn_lock.acquire(blocking=False):
            return self.conectado
        self.tentando_reconectar = True
        try:
            # 1) Tenta Wi-Fi primeiro (nos modos 'auto' e 'wifi')
            if self.modo_solicitado in ("auto", "wifi") and self.wifi_url:
                if verificar_esp_wifi(self.wifi_url, timeout_s=max(1.2, self.wifi_timeout_s)):
                    with self._lock:
                        self._wifi_ativo = True
                        self._falhas_wifi_seq = 0
                        self.ultimo_erro = ""
                    self._iniciar_worker_wifi()
                    print(f"✅ ESP32 conectada via Wi-Fi ({self.wifi_url}).")
                    return True

            # 2) Tenta Serial USB (nos modos 'auto' e 'serial')
            if self.modo_solicitado in ("auto", "serial"):
                candidatas: list[str] = []
                if self.porta_config:
                    candidatas.append(self.porta_config)
                for p in listar_portas_seriais():
                    if p not in candidatas:
                        candidatas.append(p)
                if not candidatas:
                    self.ultimo_erro = "Nenhuma porta USB"
                for porta in candidatas:
                    if self._conectar_serial(porta, silencioso=silencioso):
                        return True
            return False
        finally:
            self.tentando_reconectar = False
            self._conn_lock.release()

    def _loop_worker_wifi(self):
        while not self._stop_event.is_set():
            try:
                cmd = self._fila_wifi.get(timeout=0.2)
            except queue.Empty:
                continue
            if cmd is None:
                break
            if not self._wifi_ativo or not self.wifi_url:
                continue
            url = f"{self.wifi_url}/cmd?c={urllib.parse.quote(cmd, safe=':')}"
            try:
                req = urllib.request.Request(url, method="GET")
                with _NO_PROXY_OPENER.open(req, timeout=self.wifi_timeout_s) as resp:
                    resp.read()
                self._falhas_wifi_seq = 0
            except Exception as exc:
                self._falhas_wifi_seq += 1
                print(f"⚠️ Erro Wi-Fi ao enviar '{cmd}' ({self._falhas_wifi_seq}/3): {exc}")
                if self._falhas_wifi_seq >= 3:
                    print("🔄 Wi-Fi instável — liberando para reconexão / fallback Serial...")
                    with self._lock:
                        self._wifi_ativo = False
                        self.ultimo_erro = "Wi-Fi caiu"
                    self._reconectar_event.set()

    def _conectar_serial(self, porta: str | None, silencioso: bool = False) -> bool:
        if not porta:
            return False
        if serial is None:
            self.ultimo_erro = "Sem pyserial"
            if not silencioso:
                print("⚠️ pyserial não instalado (pip install pyserial). Rodando em modo SIMULADOR.")
            return False
        ser = None
        try:
            # Configura DTR=False e RTS=False ANTES de open() para evitar travar
            # o ESP32 em modo reset/bootloader (circuito auto-reset CP2102/CH340).
            ser = serial.Serial()
            ser.port = porta
            ser.baudrate = self.baud
            ser.timeout = 0.12
            ser.write_timeout = 0.4
            ser.dsrdtr = False
            ser.rtscts = False
            ser.dtr = False
            ser.rts = False
            ser.open()
            try:
                ser.dtr = False
                ser.rts = False
            except Exception:
                pass

            # Handshake rápido com PING (se a placa não resetou, responde em <100ms;
            # se resetou no open(), aguarda o boot até ~1.8s).
            ser.reset_input_buffer()
            confirmado = False
            inicio = time.perf_counter()
            proximo_ping = 0.0
            while (time.perf_counter() - inicio) < 1.8:
                agora = time.perf_counter()
                if agora >= proximo_ping:
                    try:
                        ser.write(b"PING\n")
                        ser.flush()
                    except Exception:
                        pass
                    proximo_ping = agora + 0.45

                linha = ser.readline().decode("ascii", errors="ignore").strip().upper()
                if "ESP_ESTEIRA_OK" in linha or "WIFI_AP_IP" in linha:
                    confirmado = True
                    break

            # Se não respondeu ao PING, só aceita portas USB prováveis (compatibilidade com firmware antigo)
            if not confirmado and not _eh_porta_usb_provavel(porta):
                ser.close()
                return False

            ser.timeout = 0.05
            with self._lock:
                self._ser = ser
                self.porta = porta
                self.ultimo_erro = ""
            sufixo = " [handshake OK]" if confirmado else " [sem PING — firmware antigo?]"
            print(f"✅ ESP32 conectada via Serial em {porta} ({self.baud} baud){sufixo}.")
            return True
        except PermissionError as exc:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
            self.ultimo_erro = "Sem permissao USB"
            if not silencioso:
                print(
                    f"⚠️ Sem permissão para abrir {porta} ({exc}). "
                    "No Linux, rode: sudo usermod -aG dialout $USER (ou sudo chmod 666 " + porta + ")."
                )
            return False
        except Exception as exc:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
            self.ultimo_erro = f"Erro {porta.split('/')[-1]}"
            if not silencioso:
                print(f"⚠️ Não foi possível abrir {porta} ({exc}).")
            return False

    @property
    def conectado(self) -> bool:
        return self._wifi_ativo or (self._ser is not None and self._ser.is_open)

    @property
    def canal_ativo(self) -> str:
        if self._wifi_ativo and self.wifi_url:
            return f"Wi-Fi ({self.wifi_url.replace('http://', '')})"
        if self._ser is not None and self._ser.is_open:
            return f"Serial ({self.porta})"
        if self.tentando_reconectar:
            return "Buscando ESP..."
        if self.ultimo_erro:
            return f"Simulador ({self.ultimo_erro})"
        return "Simulador"

    def enviar(self, cmd: str, forcar: bool = False):
        agora = time.perf_counter()
        cmd_limpo = cmd.strip()
        if not forcar and cmd_limpo == self._ultimo_cmd and (agora - self._ultimo_envio) < 1.5:
            return
        if not forcar and (agora - self._ultimo_envio) < self.intervalo_min_s:
            return

        self._ultimo_cmd = cmd_limpo
        self._ultimo_envio = agora

        if self._wifi_ativo:
            try:
                self._fila_wifi.get_nowait()
            except queue.Empty:
                pass
            try:
                self._fila_wifi.put_nowait(cmd_limpo)
            except queue.Full:
                pass
            return

        with self._lock:
            ser = self._ser
        if ser is not None and ser.is_open:
            try:
                ser.write(f"{cmd_limpo}\n".encode("ascii"))
                ser.flush()
            except Exception as exc:
                print(f"⚠️ Erro ao enviar '{cmd_limpo}' pela Serial (cabo desconectado?): {exc}")
                with self._lock:
                    try:
                        ser.close()
                    except Exception:
                        pass
                    self._ser = None
                    self.ultimo_erro = "USB desconectado"
                self._reconectar_event.set()
        else:
            print(f"[ESP SIMULADOR] -> {cmd_limpo}")

    def fechar(self, enviar_wait: bool = True):
        self._stop_event.set()
        self._reconectar_event.set()
        if self._wifi_ativo and self.wifi_url:
            if enviar_wait:
                try:
                    _NO_PROXY_OPENER.open(f"{self.wifi_url}/cmd?c=WAIT", timeout=0.3).read()
                except Exception:
                    pass
            self._wifi_ativo = False
        try:
            self._fila_wifi.put_nowait(None)
        except queue.Full:
            pass
        with self._lock:
            if self._ser is not None and self._ser.is_open:
                try:
                    if enviar_wait:
                        self._ser.write(b"WAIT\n")
                        self._ser.flush()
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
