"""Comunicação Serial USB com ESP32/ESP8266 e modo simulador."""

import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


def listar_portas_seriais() -> list[str]:
    """Lista portas seriais priorizando ESP32/ESP8266 USB (ttyUSB*, ttyACM*, COM*)."""
    if list_ports is None:
        return []
    usb, outras = [], []
    for p in list_ports.comports():
        dev = p.device
        desc = (p.description or "").lower()
        if any(k in dev.lower() for k in ("ttyusb", "ttyacm", "com", "cu.usb", "cu.slab", "wch")) or any(
            k in desc for k in ("cp210", "ch340", "ftdi", "usb", "uart", "esp")
        ):
            usb.append(dev)
        elif not dev.startswith("/dev/ttyS"):
            outras.append(dev)
    return sorted(usb) + sorted(outras)


class PonteSerialESP:
    """Gerencia envio de comandos para ESP32/ESP8266 via USB Serial com rate-limit e fallback simulador."""

    def __init__(self, porta: str | None, baud: int = 115200, intervalo_min_s: float = 0.25):
        self.porta = porta
        self.baud = baud
        self.intervalo_min_s = intervalo_min_s
        self._ser = None
        self._ultimo_cmd = ""
        self._ultimo_envio = 0.0

        if porta and serial is not None:
            try:
                self._ser = serial.Serial(porta, baud, timeout=0.05)
                time.sleep(1.5)  # Aguarda reset automático da ESP ao abrir Serial
                print(f"✅ ESP conectada em {porta} ({baud} baud).")
            except Exception as exc:
                print(f"⚠️ Não foi possível abrir {porta} ({exc}). Rodando em modo SIMULADOR.")
                self._ser = None
        elif porta and serial is None:
            print("⚠️ pyserial não instalado (pip install pyserial). Rodando em modo SIMULADOR.")
        else:
            print("ℹ️ Sem porta Serial informada (--porta). Rodando em modo SIMULADOR no console.")

    @property
    def conectado(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def enviar(self, cmd: str, forcar: bool = False):
        agora = time.perf_counter()
        if not forcar and cmd == self._ultimo_cmd and (agora - self._ultimo_envio) < 1.5:
            return
        if not forcar and (agora - self._ultimo_envio) < self.intervalo_min_s:
            return

        self._ultimo_cmd = cmd
        self._ultimo_envio = agora
        linha = f"{cmd.strip()}\n"
        if self.conectado:
            try:
                self._ser.write(linha.encode("ascii"))
            except Exception as exc:
                print(f"⚠️ Erro ao enviar '{cmd}' pela Serial: {exc}")
        else:
            print(f"[ESP SIMULADOR] -> {cmd}")

    def fechar(self):
        if self.conectado:
            try:
                self._ser.write(b"WAIT\n")
                self._ser.close()
            except Exception:
                pass
