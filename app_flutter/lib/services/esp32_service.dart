import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:usb_serial/usb_serial.dart';

enum Esp32Mode { auto, wifi, usbOtg }

/// Interface modular para transporte com o ESP32 (Wi-Fi HTTP, USB Serial OTG, futuro BLE).
abstract class Esp32Transport {
  bool get isConnected;
  Future<bool> connect();
  Future<bool> sendCommand(String command);
  Future<void> disconnect();
}

/// Transporte padrão via Wi-Fi AP do ESP32 (`EsteiraPDI` / `192.168.4.1`).
/// Protocolo idêntico a `hardware/esp_esteira_wifi/esp_esteira_wifi.ino`:
///   - GET http://192.168.4.1/status       -> 200 "ESP_ESTEIRA_OK"
///   - GET http://192.168.4.1/cmd?c=B:95   -> 200 "OK"
class WifiHttpEsp32Transport implements Esp32Transport {
  String ip;
  final Duration timeout;
  bool _connected = false;
  String _lastResponse = '';
  String _lastError = '';

  WifiHttpEsp32Transport({
    required this.ip,
    this.timeout = const Duration(milliseconds: 800),
  });

  @override
  bool get isConnected => _connected;
  String get lastResponse => _lastResponse;
  String get lastError => _lastError;

  @override
  Future<bool> connect() async {
    final host = ip.trim();
    if (host.isEmpty) {
      _connected = false;
      _lastError = 'IP vazio';
      return false;
    }
    try {
      final uri = Uri.parse('http://$host/status');
      final res = await http.get(uri).timeout(timeout);
      final body = res.body.trim().toUpperCase();
      _lastResponse = body;
      _connected = res.statusCode == 200 && (body.contains('OK') || body.contains('ESP'));
      _lastError = _connected ? '' : 'HTTP ${res.statusCode} em $host';
      return _connected;
    } catch (_) {
      _connected = false;
      _lastError = 'Sem resposta Wi-Fi em $host';
      return false;
    }
  }

  @override
  Future<bool> sendCommand(String command) async {
    final host = ip.trim();
    if (host.isEmpty) return false;
    try {
      // Mantém ':' literal como em `src/esteira/serial_esp.py` (`?c=B:95`)
      final uri = Uri.parse('http://$host/cmd?c=${command.trim()}');
      final res = await http.get(uri).timeout(timeout);
      _lastResponse = res.body.trim();
      _connected = res.statusCode == 200;
      _lastError = _connected ? '' : 'HTTP ${res.statusCode}';
      return _connected;
    } catch (_) {
      _connected = false;
      _lastError = 'Wi-Fi indisponível em $host';
      return false;
    }
  }

  @override
  Future<void> disconnect() async {
    _connected = false;
  }
}

/// Transporte fallback via USB Serial OTG (115200 baud, compatível com `esp_esteira_wifi.ino`).
class UsbOtgEsp32Transport implements Esp32Transport {
  // VIDs conhecidos de pontes USB-UART usadas em ESP32:
  // Silicon Labs CP210x (0x10C4), CH340/CH341 (0x1A86), FTDI (0x0403), Espressif (0x303A)
  static const Set<int> _knownEspVids = {0x10C4, 0x1A86, 0x0403, 0x303A, 0x067B};

  UsbPort? _port;
  bool _connected = false;
  String _lastError = '';
  StreamSubscription<UsbEvent>? _usbEventSub;

  UsbOtgEsp32Transport() {
    _usbEventSub = UsbSerial.usbEventStream?.listen((UsbEvent event) {
      if (event.event == UsbEvent.ACTION_USB_DETACHED) {
        _connected = false;
        _lastError = 'Cabo USB OTG desconectado';
        final oldPort = _port;
        _port = null;
        if (oldPort != null) {
          unawaited(oldPort.close());
        }
      }
    });
  }

  @override
  bool get isConnected => _connected;
  String get lastError => _lastError;

  UsbDevice _pickEspDevice(List<UsbDevice> devices) {
    for (final d in devices) {
      if (d.vid != null && _knownEspVids.contains(d.vid)) {
        return d;
      }
    }
    return devices.first;
  }

  @override
  Future<bool> connect() async {
    UsbPort? port;
    try {
      final devices = await UsbSerial.listDevices();
      if (devices.isEmpty) {
        await _closePortQuietly();
        _connected = false;
        _lastError = 'Nenhum dispositivo USB OTG encontrado';
        return false;
      }

      // Se já está conectado e o dispositivo continua plugado, evita reabrir a porta
      if (_connected && _port != null) {
        return true;
      }

      // Fecha eventual porta antiga antes de abrir nova (evita vazar interface USB)
      await _closePortQuietly();

      final target = _pickEspDevice(devices);
      port = await target.create();
      if (port == null) {
        _connected = false;
        _lastError = 'Falha ao criar porta USB (permissão negada?)';
        return false;
      }
      final opened = await port.open();
      if (!opened) {
        await port.close();
        _connected = false;
        _lastError = 'Permissão USB negada ou porta ocupada';
        return false;
      }

      await port.setPortParameters(
        115200,
        UsbPort.DATABITS_8,
        UsbPort.STOPBITS_1,
        UsbPort.PARITY_NONE,
      );
      // IMPORTANTE para ESP32 (CP2102/CH340): DTR=false e RTS=false evitam
      // colocar a placa em reset ou modo Download/Bootloader!
      await port.setDTR(false);
      await port.setRTS(false);

      _port = port;
      _connected = true;
      _lastError = '';
      return true;
    } catch (e) {
      if (port != null) {
        try {
          await port.close();
        } catch (_) {}
      }
      _connected = false;
      _lastError = 'Erro USB OTG: $e';
      return false;
    }
  }

  Future<void> _closePortQuietly() async {
    final oldPort = _port;
    _port = null;
    if (oldPort != null) {
      try {
        await oldPort.close();
      } catch (_) {}
    }
  }

  @override
  Future<bool> sendCommand(String command) async {
    final port = _port;
    if (port == null || !_connected) return false;
    try {
      final bytes = Uint8List.fromList(utf8.encode('${command.trim()}\n'));
      await port.write(bytes);
      return true;
    } catch (e) {
      _connected = false;
      _lastError = 'Erro escrita USB: $e';
      await _closePortQuietly();
      return false;
    }
  }

  @override
  Future<void> disconnect() async {
    await _closePortQuietly();
    _connected = false;
  }

  Future<void> dispose() async {
    await _usbEventSub?.cancel();
    _usbEventSub = null;
    await disconnect();
  }
}

/// Serviço unificado de comunicação com o ESP32 (igual ao `PonteSerialESP` do Python):
/// - Modo `auto` (padrão): tenta Wi-Fi AP (`http://192.168.4.1`) primeiro; se indisponível,
///   usa USB Serial OTG automaticamente.
/// - Suporta heartbeat automático em background para conectar sozinho assim que o celular
///   entrar na rede `EsteiraPDI`.
class Esp32Service {
  static const String defaultSsid = 'EsteiraPDI';
  static const String defaultPass = '12345678';
  static const String defaultIp = '192.168.4.1';

  Esp32Mode _mode = Esp32Mode.auto;
  final WifiHttpEsp32Transport _wifi;
  final UsbOtgEsp32Transport _usb = UsbOtgEsp32Transport();

  String _lastSentCmd = '';
  DateTime _lastSentAt = DateTime.fromMillisecondsSinceEpoch(0);
  int _wifiFailStreak = 0;

  Esp32Service({String initialIp = defaultIp})
      : _wifi = WifiHttpEsp32Transport(ip: initialIp);

  Esp32Mode get mode => _mode;
  String get ip => _wifi.ip;
  bool get isWifiConnected => _wifi.isConnected;
  bool get isUsbConnected => _usb.isConnected;
  bool get isConnected => _wifi.isConnected || _usb.isConnected;

  String get activeChannelLabel {
    if (_wifi.isConnected) return 'Wi-Fi (${_wifi.ip})';
    if (_usb.isConnected) return 'USB OTG';
    return 'Offline';
  }

  String get lastError {
    if (_mode == Esp32Mode.usbOtg) return _usb.lastError;
    if (_mode == Esp32Mode.wifi) return _wifi.lastError;
    if (_usb.lastError.isNotEmpty) return _usb.lastError;
    return _wifi.lastError;
  }

  void setIp(String newIp) {
    _wifi.ip = newIp.trim();
  }

  Future<bool> setMode(Esp32Mode newMode) async {
    _mode = newMode;
    _wifiFailStreak = 0;
    if (newMode == Esp32Mode.wifi) {
      await _usb.disconnect();
    } else if (newMode == Esp32Mode.usbOtg) {
      await _wifi.disconnect();
    }
    return connect();
  }

  Future<bool> connect() async {
    if (_mode == Esp32Mode.wifi) {
      return _wifi.connect();
    }
    if (_mode == Esp32Mode.usbOtg) {
      return _usb.connect();
    }
    // Modo AUTO: tenta Wi-Fi primeiro; se falhar, usa/conecta USB OTG
    final wifiOk = await _wifi.connect();
    if (wifiOk) {
      _wifiFailStreak = 0;
      return true;
    }
    if (_usb.isConnected) return true;
    return _usb.connect();
  }

  /// Envia `B:95`, `G:92` ou `WAIT` com deduplicação e fallback automático Wi-Fi -> USB.
  Future<bool> sendCommand(String cmd, {bool force = false}) async {
    final now = DateTime.now();
    if (!force &&
        cmd == _lastSentCmd &&
        now.difference(_lastSentAt).inMilliseconds < 600) {
      return isConnected;
    }
    _lastSentCmd = cmd;
    _lastSentAt = now;

    if (_mode == Esp32Mode.usbOtg) {
      if (!_usb.isConnected) await _usb.connect();
      return _usb.sendCommand(cmd);
    }

    // Se no modo AUTO o USB já está ativo (e Wi-Fi offline), envia direto pelo USB sem travar no timeout HTTP
    if (_mode == Esp32Mode.auto && _usb.isConnected && !_wifi.isConnected) {
      return _usb.sendCommand(cmd);
    }

    if (_mode == Esp32Mode.wifi || _wifi.isConnected || _wifiFailStreak < 3) {
      final ok = await _wifi.sendCommand(cmd);
      if (ok) {
        _wifiFailStreak = 0;
        return true;
      }
      _wifiFailStreak++;
    }

    if (_mode == Esp32Mode.auto) {
      if (!_usb.isConnected) await _usb.connect();
      if (_usb.isConnected) {
        return _usb.sendCommand(cmd);
      }
    }
    return false;
  }

  /// Mantém o ESP32 ativo (impede timeout para tela de reconexão) e detecta quedas.
  Future<bool> keepAlive() async {
    if (_wifi.isConnected) {
      final ok = await _wifi.connect();
      if (!ok) {
        _wifiFailStreak++;
      } else {
        _wifiFailStreak = 0;
      }
      return ok;
    }
    if (_usb.isConnected) {
      return _usb.sendCommand('PING');
    }
    return false;
  }

  Future<void> dispose() async {
    await _wifi.disconnect();
    await _usb.dispose();
  }
}
