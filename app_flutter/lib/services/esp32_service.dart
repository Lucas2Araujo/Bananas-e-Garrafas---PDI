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

  WifiHttpEsp32Transport({
    required this.ip,
    this.timeout = const Duration(milliseconds: 800),
  });

  @override
  bool get isConnected => _connected;
  String get lastResponse => _lastResponse;

  @override
  Future<bool> connect() async {
    final host = ip.trim();
    if (host.isEmpty) {
      _connected = false;
      return false;
    }
    try {
      final uri = Uri.parse('http://$host/status');
      final res = await http.get(uri).timeout(timeout);
      final body = res.body.trim().toUpperCase();
      _lastResponse = body;
      _connected = res.statusCode == 200 && (body.contains('OK') || body.contains('ESP'));
      return _connected;
    } catch (_) {
      _connected = false;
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
      return _connected;
    } catch (_) {
      _connected = false;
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
  UsbPort? _port;
  bool _connected = false;

  @override
  bool get isConnected => _connected;

  @override
  Future<bool> connect() async {
    try {
      final devices = await UsbSerial.listDevices();
      if (devices.isEmpty) {
        _connected = false;
        return false;
      }
      final port = await devices.first.create();
      if (port == null) {
        _connected = false;
        return false;
      }
      final opened = await port.open();
      if (!opened) {
        _connected = false;
        return false;
      }
      await port.setDTR(true);
      await port.setRTS(true);
      await port.setPortParameters(
        115200,
        UsbPort.DATABITS_8,
        UsbPort.STOPBITS_1,
        UsbPort.PARITY_NONE,
      );
      _port = port;
      _connected = true;
      return true;
    } catch (_) {
      _connected = false;
      return false;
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
    } catch (_) {
      _connected = false;
      return false;
    }
  }

  @override
  Future<void> disconnect() async {
    await _port?.close();
    _port = null;
    _connected = false;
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

  void setIp(String newIp) {
    _wifi.ip = newIp.trim();
  }

  Future<bool> setMode(Esp32Mode newMode) async {
    _mode = newMode;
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
    // Modo AUTO: tenta Wi-Fi primeiro; se falhar, tenta USB OTG
    final wifiOk = await _wifi.connect();
    if (wifiOk) {
      _wifiFailStreak = 0;
      return true;
    }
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

  Future<void> dispose() async {
    await _wifi.disconnect();
    await _usb.disconnect();
  }
}
