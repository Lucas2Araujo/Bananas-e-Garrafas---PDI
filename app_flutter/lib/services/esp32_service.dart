import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:usb_serial/usb_serial.dart';

enum Esp32Mode { wifi, usbOtg }

/// Interface modular para transporte com o ESP32 (Wi-Fi HTTP, USB Serial OTG, futuro BLE).
abstract class Esp32Transport {
  bool get isConnected;
  Future<bool> connect();
  Future<bool> sendCommand(String command);
  Future<void> disconnect();
}

/// Transporte padrão via Wi-Fi local (HTTP GET http://<IP>/cmd?c=B:96).
class WifiHttpEsp32Transport implements Esp32Transport {
  String ip;
  final Duration timeout;
  bool _connected = false;

  WifiHttpEsp32Transport({
    required this.ip,
    this.timeout = const Duration(milliseconds: 900),
  });

  @override
  bool get isConnected => _connected;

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
      _connected = res.statusCode == 200;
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
      final uri = Uri.parse('http://$host/cmd?c=${Uri.encodeQueryComponent(command)}');
      final res = await http.get(uri).timeout(timeout);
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

/// Transporte fallback via USB Serial OTG (115200 baud, compatível com `esp_esteira.ino`).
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
      final bytes = Uint8List.fromList(utf8.encode('$command\n'));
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

/// Serviço unificado de comunicação com o ESP32:
/// - Prioriza Wi-Fi local (HTTP GET).
/// - Suporta USB Serial OTG como fallback imediato (cabo OTG na hora).
/// - Evita flood enviando apenas quando o comando muda ou a cada intervalo mínimo.
class Esp32Service {
  Esp32Mode _mode = Esp32Mode.wifi;
  final WifiHttpEsp32Transport _wifi;
  final UsbOtgEsp32Transport _usb = UsbOtgEsp32Transport();

  String _lastSentCmd = '';
  DateTime _lastSentAt = DateTime.fromMillisecondsSinceEpoch(0);

  Esp32Service({String initialIp = '192.168.4.1'})
      : _wifi = WifiHttpEsp32Transport(ip: initialIp);

  Esp32Mode get mode => _mode;
  String get ip => _wifi.ip;
  bool get isConnected => _activeTransport.isConnected;

  Esp32Transport get _activeTransport =>
      _mode == Esp32Mode.wifi ? _wifi : _usb;

  void setIp(String newIp) {
    _wifi.ip = newIp.trim();
  }

  Future<bool> setMode(Esp32Mode newMode) async {
    if (_mode == newMode) return isConnected;
    await _activeTransport.disconnect();
    _mode = newMode;
    return connect();
  }

  Future<bool> connect() => _activeTransport.connect();

  /// Envia `B:96`, `G:94` ou `WAIT` com deduplicação básica (evita saturar o ESP32).
  Future<bool> sendCommand(String cmd, {bool force = false}) async {
    final now = DateTime.now();
    if (!force &&
        cmd == _lastSentCmd &&
        now.difference(_lastSentAt).inMilliseconds < 800) {
      return isConnected;
    }
    _lastSentCmd = cmd;
    _lastSentAt = now;

    final ok = await _activeTransport.sendCommand(cmd);
    // Se falhar no Wi-Fi e o USB estiver conectado, tenta fallback silencioso
    if (!ok && _mode == Esp32Mode.wifi && _usb.isConnected) {
      return _usb.sendCommand(cmd);
    }
    return ok;
  }

  Future<void> dispose() async {
    await _wifi.disconnect();
    await _usb.disconnect();
  }
}
