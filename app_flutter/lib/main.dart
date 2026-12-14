import 'dart:async';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'pdi/pdi_isolate.dart';
import 'services/esp32_service.dart';
import 'services/yolo_service.dart';
import 'utils/camera_utils.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  final cameras = await availableCameras();
  runApp(EsteiraPdiApp(cameras: cameras));
}

class EsteiraPdiApp extends StatelessWidget {
  final List<CameraDescription> cameras;

  const EsteiraPdiApp({super.key, required this.cameras});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Esteira PDI — Banana vs. Garrafa',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF000000),
        colorScheme: const ColorScheme.dark(
          surface: Color(0xFF0E0E10),
          primary: Color(0xFF22C55E),
          secondary: Color(0xFFFACC15),
        ),
      ),
      home: EsteiraHomePage(cameras: cameras),
    );
  }
}

class EsteiraHomePage extends StatefulWidget {
  final List<CameraDescription> cameras;

  const EsteiraHomePage({super.key, required this.cameras});

  @override
  State<EsteiraHomePage> createState() => _EsteiraHomePageState();
}

class _EsteiraHomePageState extends State<EsteiraHomePage> {
  CameraController? _cameraController;
  final YoloService _yolo = YoloService();
  final Esp32Service _esp32 = Esp32Service(initialIp: '192.168.4.1');
  final MovingAverageStabilizer _stabilizer = MovingAverageStabilizer(windowSize: 5);
  final TextEditingController _ipController = TextEditingController(text: '192.168.4.1');

  String? _svmJson;
  bool _useYolo = true;
  bool _yoloAvailable = false;
  bool _isProcessing = false;
  DateTime _lastFrameTime = DateTime.fromMillisecondsSinceEpoch(0);
  static const int _minFrameIntervalMs = 250; // ~4 FPS para não travar a UI

  // Estado exibido na UI
  String _detectedState = 'WAIT';
  double _confidence = 0.0;
  int _inferenceMs = 0;
  double _fps = 0.0;
  Rect _activeRoi = YoloService.centralFallbackRect;
  Uint8List? _maskPngBytes;
  bool _espConnected = false;
  String _roiSourceLabel = 'Caixa Fixa';

  @override
  void initState() {
    super.initState();
    _initAll();
  }

  Future<void> _initAll() async {
    _svmJson = await rootBundle.loadString('assets/modelo_svm.json');
    final yoloOk = await _yolo.load();
    if (mounted) {
      setState(() {
        _yoloAvailable = yoloOk;
        _useYolo = yoloOk;
        _roiSourceLabel = yoloOk ? 'YOLO TFLite' : 'Caixa Fixa';
      });
    }

    if (widget.cameras.isNotEmpty) {
      final back = widget.cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => widget.cameras.first,
      );
      final ctrl = CameraController(
        back,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );
      await ctrl.initialize();
      await ctrl.startImageStream(_onCameraFrame);
      if (mounted) {
        setState(() => _cameraController = ctrl);
      }
    }
  }

  Future<void> _onCameraFrame(CameraImage image) async {
    if (_isProcessing || _svmJson == null) return;
    final now = DateTime.now();
    final elapsedSinceLast = now.difference(_lastFrameTime).inMilliseconds;
    if (elapsedSinceLast < _minFrameIntervalMs) return;

    _isProcessing = true;
    final frameStart = DateTime.now();

    try {
      final rgbFrame = cameraImageToRgb(image);

      // 1. ROI: YOLO TFLite ou Caixa Fixa Central
      Rect roiRect = YoloService.centralFallbackRect;
      String roiLabel = 'Caixa Fixa';
      if (_useYolo && _yoloAvailable) {
        final det = _yolo.detectRoi(rgbFrame.rgb, rgbFrame.width, rgbFrame.height);
        if (det != null) {
          roiRect = det.normalizedRect;
          roiLabel = 'YOLO (${det.label})';
        } else {
          roiLabel = 'YOLO -> Fallback';
        }
      }

      // 2. Recorta ROI e executa PDI + SVM no Isolate
      final crop = cropRgbNormalized(rgbFrame.rgb, rgbFrame.width, rgbFrame.height, roiRect);
      final result = await runPdiInferenceIsolate(
        FrameInferenceRequest(
          rgbBytes: crop.rgb,
          width: crop.width,
          height: crop.height,
          svmJson: _svmJson!,
        ),
      );

      // 3. Média móvel (5 frames) + comando ESP32
      final stable = _stabilizer.update(result.prediction, result.foregroundRatio);
      final maskPng = encodeMaskPng(result.maskBytes, result.maskWidth, result.maskHeight);

      final totalMs = DateTime.now().difference(frameStart).inMilliseconds;
      final fpsNow = elapsedSinceLast > 0 ? 1000.0 / elapsedSinceLast : 0.0;
      _lastFrameTime = DateTime.now();

      // Envia comando ao ESP32 em segundo plano (sem travar pipeline)
      unawaited(_esp32.sendCommand(stable.espCommand).then((ok) {
        if (mounted && ok != _espConnected) {
          setState(() => _espConnected = ok);
        }
      }));

      if (mounted) {
        setState(() {
          _detectedState = stable.state;
          _confidence = stable.confidence;
          _inferenceMs = totalMs;
          _fps = fpsNow;
          _activeRoi = roiRect;
          _maskPngBytes = maskPng;
          _roiSourceLabel = roiLabel;
        });
      }
    } catch (_) {
      // Ignora frame corrompido
    } finally {
      _isProcessing = false;
    }
  }

  Future<void> _connectEsp32() async {
    _esp32.setIp(_ipController.text);
    final ok = await _esp32.connect();
    if (mounted) {
      setState(() => _espConnected = ok);
    }
  }

  Future<void> _toggleEspMode(Esp32Mode mode) async {
    final ok = await _esp32.setMode(mode);
    if (mounted) {
      setState(() => _espConnected = ok);
    }
  }

  Color _stateColor() {
    switch (_detectedState) {
      case 'BANANA':
        return const Color(0xFFFACC15); // Amarelo alto contraste
      case 'GARRAFA':
        return const Color(0xFF38BDF8); // Azul ciano alto contraste
      default:
        return const Color(0xFF9CA3AF); // Cinza neutro
    }
  }

  String _stateSubtitle() {
    switch (_detectedState) {
      case 'BANANA':
        return 'ORGÂNICO';
      case 'GARRAFA':
        return 'RECICLÁVEL (PET)';
      default:
        return 'AGUARDANDO ITEM';
    }
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _yolo.dispose();
    _esp32.dispose();
    _ipController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ctrl = _cameraController;
    final stateColor = _stateColor();

    return Scaffold(
      backgroundColor: Colors.black,
      body: SafeArea(
        child: Column(
          children: [
            // Preview da câmera + ROI verde + miniatura da máscara
            Expanded(
              child: Stack(
                fit: StackFit.expand,
                children: [
                  if (ctrl != null && ctrl.value.isInitialized)
                    CameraPreview(ctrl)
                  else
                    const Center(
                      child: CircularProgressIndicator(color: Color(0xFF22C55E)),
                    ),

                  // Caixa verde da ROI
                  CustomPaint(
                    painter: _RoiBoxPainter(
                      normalizedRect: _activeRoi,
                      label: _roiSourceLabel,
                    ),
                  ),

                  // Miniatura da máscara binarizada no canto superior direito
                  if (_maskPngBytes != null)
                    Positioned(
                      top: 12,
                      right: 12,
                      child: Container(
                        width: 108,
                        height: 108,
                        decoration: BoxDecoration(
                          color: Colors.black,
                          border: Border.all(color: const Color(0xFF22C55E), width: 2),
                          borderRadius: BorderRadius.circular(10),
                        ),
                        clipBehavior: Clip.antiAlias,
                        child: Stack(
                          fit: StackFit.expand,
                          children: [
                            Image.memory(
                              _maskPngBytes!,
                              fit: BoxFit.contain,
                              gaplessPlayback: true,
                            ),
                            Positioned(
                              bottom: 2,
                              left: 4,
                              child: Text(
                                'MÁSCARA',
                                style: TextStyle(
                                  fontSize: 9,
                                  fontWeight: FontWeight.bold,
                                  color: Colors.greenAccent.shade200,
                                  backgroundColor: Colors.black87,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                ],
              ),
            ),

            // Card inferior (Modo Esteira)
            Container(
              width: double.infinity,
              padding: const EdgeInsets.fromLTRB(16, 14, 16, 14),
              decoration: const BoxDecoration(
                color: Color(0xFF0E0E10),
                border: Border(top: BorderSide(color: Color(0xFF27272A), width: 1)),
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  // Linha 1: Classe + FPS / ms
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            _detectedState,
                            style: TextStyle(
                              fontSize: 28,
                              fontWeight: FontWeight.w900,
                              color: stateColor,
                              letterSpacing: 1.2,
                            ),
                          ),
                          Text(
                            _stateSubtitle(),
                            style: const TextStyle(
                              fontSize: 12,
                              color: Color(0xFFA1A1AA),
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ],
                      ),
                      Column(
                        crossAxisAlignment: CrossAxisAlignment.end,
                        children: [
                          Text(
                            '${(_confidence * 100).toStringAsFixed(0)}%',
                            style: TextStyle(
                              fontSize: 24,
                              fontWeight: FontWeight.bold,
                              color: stateColor,
                            ),
                          ),
                          Text(
                            '${_fps.toStringAsFixed(1)} FPS • ${_inferenceMs} ms',
                            style: const TextStyle(
                              fontSize: 11,
                              color: Color(0xFFA1A1AA),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),

                  // Barra de confiança
                  ClipRRect(
                    borderRadius: BorderRadius.circular(6),
                    child: LinearProgressIndicator(
                      value: _confidence.clamp(0.0, 1.0),
                      minHeight: 8,
                      backgroundColor: const Color(0xFF27272A),
                      valueColor: AlwaysStoppedAnimation<Color>(stateColor),
                    ),
                  ),
                  const SizedBox(height: 12),

                  // Toggle YOLO vs Caixa Fixa
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      const Text(
                        'Modo ROI:',
                        style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
                      ),
                      SegmentedButton<bool>(
                        segments: [
                          ButtonSegment<bool>(
                            value: true,
                            label: const Text('YOLO TFLite', style: TextStyle(fontSize: 12)),
                            enabled: _yoloAvailable,
                          ),
                          const ButtonSegment<bool>(
                            value: false,
                            label: Text('Caixa Fixa', style: TextStyle(fontSize: 12)),
                          ),
                        ],
                        selected: {_useYolo},
                        onSelectionChanged: (s) {
                          setState(() {
                            _useYolo = s.first;
                            _stabilizer.reset();
                          });
                        },
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),

                  // ESP32: Wi-Fi IP + USB OTG fallback + Status
                  Row(
                    children: [
                      // Indicador de status
                      Container(
                        width: 10,
                        height: 10,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: _espConnected ? const Color(0xFF22C55E) : const Color(0xFFEF4444),
                        ),
                      ),
                      const SizedBox(width: 6),
                      Text(
                        _espConnected ? 'ESP32 OK' : 'Offline',
                        style: TextStyle(
                          fontSize: 12,
                          fontWeight: FontWeight.bold,
                          color: _espConnected ? const Color(0xFF22C55E) : const Color(0xFFEF4444),
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: SizedBox(
                          height: 36,
                          child: TextField(
                            controller: _ipController,
                            enabled: _esp32.mode == Esp32Mode.wifi,
                            style: const TextStyle(fontSize: 13),
                            decoration: const InputDecoration(
                              hintText: 'IP ESP32 (ex: 192.168.4.1)',
                              contentPadding: EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                              border: OutlineInputBorder(),
                            ),
                            onSubmitted: (_) => _connectEsp32(),
                          ),
                        ),
                      ),
                      const SizedBox(width: 6),
                      IconButton.filledTonal(
                        tooltip: 'Conectar ESP32',
                        onPressed: _connectEsp32,
                        icon: const Icon(Icons.link, size: 18),
                      ),
                      const SizedBox(width: 4),
                      ChoiceChip(
                        label: Text(
                          _esp32.mode == Esp32Mode.wifi ? 'Wi-Fi' : 'USB OTG',
                          style: const TextStyle(fontSize: 11),
                        ),
                        selected: true,
                        onSelected: (_) => _toggleEspMode(
                          _esp32.mode == Esp32Mode.wifi ? Esp32Mode.usbOtg : Esp32Mode.wifi,
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _RoiBoxPainter extends CustomPainter {
  final Rect normalizedRect;
  final String label;

  _RoiBoxPainter({required this.normalizedRect, required this.label});

  @override
  void paint(Canvas canvas, Size size) {
    final rect = Rect.fromLTRB(
      normalizedRect.left * size.width,
      normalizedRect.top * size.height,
      normalizedRect.right * size.width,
      normalizedRect.bottom * size.height,
    );

    final paint = Paint()
      ..color = const Color(0xFF22C55E)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0;

    canvas.drawRRect(RRect.fromRectAndRadius(rect, const Radius.circular(8)), paint);

    final tp = TextPainter(
      text: TextSpan(
        text: ' $label ',
        style: const TextStyle(
          color: Colors.black,
          backgroundColor: Color(0xFF22C55E),
          fontSize: 11,
          fontWeight: FontWeight.bold,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, Offset(rect.left, (rect.top - 18).clamp(4.0, size.height - 20)));
  }

  @override
  bool shouldRepaint(covariant _RoiBoxPainter oldDelegate) =>
      oldDelegate.normalizedRect != normalizedRect || oldDelegate.label != label;
}
