import 'dart:async';
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'pdi/pdi_isolate.dart';
import 'pdi/pdi_pipeline.dart';
import 'pdi/pdi_worker.dart';
import 'pdi/svm_classifier.dart';
import 'screens/validation_tab.dart';
import 'services/esp32_service.dart';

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
      home: EsteiraShellPage(cameras: cameras),
    );
  }
}

class EsteiraShellPage extends StatefulWidget {
  final List<CameraDescription> cameras;

  const EsteiraShellPage({super.key, required this.cameras});

  @override
  State<EsteiraShellPage> createState() => _EsteiraShellPageState();
}

class _EsteiraShellPageState extends State<EsteiraShellPage> {
  int _tabIndex = 0; // 0 = Esteira (Ao Vivo), 1 = Validação (Foto/Galeria)

  // Câmera + Exposição (EV)
  CameraController? _cameraController;
  int _cameraIndex = 0;
  ResolutionPreset _resolution = ResolutionPreset.low; // ~320p = super fluido
  bool _streamActive = false;
  double _minExposure = -2.0;
  double _maxExposure = 2.0;
  double _exposureOffset = 0.0;
  bool _showQuickLightBar = false;

  // Worker persistente (contém todos os modelos do manifest + YOLO 256 + YOLO 320)
  PdiWorker? _worker;
  List<ModelDescriptor> _models = [];
  final Map<String, ModelVizData?> _modelVizMap = {};
  final Esp32Service _esp32 = Esp32Service(initialIp: '192.168.4.1');
  final MovingAverageStabilizer _stabilizer = MovingAverageStabilizer(windowSize: 5);
  final TextEditingController _ipController = TextEditingController(text: '192.168.4.1');

  // Configurações do Modo Ao Vivo
  int _targetFps = 12; // 2, 4, 8, 12, 15, 20, 30
  String _liveModelId = 'estavel_6d_svm';
  String _defaultValidationModelId = 'enxuto_13d_svm';
  PdiConfig _liveConfig = PdiConfig.padraoModelo;
  RoiMode _liveRoiMode = RoiMode.yolo256;

  ModelDescriptor? _findModel(String id) {
    for (final m in _models) {
      if (m.id == id) return m;
    }
    return _models.isNotEmpty ? _models.first : null;
  }

  // Controle de throttling + reconexão automática ESP32
  bool _isProcessing = false;
  DateTime _lastFrameTime = DateTime.fromMillisecondsSinceEpoch(0);
  Timer? _espHeartbeat;

  // Estado da UI Ao Vivo
  String _detectedState = 'WAIT';
  double _confidence = 0.0;
  int _inferenceMs = 0;
  double _fps = 0.0;
  Rect _activeRoi = const Rect.fromLTWH(0.20, 0.20, 0.60, 0.60);
  Uint8List? _maskPngBytes;
  bool _espConnected = false;
  String _roiSourceLabel = 'YOLO 256';

  @override
  void initState() {
    super.initState();
    _initAll();
  }

  Future<Uint8List?> _tryLoadAssetBytes(String path) async {
    try {
      final bd = await rootBundle.load(path);
      return bd.buffer.asUint8List(bd.offsetInBytes, bd.lengthInBytes);
    } catch (_) {
      return null;
    }
  }

  Future<void> _initAll() async {
    final manifestStr = await rootBundle.loadString('assets/modelos_manifest.json');
    final models = ModelDescriptor.parseManifest(manifestStr);
    final Map<String, String> modelJsons = {};

    for (final m in models) {
      try {
        final jsonStr = await rootBundle.loadString(m.asset);
        modelJsons[m.id] = jsonStr;
        _modelVizMap[m.id] = SvmClassifier.fromJsonString(jsonStr).viz;
      } catch (_) {
        // Ignora modelo cujo asset não exista
      }
    }

    final loadedModels = models.where((m) => modelJsons.containsKey(m.id)).toList();
    final liveDefault = loadedModels.firstWhere(
      (m) => m.defaultLive,
      orElse: () => loadedModels.first,
    );
    final valDefault = loadedModels.firstWhere(
      (m) => m.defaultValidation,
      orElse: () => loadedModels.first,
    );

    final yolo256Bytes = await _tryLoadAssetBytes('assets/yolo26n_256_fp32.tflite');
    final yolo320Bytes = await _tryLoadAssetBytes('assets/yolo26n_320_fp32.tflite');

    final worker = await PdiWorker.spawn(
      modelJsons: modelJsons,
      yolo256Bytes: yolo256Bytes,
      yolo320Bytes: yolo320Bytes,
    );

    if (mounted) {
      setState(() {
        _worker = worker;
        _models = loadedModels;
        _liveModelId = liveDefault.id;
        _defaultValidationModelId = valDefault.id;
        _liveConfig = liveDefault.defaultPdiConfig;
        if (!worker.hasYolo256 && !worker.hasYolo320) {
          _liveRoiMode = RoiMode.pdiClassico;
          _roiSourceLabel = 'ROI PDI Clássico';
        }
      });
    }

    // Conecta automaticamente ao ESP32 (Wi-Fi 192.168.4.1 ou USB OTG) e mantém keepalive/reconexão
    unawaited(_connectEsp32());
    _espHeartbeat = Timer.periodic(const Duration(seconds: 4), (_) {
      if (!_espConnected) {
        unawaited(_connectEsp32());
      } else {
        unawaited(_esp32.keepAlive().then((ok) {
          if (mounted && ok != _espConnected) {
            setState(() => _espConnected = ok);
          }
        }));
      }
    });

    if (widget.cameras.isNotEmpty) {
      final backIdx = widget.cameras.indexWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
      );
      _cameraIndex = backIdx >= 0 ? backIdx : 0;
      await _initCamera(_cameraIndex);
    }
  }

  Future<void> _initCamera(int index) async {
    if (widget.cameras.isEmpty) return;
    final oldCtrl = _cameraController;
    _cameraController = null;
    _streamActive = false;
    if (oldCtrl != null) {
      try {
        if (oldCtrl.value.isStreamingImages) {
          await oldCtrl.stopImageStream();
        }
        await oldCtrl.dispose();
      } catch (_) {}
    }

    final ctrl = CameraController(
      widget.cameras[index],
      _resolution,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );
    await ctrl.initialize();
    double minEv = -2.0;
    double maxEv = 2.0;
    try {
      minEv = await ctrl.getMinExposureOffset();
      maxEv = await ctrl.getMaxExposureOffset();
    } catch (_) {}

    if (_tabIndex == 0) {
      await ctrl.startImageStream(_onCameraFrame);
      _streamActive = true;
    }
    if (mounted) {
      setState(() {
        _cameraController = ctrl;
        _minExposure = minEv;
        _maxExposure = maxEv;
        _exposureOffset = 0.0;
        _stabilizer.reset();
      });
    }
  }

  Future<void> _setExposureOffset(double value) async {
    final ctrl = _cameraController;
    final clamped = value.clamp(_minExposure, _maxExposure);
    setState(() => _exposureOffset = clamped);
    if (ctrl != null && ctrl.value.isInitialized) {
      try {
        await ctrl.setExposureOffset(clamped);
      } catch (_) {}
    }
  }

  Future<void> _switchCamera() async {
    if (widget.cameras.length < 2) return;
    _cameraIndex = (_cameraIndex + 1) % widget.cameras.length;
    await _initCamera(_cameraIndex);
  }

  Future<void> _onTabChanged(int newIndex) async {
    if (newIndex == _tabIndex) return;
    setState(() => _tabIndex = newIndex);
    final ctrl = _cameraController;
    if (ctrl == null || !ctrl.value.isInitialized) return;

    try {
      if (newIndex == 1 && _streamActive) {
        await ctrl.stopImageStream();
        _streamActive = false;
      } else if (newIndex == 0 && !_streamActive) {
        await ctrl.startImageStream(_onCameraFrame);
        _streamActive = true;
      }
    } catch (_) {}
  }

  Future<void> _onCameraFrame(CameraImage image) async {
    final worker = _worker;
    if (_isProcessing || worker == null || _tabIndex != 0) return;

    final int minIntervalMs = _targetFps >= 30 ? 0 : (1000 / _targetFps).round();
    final now = DateTime.now();
    final elapsedSinceLast = now.difference(_lastFrameTime).inMilliseconds;
    if (elapsedSinceLast < minIntervalMs) return;

    if (image.format.group != ImageFormatGroup.yuv420 || image.planes.length < 3) {
      return;
    }

    _isProcessing = true;
    final frameStart = DateTime.now();

    try {
      final camDesc = widget.cameras[_cameraIndex];
      final bool isFront = camDesc.lensDirection == CameraLensDirection.front;

      // ZERO processamento pesado na UI thread: tudo (rotação 90°, YOLO, PDI, SVM, PNG) roda no Isolate!
      final result = await worker.processLiveYuv(
        yBytes: Uint8List.fromList(image.planes[0].bytes),
        uBytes: Uint8List.fromList(image.planes[1].bytes),
        vBytes: Uint8List.fromList(image.planes[2].bytes),
        width: image.width,
        height: image.height,
        yRowStride: image.planes[0].bytesPerRow,
        uvRowStride: image.planes[1].bytesPerRow,
        uvPixelStride: image.planes[1].bytesPerPixel ?? 1,
        sensorOrientation: camDesc.sensorOrientation,
        mirrorHorizontal: isFront,
        roiMode: _liveRoiMode,
        modelId: _liveModelId,
        config: _liveConfig,
      );

      final stable = _stabilizer.update(result.prediction, result.foregroundRatio);
      final totalMs = DateTime.now().difference(frameStart).inMilliseconds;
      final fpsNow = elapsedSinceLast > 0 ? 1000.0 / elapsedSinceLast : 0.0;
      _lastFrameTime = DateTime.now();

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
          _activeRoi = Rect.fromLTRB(
            result.roiLeft,
            result.roiTop,
            result.roiRight,
            result.roiBottom,
          );
          _maskPngBytes = result.maskPng;
          _roiSourceLabel = result.roiLabel;
        });
      }
    } catch (_) {
      // Ignora frame descartado
    } finally {
      _isProcessing = false;
    }
  }

  Future<void> _connectEsp32() async {
    _esp32.setIp(_ipController.text);
    final ok = await _esp32.connect();
    if (mounted) setState(() => _espConnected = ok);
  }

  Future<void> _toggleEspMode(Esp32Mode mode) async {
    final ok = await _esp32.setMode(mode);
    if (mounted) setState(() => _espConnected = ok);
  }

  void _openEsp32Sheet() {
    String feedbackMsg = '';
    bool testing = false;

    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: const Color(0xFF111114),
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(18)),
      ),
      builder: (ctx) {
        return StatefulBuilder(
          builder: (ctx, setSheetState) {
            Future<void> runTest(String cmd, String desc) async {
              setSheetState(() {
                testing = true;
                feedbackMsg = 'Enviando $cmd...';
              });
              _esp32.setIp(_ipController.text);
              final ok = await _esp32.sendCommand(cmd, force: true);
              if (mounted) setState(() => _espConnected = ok);
              setSheetState(() {
                testing = false;
                feedbackMsg = ok
                    ? '✓ $desc enviado (${_esp32.activeChannelLabel})'
                    : '✗ Sem resposta do ESP32. Conecte no Wi-Fi "${Esp32Service.defaultSsid}" ou cabo OTG.';
              });
            }

            return SafeArea(
              child: Padding(
                padding: EdgeInsets.fromLTRB(
                  16,
                  14,
                  16,
                  MediaQuery.of(ctx).viewInsets.bottom + 18,
                ),
                child: SingleChildScrollView(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Row(
                            children: [
                              Container(
                                width: 11,
                                height: 11,
                                decoration: BoxDecoration(
                                  shape: BoxShape.circle,
                                  color: _espConnected
                                      ? const Color(0xFF22C55E)
                                      : const Color(0xFFEF4444),
                                ),
                              ),
                              const SizedBox(width: 8),
                              Text(
                                _espConnected
                                    ? 'ESP32 ${_esp32.activeChannelLabel}'
                                    : 'Conectar ao ESP32',
                                style: const TextStyle(
                                  fontSize: 16,
                                  fontWeight: FontWeight.w800,
                                ),
                              ),
                            ],
                          ),
                          IconButton(
                            onPressed: () => Navigator.pop(ctx),
                            icon: const Icon(Icons.close_rounded),
                          ),
                        ],
                      ),
                      const Divider(color: Color(0xFF27272A)),

                      // Cartão de instruções rápidas do Wi-Fi AP do ESP32
                      Container(
                        width: double.infinity,
                        padding: const EdgeInsets.all(10),
                        decoration: BoxDecoration(
                          color: const Color(0xFF18181B),
                          borderRadius: BorderRadius.circular(10),
                          border: Border.all(color: const Color(0xFF27272A)),
                        ),
                        child: const Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              'Wi-Fi direto do ESP32 (sem roteador)',
                              style: TextStyle(
                                fontSize: 12,
                                fontWeight: FontWeight.w700,
                                color: Color(0xFF22C55E),
                              ),
                            ),
                            SizedBox(height: 4),
                            Text(
                              'Rede: ${Esp32Service.defaultSsid}   •   Senha: ${Esp32Service.defaultPass}\nIP fixo: ${Esp32Service.defaultIp}',
                              style: TextStyle(fontSize: 12, color: Colors.white),
                            ),
                            SizedBox(height: 4),
                            Text(
                              'Dica Android: se aparecer "Sem internet", toque em Manter conectado (ou desligue os dados móveis durante a demo).',
                              style: TextStyle(fontSize: 10, color: Color(0xFFA1A1AA)),
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(height: 12),

                      // Modo Auto / Wi-Fi / USB OTG
                      const Text('Modo de Conexão', style: TextStyle(fontSize: 12, color: Color(0xFFA1A1AA))),
                      const SizedBox(height: 6),
                      SegmentedButton<Esp32Mode>(
                        segments: const [
                          ButtonSegment(value: Esp32Mode.auto, label: Text('Auto', style: TextStyle(fontSize: 11))),
                          ButtonSegment(value: Esp32Mode.wifi, label: Text('Wi-Fi', style: TextStyle(fontSize: 11))),
                          ButtonSegment(value: Esp32Mode.usbOtg, label: Text('USB OTG', style: TextStyle(fontSize: 11))),
                        ],
                        selected: {_esp32.mode},
                        onSelectionChanged: (s) async {
                          setSheetState(() => testing = true);
                          await _toggleEspMode(s.first);
                          setSheetState(() {
                            testing = false;
                            feedbackMsg = _espConnected
                                ? '✓ Conectado via ${_esp32.activeChannelLabel}'
                                : '✗ ${_esp32.lastError.isNotEmpty ? _esp32.lastError : "ESP32 não encontrado"}';
                          });
                        },
                      ),
                      const SizedBox(height: 10),

                      // Campo de IP + Botão Conectar Agora
                      Row(
                        children: [
                          Expanded(
                            child: SizedBox(
                              height: 40,
                              child: TextField(
                                controller: _ipController,
                                enabled: _esp32.mode != Esp32Mode.usbOtg,
                                style: const TextStyle(fontSize: 13),
                                decoration: const InputDecoration(
                                  labelText: 'IP do ESP32',
                                  contentPadding: EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                                  border: OutlineInputBorder(),
                                ),
                              ),
                            ),
                          ),
                          const SizedBox(width: 8),
                          FilledButton.icon(
                            onPressed: testing
                                ? null
                                : () async {
                                    setSheetState(() {
                                      testing = true;
                                      feedbackMsg = _esp32.mode == Esp32Mode.usbOtg
                                          ? 'Conectando via USB OTG...'
                                          : 'Testando conexão...';
                                    });
                                    await _connectEsp32();
                                    setSheetState(() {
                                      testing = false;
                                      feedbackMsg = _espConnected
                                          ? '✓ Conectado (${_esp32.activeChannelLabel})!'
                                          : '✗ ${_esp32.lastError.isNotEmpty ? _esp32.lastError : "Sem resposta em ${_ipController.text}"}';
                                    });
                                  },
                            icon: const Icon(Icons.wifi_find_rounded, size: 16),
                            label: const Text('Conectar'),
                          ),
                        ],
                      ),
                      const SizedBox(height: 14),

                      // Botões de Teste Rápido de Hardware (Buzzer + LEDs + LCD)
                      const Text(
                        'Testar Hardware Agora (LEDs + LCD + Buzzer)',
                        style: TextStyle(fontSize: 12, color: Color(0xFFA1A1AA)),
                      ),
                      const SizedBox(height: 8),
                      Row(
                        children: [
                          Expanded(
                            child: FilledButton.tonal(
                              onPressed: testing ? null : () => runTest('B:95', 'Banana 95%'),
                              child: const Text('Banana', style: TextStyle(fontSize: 12)),
                            ),
                          ),
                          const SizedBox(width: 6),
                          Expanded(
                            child: FilledButton.tonal(
                              onPressed: testing ? null : () => runTest('G:95', 'Garrafa 95%'),
                              child: const Text('Garrafa', style: TextStyle(fontSize: 12)),
                            ),
                          ),
                          const SizedBox(width: 6),
                          Expanded(
                            child: OutlinedButton(
                              onPressed: testing ? null : () => runTest('WAIT', 'WAIT'),
                              child: const Text('WAIT', style: TextStyle(fontSize: 12)),
                            ),
                          ),
                        ],
                      ),
                      if (feedbackMsg.isNotEmpty) ...[
                        const SizedBox(height: 10),
                        Text(
                          feedbackMsg,
                          style: TextStyle(
                            fontSize: 12,
                            color: feedbackMsg.startsWith('✓')
                                ? const Color(0xFF22C55E)
                                : const Color(0xFFFACC15),
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
              ),
            );
          },
        );
      },
    );
  }

  void _openSettingsSheet() {
    final w = _worker;
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: const Color(0xFF111114),
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(18)),
      ),
      builder: (ctx) {
        return StatefulBuilder(
          builder: (ctx, setSheetState) {
            return SafeArea(
              child: Padding(
                padding: EdgeInsets.fromLTRB(
                  16,
                  14,
                  16,
                  MediaQuery.of(ctx).viewInsets.bottom + 18,
                ),
                child: SingleChildScrollView(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          const Text(
                            'Configurações (Modo Esteira)',
                            style: TextStyle(fontSize: 16, fontWeight: FontWeight.w800),
                          ),
                          IconButton(
                            onPressed: () => Navigator.pop(ctx),
                            icon: const Icon(Icons.close_rounded),
                          ),
                        ],
                      ),
                      const Divider(color: Color(0xFF27272A)),

                      // FPS Alvo até 30 (Máx)
                      const Text(
                        'Taxa de Processamento (FPS alvo)',
                        style: TextStyle(fontSize: 12, color: Color(0xFFA1A1AA)),
                      ),
                      const SizedBox(height: 6),
                      Wrap(
                        spacing: 6,
                        runSpacing: 4,
                        children: [2, 4, 8, 12, 15, 20, 30].map((fps) {
                          return ChoiceChip(
                            label: Text(
                              fps == 30 ? 'Máx (30)' : '$fps FPS',
                              style: const TextStyle(fontSize: 11),
                            ),
                            selected: _targetFps == fps,
                            onSelected: (_) {
                              setState(() => _targetFps = fps);
                              setSheetState(() {});
                            },
                          );
                        }).toList(),
                      ),
                      const SizedBox(height: 12),

                      // Modo ROI (4 opções: YOLO 256 Leve, YOLO 320 Preciso, PDI Clássico, Caixa Fixa)
                      const Text(
                        'Detector de ROI (100% em background)',
                        style: TextStyle(fontSize: 12, color: Color(0xFFA1A1AA)),
                      ),
                      const SizedBox(height: 6),
                      Wrap(
                        spacing: 6,
                        runSpacing: 4,
                        children: [
                          ChoiceChip(
                            label: const Text('YOLO 256 (Leve)', style: TextStyle(fontSize: 11)),
                            selected: _liveRoiMode == RoiMode.yolo256,
                            onSelected: (w?.hasYolo256 ?? false)
                                ? (_) {
                                    setState(() {
                                      _liveRoiMode = RoiMode.yolo256;
                                      _stabilizer.reset();
                                    });
                                    setSheetState(() {});
                                  }
                                : null,
                          ),
                          ChoiceChip(
                            label: const Text('YOLO 320 (Preciso)', style: TextStyle(fontSize: 11)),
                            selected: _liveRoiMode == RoiMode.yolo320,
                            onSelected: (w?.hasYolo320 ?? false)
                                ? (_) {
                                    setState(() {
                                      _liveRoiMode = RoiMode.yolo320;
                                      _stabilizer.reset();
                                    });
                                    setSheetState(() {});
                                  }
                                : null,
                          ),
                          ChoiceChip(
                            label: const Text('PDI Clássico', style: TextStyle(fontSize: 11)),
                            selected: _liveRoiMode == RoiMode.pdiClassico,
                            onSelected: (_) {
                              setState(() {
                                _liveRoiMode = RoiMode.pdiClassico;
                                _stabilizer.reset();
                              });
                              setSheetState(() {});
                            },
                          ),
                          ChoiceChip(
                            label: const Text('Caixa Fixa', style: TextStyle(fontSize: 11)),
                            selected: _liveRoiMode == RoiMode.caixaFixa,
                            onSelected: (_) {
                              setState(() {
                                _liveRoiMode = RoiMode.caixaFixa;
                                _stabilizer.reset();
                              });
                              setSheetState(() {});
                            },
                          ),
                        ],
                      ),
                      const SizedBox(height: 12),

                      // Resolução da câmera
                      const Text(
                        'Resolução da Câmera',
                        style: TextStyle(fontSize: 12, color: Color(0xFFA1A1AA)),
                      ),
                      const SizedBox(height: 6),
                      SegmentedButton<ResolutionPreset>(
                        segments: const [
                          ButtonSegment(value: ResolutionPreset.low, label: Text('Baixa (320p)', style: TextStyle(fontSize: 12))),
                          ButtonSegment(value: ResolutionPreset.medium, label: Text('Média (480p)', style: TextStyle(fontSize: 12))),
                        ],
                        selected: {_resolution},
                        onSelectionChanged: (s) async {
                          setState(() => _resolution = s.first);
                          setSheetState(() {});
                          await _initCamera(_cameraIndex);
                        },
                      ),
                      const SizedBox(height: 12),

                      // Modelo de classificação (carregado dinamicamente de modelos_manifest.json)
                      const Text(
                        'Modelo Classificador (pré-treinado)',
                        style: TextStyle(fontSize: 12, color: Color(0xFFA1A1AA)),
                      ),
                      const SizedBox(height: 6),
                      Wrap(
                        spacing: 6,
                        runSpacing: 4,
                        children: _models.map((m) {
                          return ChoiceChip(
                            label: Text(
                              '${m.label} (${m.f1Mean.toStringAsFixed(1)}%)',
                              style: const TextStyle(fontSize: 11),
                            ),
                            selected: _liveModelId == m.id,
                            onSelected: (_) {
                              setState(() {
                                _liveModelId = m.id;
                                _liveConfig = m.defaultPdiConfig;
                                _stabilizer.reset();
                              });
                              setSheetState(() {});
                            },
                          );
                        }).toList(),
                      ),
                      const SizedBox(height: 12),

                      // Gama Ao Vivo
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Text(
                            'Gama Ao Vivo: ${_liveConfig.gamma.toStringAsFixed(1)}',
                            style: const TextStyle(fontSize: 12, color: Color(0xFFA1A1AA)),
                          ),
                          TextButton(
                            onPressed: () {
                              setState(() => _liveConfig = PdiConfig.padraoModelo);
                              setSheetState(() {});
                            },
                            child: const Text('Resetar PDI', style: TextStyle(fontSize: 11)),
                          ),
                        ],
                      ),
                      Slider(
                        value: _liveConfig.gamma,
                        min: 0.5,
                        max: 3.0,
                        divisions: 25,
                        onChanged: (v) {
                          setState(() => _liveConfig = _liveConfig.copyWith(gamma: v));
                          setSheetState(() {});
                        },
                      ),
                      const SizedBox(height: 8),

                      // ESP32
                      const Text(
                        'Comunicação ESP32',
                        style: TextStyle(fontSize: 12, color: Color(0xFFA1A1AA)),
                      ),
                      const SizedBox(height: 6),
                      Row(
                        children: [
                          Expanded(
                            child: SizedBox(
                              height: 38,
                              child: TextField(
                                controller: _ipController,
                                enabled: _esp32.mode != Esp32Mode.usbOtg,
                                style: const TextStyle(fontSize: 13),
                                decoration: const InputDecoration(
                                  hintText: 'IP ESP32 (192.168.4.1)',
                                  contentPadding: EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                                  border: OutlineInputBorder(),
                                ),
                              ),
                            ),
                          ),
                          const SizedBox(width: 6),
                          FilledButton.tonal(
                            onPressed: () async {
                              await _connectEsp32();
                              setSheetState(() {});
                            },
                            child: const Text('Conectar', style: TextStyle(fontSize: 12)),
                          ),
                          const SizedBox(width: 6),
                          ChoiceChip(
                            label: Text(
                              _esp32.mode == Esp32Mode.auto
                                  ? 'Auto'
                                  : (_esp32.mode == Esp32Mode.wifi ? 'Wi-Fi' : 'USB'),
                              style: const TextStyle(fontSize: 11),
                            ),
                            selected: true,
                            onSelected: (_) async {
                              final nextMode = switch (_esp32.mode) {
                                Esp32Mode.auto => Esp32Mode.wifi,
                                Esp32Mode.wifi => Esp32Mode.usbOtg,
                                Esp32Mode.usbOtg => Esp32Mode.auto,
                              };
                              await _toggleEspMode(nextMode);
                              setSheetState(() {});
                            },
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        );
      },
    );
  }

  Color _stateColor() {
    switch (_detectedState) {
      case 'BANANA':
        return const Color(0xFFFACC15);
      case 'GARRAFA':
        return const Color(0xFF38BDF8);
      default:
        return const Color(0xFF9CA3AF);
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
    _espHeartbeat?.cancel();
    _cameraController?.dispose();
    _worker?.dispose();
    _esp32.dispose();
    _ipController.dispose();
    super.dispose();
  }

  Widget _buildLiveTab() {
    final ctrl = _cameraController;
    final stateColor = _stateColor();

    return Column(
      children: [
        Expanded(
          child: Container(
            color: Colors.black,
            child: Stack(
              fit: StackFit.expand,
              children: [
                // Preview com proporção REAL da câmera (sem achatamento na traseira nem frontal!)
                // e caixa verde da ROI no mesmo espaço de coordenadas exato do preview.
                if (ctrl != null && ctrl.value.isInitialized)
                  Center(
                    child: AspectRatio(
                      aspectRatio: 1.0 / ctrl.value.aspectRatio,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          CameraPreview(ctrl),
                          CustomPaint(
                            painter: _RoiBoxPainter(
                              normalizedRect: _activeRoi,
                              label: _roiSourceLabel,
                            ),
                          ),
                        ],
                      ),
                    ),
                  )
                else
                  const Center(
                    child: CircularProgressIndicator(color: Color(0xFF22C55E)),
                  ),

                // Botões discretos no canto superior esquerdo: Alternar Câmera + Config
                Positioned(
                  top: 10,
                  left: 10,
                  child: Row(
                    children: [
                      if (widget.cameras.length > 1)
                        _GlassIconButton(
                          icon: Icons.cameraswitch_rounded,
                          tooltip: 'Alternar câmera',
                          onTap: _switchCamera,
                        ),
                      const SizedBox(width: 8),
                      _GlassIconButton(
                        icon: Icons.tune_rounded,
                        tooltip: 'Configurações',
                        onTap: _openSettingsSheet,
                      ),
                      const SizedBox(width: 8),
                      _GlassIconButton(
                        icon: _espConnected ? Icons.wifi_rounded : Icons.wifi_off_rounded,
                        tooltip: 'ESP32 (Conectar / Testar)',
                        onTap: _openEsp32Sheet,
                      ),
                      const SizedBox(width: 8),
                      _GlassIconButton(
                        icon: Icons.brightness_6_rounded,
                        tooltip: 'Ajuste rápido de Brilho (EV) e Gama',
                        onTap: () => setState(() => _showQuickLightBar = !_showQuickLightBar),
                      ),
                    ],
                  ),
                ),

                // Barra flutuante discreta de Brilho (Exposição EV) + Gama + Orientação ao vivo
                if (_showQuickLightBar)
                  Positioned(
                    left: 10,
                    right: 10,
                    bottom: 10,
                    child: Container(
                      padding: const EdgeInsets.fromLTRB(12, 8, 12, 8),
                      decoration: BoxDecoration(
                        color: const Color(0xD90E0E10),
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(color: const Color(0xFF27272A)),
                      ),
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Row(
                            children: [
                              const Icon(Icons.exposure_rounded, size: 16, color: Color(0xFFFACC15)),
                              const SizedBox(width: 6),
                              SizedBox(
                                width: 68,
                                child: Text(
                                  'EV: ${_exposureOffset >= 0 ? "+" : ""}${_exposureOffset.toStringAsFixed(1)}',
                                  style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w700),
                                ),
                              ),
                              Expanded(
                                child: SliderTheme(
                                  data: SliderTheme.of(context).copyWith(
                                    trackHeight: 3,
                                    thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 7),
                                    overlayShape: const RoundSliderOverlayShape(overlayRadius: 14),
                                  ),
                                  child: Slider(
                                    value: _exposureOffset.clamp(_minExposure, _maxExposure),
                                    min: _minExposure,
                                    max: _maxExposure > _minExposure ? _maxExposure : _minExposure + 0.1,
                                    onChanged: _setExposureOffset,
                                  ),
                                ),
                              ),
                            ],
                          ),
                          Row(
                            children: [
                              const Icon(Icons.tonality_rounded, size: 16, color: Color(0xFF22C55E)),
                              const SizedBox(width: 6),
                              SizedBox(
                                width: 68,
                                child: Text(
                                  'Gama: ${_liveConfig.gamma.toStringAsFixed(1)}',
                                  style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w700),
                                ),
                              ),
                              Expanded(
                                child: SliderTheme(
                                  data: SliderTheme.of(context).copyWith(
                                    trackHeight: 3,
                                    thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 7),
                                    overlayShape: const RoundSliderOverlayShape(overlayRadius: 14),
                                  ),
                                  child: Slider(
                                    value: _liveConfig.gamma,
                                    min: 0.5,
                                    max: 3.0,
                                    divisions: 25,
                                    onChanged: (v) => setState(
                                      () => _liveConfig = _liveConfig.copyWith(gamma: v),
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ),
                          Row(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            children: [
                              Wrap(
                                spacing: 4,
                                children: [
                                  ChoiceChip(
                                    label: const Text('Auto', style: TextStyle(fontSize: 10)),
                                    visualDensity: VisualDensity.compact,
                                    selected: _liveConfig.orientacao == PdiOrientacao.auto,
                                    onSelected: (_) => setState(() => _liveConfig =
                                        _liveConfig.copyWith(orientacao: PdiOrientacao.auto)),
                                  ),
                                  ChoiceChip(
                                    label: const Text('Normal', style: TextStyle(fontSize: 10)),
                                    visualDensity: VisualDensity.compact,
                                    selected: _liveConfig.orientacao == PdiOrientacao.normal,
                                    onSelected: (_) => setState(() => _liveConfig =
                                        _liveConfig.copyWith(orientacao: PdiOrientacao.normal)),
                                  ),
                                  ChoiceChip(
                                    label: const Text('Inverter', style: TextStyle(fontSize: 10)),
                                    visualDensity: VisualDensity.compact,
                                    selected: _liveConfig.orientacao == PdiOrientacao.inverter,
                                    onSelected: (_) => setState(() => _liveConfig =
                                        _liveConfig.copyWith(orientacao: PdiOrientacao.inverter)),
                                  ),
                                ],
                              ),
                              TextButton(
                                style: TextButton.styleFrom(
                                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                                  minimumSize: Size.zero,
                                ),
                                onPressed: () {
                                  _setExposureOffset(0.0);
                                  setState(() {
                                    _liveConfig = _findModel(_liveModelId)?.defaultPdiConfig ??
                                        PdiConfig.padraoModelo;
                                  });
                                },
                                child: const Text('Reset', style: TextStyle(fontSize: 11)),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ),

                // Miniatura da máscara binarizada (agora em pé, rotacionada corretamente!)
                if (_maskPngBytes != null)
                  Positioned(
                    top: 10,
                    right: 10,
                    child: Container(
                      width: 100,
                      height: 100,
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
        ),

        // Card inferior limpo (Modo Apresentação)
        Container(
          width: double.infinity,
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 12),
          decoration: const BoxDecoration(
            color: Color(0xFF0E0E10),
            border: Border(top: BorderSide(color: Color(0xFF27272A), width: 1)),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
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
                        '${_fps.toStringAsFixed(1)}/${_targetFps >= 30 ? "Máx" : _targetFps} FPS • ${_inferenceMs} ms',
                        style: const TextStyle(fontSize: 11, color: Color(0xFFA1A1AA)),
                      ),
                    ],
                  ),
                ],
              ),
              const SizedBox(height: 8),
              ClipRRect(
                borderRadius: BorderRadius.circular(6),
                child: LinearProgressIndicator(
                  value: _confidence.clamp(0.0, 1.0),
                  minHeight: 8,
                  backgroundColor: const Color(0xFF27272A),
                  valueColor: AlwaysStoppedAnimation<Color>(stateColor),
                ),
              ),
              const SizedBox(height: 8),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  GestureDetector(
                    onTap: _openEsp32Sheet,
                    child: Row(
                      children: [
                        Container(
                          width: 9,
                          height: 9,
                          decoration: BoxDecoration(
                            shape: BoxShape.circle,
                            color: _espConnected
                                ? const Color(0xFF22C55E)
                                : const Color(0xFFEF4444),
                          ),
                        ),
                        const SizedBox(width: 6),
                        Text(
                          _espConnected
                              ? 'ESP32 ${_esp32.activeChannelLabel}'
                              : 'ESP32 Offline • Toque p/ conectar',
                          style: const TextStyle(fontSize: 11, color: Color(0xFFA1A1AA)),
                        ),
                      ],
                    ),
                  ),
                  Text(
                    _findModel(_liveModelId)?.label ?? _liveModelId,
                    style: const TextStyle(
                      fontSize: 11,
                      color: Color(0xFF22C55E),
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: SafeArea(
        child: IndexedStack(
          index: _tabIndex,
          children: [
            _buildLiveTab(),
            ValidationTab(
              worker: _worker,
              models: _models,
              modelVizMap: _modelVizMap,
              esp32: _esp32,
              initialModelId: _defaultValidationModelId,
            ),
          ],
        ),
      ),
      bottomNavigationBar: NavigationBar(
        height: 60,
        backgroundColor: const Color(0xFF09090B),
        selectedIndex: _tabIndex,
        onDestinationSelected: _onTabChanged,
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.videocam_outlined),
            selectedIcon: Icon(Icons.videocam_rounded),
            label: 'Esteira (Ao Vivo)',
          ),
          NavigationDestination(
            icon: Icon(Icons.science_outlined),
            selectedIcon: Icon(Icons.science_rounded),
            label: 'Validação (6 Etapas)',
          ),
        ],
      ),
    );
  }
}

class _GlassIconButton extends StatelessWidget {
  final IconData icon;
  final String tooltip;
  final VoidCallback onTap;

  const _GlassIconButton({
    required this.icon,
    required this.tooltip,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: const Color(0xAA000000),
      shape: const CircleBorder(),
      child: IconButton(
        tooltip: tooltip,
        onPressed: onTap,
        icon: Icon(icon, color: Colors.white, size: 20),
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
