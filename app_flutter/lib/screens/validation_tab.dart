import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../pdi/pdi_pipeline.dart';
import '../pdi/pdi_worker.dart';
import '../pdi/svm_classifier.dart';
import '../services/esp32_service.dart';
import '../widgets/feature_space_plot.dart';

/// Aba "Validação": modo Foto / Galeria com extração de ROI (alinhada ao PC),
/// visualização passo a passo das 6 etapas (com zoom em tela cheia),
/// ajuste fino em tempo real do pré-processamento e gráfico 2D PCA do espaço de features.
class ValidationTab extends StatefulWidget {
  final PdiWorker? worker;
  final List<ModelDescriptor> models;
  final Map<String, ModelVizData?> modelVizMap;
  final Esp32Service esp32;
  final String initialModelId;

  const ValidationTab({
    super.key,
    required this.worker,
    required this.models,
    required this.modelVizMap,
    required this.esp32,
    required this.initialModelId,
  });

  @override
  State<ValidationTab> createState() => _ValidationTabState();
}

class _ValidationTabState extends State<ValidationTab> {
  final ImagePicker _picker = ImagePicker();

  Uint8List? _sourceImageBytes;
  late String _selectedModelId;
  PdiConfig _config = PdiConfig.padraoModelo;
  RoiMode _roiMode = RoiMode.yolo320;
  bool _isRunning = false;
  bool _autoSendEsp32 = true;
  DetailedValidationOutput? _result;
  String? _errorMsg;
  Timer? _debounce;

  ModelDescriptor? get _activeModel {
    for (final m in widget.models) {
      if (m.id == _selectedModelId) return m;
    }
    return widget.models.isNotEmpty ? widget.models.first : null;
  }

  @override
  void initState() {
    super.initState();
    _selectedModelId = widget.initialModelId;
    final m = _activeModel;
    if (m != null) {
      _config = m.defaultPdiConfig;
    }
  }

  @override
  void didUpdateWidget(covariant ValidationTab oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.models.isEmpty && widget.models.isNotEmpty) {
      _selectedModelId = widget.initialModelId;
      final m = _activeModel;
      if (m != null) _config = m.defaultPdiConfig;
    }
  }

  @override
  void dispose() {
    _debounce?.cancel();
    super.dispose();
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? file = await _picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 90,
      );
      if (file == null) return;
      final bytes = await file.readAsBytes();
      setState(() {
        _sourceImageBytes = bytes;
        _errorMsg = null;
      });
      await _runPipeline();
    } catch (e) {
      if (mounted) {
        setState(() => _errorMsg = 'Erro ao carregar imagem: $e');
      }
    }
  }

  void _updateConfig(PdiConfig newCfg, {bool immediate = false}) {
    setState(() => _config = newCfg);
    if (_sourceImageBytes == null) return;
    _debounce?.cancel();
    if (immediate) {
      _runPipeline();
    } else {
      _debounce = Timer(const Duration(milliseconds: 140), _runPipeline);
    }
  }

  Future<void> _runPipeline() async {
    final worker = widget.worker;
    final bytes = _sourceImageBytes;
    if (worker == null || bytes == null) return;

    setState(() {
      _isRunning = true;
      _errorMsg = null;
    });

    try {
      final out = await worker.processEncodedImageDetailed(
        fileBytes: bytes,
        roiMode: _roiMode,
        modelId: _selectedModelId,
        config: _config,
      );
      if (mounted) {
        setState(() {
          _result = out;
          _isRunning = false;
        });
        if (_autoSendEsp32 && widget.esp32.isConnected) {
          unawaited(_sendToEsp32(silent: true));
        }
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _errorMsg = 'Erro no pipeline: $e';
          _isRunning = false;
        });
      }
    }
  }

  Future<void> _sendToEsp32({bool silent = false}) async {
    final res = _result;
    if (res == null) return;
    final pct = (res.prediction.confidence * 100).round().clamp(0, 99);
    final cmd = res.prediction.classId == 1 ? 'B:$pct' : 'G:$pct';
    // Envia WAIT antes para destravar o som mesmo ao testar 2 fotos da mesma classe em seguida
    await widget.esp32.sendCommand('WAIT', force: true);
    await Future.delayed(const Duration(milliseconds: 80));
    final ok = await widget.esp32.sendCommand(cmd, force: true);
    if (!mounted || silent) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          ok
              ? 'Enviado ao ESP32 (${widget.esp32.activeChannelLabel}): $cmd'
              : 'ESP32 offline (${widget.esp32.lastError.isNotEmpty ? widget.esp32.lastError : "verifique Wi-Fi/USB"})',
        ),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final res = _result;
    final viz = widget.modelVizMap[_selectedModelId];

    return ListView(
      padding: const EdgeInsets.fromLTRB(14, 12, 14, 24),
      children: [
        // Barra de ações: Tirar Foto + Galeria
        Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: () => _pickImage(ImageSource.camera),
                icon: const Icon(Icons.camera_alt_rounded, size: 18),
                label: const Text('Tirar Foto'),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: FilledButton.tonalIcon(
                onPressed: () => _pickImage(ImageSource.gallery),
                icon: const Icon(Icons.photo_library_rounded, size: 18),
                label: const Text('Galeria'),
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),

        // Controle rápido de envio automático ao ESP32 na validação por imagem
        Row(
          children: [
            FilterChip(
              selected: _autoSendEsp32,
              onSelected: (v) => setState(() => _autoSendEsp32 = v),
              avatar: Icon(
                widget.esp32.isConnected ? Icons.memory_rounded : Icons.wifi_off_rounded,
                size: 16,
              ),
              label: Text(
                widget.esp32.isConnected
                    ? 'Auto-enviar ESP32 (${widget.esp32.activeChannelLabel})'
                    : 'Auto-enviar ESP32 (Offline)',
                style: const TextStyle(fontSize: 11),
              ),
            ),
            const Spacer(),
            if (_result != null)
              TextButton.icon(
                onPressed: () => _sendToEsp32(),
                icon: const Icon(Icons.send_rounded, size: 15),
                label: const Text('Enviar', style: TextStyle(fontSize: 11)),
              ),
          ],
        ),
        const SizedBox(height: 6),

        // Seletor de ROI (alinhado ao pipeline do PC!)
        Row(
          children: [
            const Text('ROI:', style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
            const SizedBox(width: 10),
            Expanded(
              child: SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: SegmentedButton<RoiMode>(
                  segments: const [
                    ButtonSegment(value: RoiMode.yolo320, label: Text('YOLO 320', style: TextStyle(fontSize: 11))),
                    ButtonSegment(value: RoiMode.yolo256, label: Text('YOLO 256', style: TextStyle(fontSize: 11))),
                    ButtonSegment(value: RoiMode.pdiClassico, label: Text('PDI', style: TextStyle(fontSize: 11))),
                    ButtonSegment(value: RoiMode.caixaFixa, label: Text('Fixa', style: TextStyle(fontSize: 11))),
                    ButtonSegment(value: RoiMode.semRoi, label: Text('Inteira', style: TextStyle(fontSize: 11))),
                  ],
                  selected: {_roiMode},
                  onSelectionChanged: (s) {
                    setState(() => _roiMode = s.first);
                    if (_sourceImageBytes != null) _runPipeline();
                  },
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 8),

        // Seletor modular de Modelos (carregado dinamicamente de modelos_manifest.json)
        if (widget.models.isNotEmpty) ...[
          const Text('Modelo Treinado:', style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
          const SizedBox(height: 6),
          Wrap(
            spacing: 6,
            runSpacing: 4,
            children: widget.models.map((m) {
              return ChoiceChip(
                label: Text(
                  '${m.label} (${m.f1Mean.toStringAsFixed(1)}%)',
                  style: const TextStyle(fontSize: 11),
                ),
                selected: _selectedModelId == m.id,
                onSelected: (_) {
                  setState(() {
                    _selectedModelId = m.id;
                    _config = m.defaultPdiConfig;
                  });
                  if (_sourceImageBytes != null) _runPipeline();
                },
              );
            }).toList(),
          ),
        ],
        const SizedBox(height: 10),

        // Painel expansível de Ajuste Fino de Pré-processamento
        Container(
          decoration: BoxDecoration(
            color: const Color(0xFF111114),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(color: const Color(0xFF27272A)),
          ),
          child: ExpansionTile(
            tilePadding: const EdgeInsets.symmetric(horizontal: 12),
            childrenPadding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
            leading: const Icon(Icons.tune_rounded, size: 18, color: Color(0xFF22C55E)),
            title: const Text(
              'Ajuste Fino do Pré-processamento',
              style: TextStyle(fontSize: 13, fontWeight: FontWeight.w700),
            ),
            subtitle: Text(
              'Canal ${_config.canal.name.toUpperCase()} • γ=${_config.gamma.toStringAsFixed(1)} • ${_filtroLabel(_config.filtro)}',
              style: const TextStyle(fontSize: 11, color: Color(0xFFA1A1AA)),
            ),
            children: [
              _ControlRow(
                label: 'Canal',
                child: SegmentedButton<PdiCanal>(
                  segments: const [
                    ButtonSegment(value: PdiCanal.v, label: Text('V', style: TextStyle(fontSize: 11))),
                    ButtonSegment(value: PdiCanal.gray, label: Text('GRAY', style: TextStyle(fontSize: 11))),
                    ButtonSegment(value: PdiCanal.s, label: Text('S', style: TextStyle(fontSize: 11))),
                  ],
                  selected: {_config.canal},
                  onSelectionChanged: (s) =>
                      _updateConfig(_config.copyWith(canal: s.first), immediate: true),
                ),
              ),
              Row(
                children: [
                  Text('Gama: ${_config.gamma.toStringAsFixed(1)}', style: const TextStyle(fontSize: 12)),
                  Expanded(
                    child: Slider(
                      value: _config.gamma,
                      min: 0.5,
                      max: 3.0,
                      divisions: 25,
                      onChanged: (v) => _updateConfig(_config.copyWith(gamma: v)),
                    ),
                  ),
                ],
              ),
              _ControlRow(
                label: 'Filtro',
                child: DropdownButton<PdiFiltro>(
                  value: _config.filtro,
                  isDense: true,
                  dropdownColor: const Color(0xFF18181B),
                  items: PdiFiltro.values
                      .map((f) => DropdownMenuItem(
                            value: f,
                            child: Text(_filtroLabel(f), style: const TextStyle(fontSize: 12)),
                          ))
                      .toList(),
                  onChanged: (f) {
                    if (f != null) _updateConfig(_config.copyWith(filtro: f), immediate: true);
                  },
                ),
              ),
              const SizedBox(height: 6),
              _ControlRow(
                label: 'Morfologia',
                child: DropdownButton<PdiMorfologia>(
                  value: _config.morfologia,
                  isDense: true,
                  dropdownColor: const Color(0xFF18181B),
                  items: const [
                    DropdownMenuItem(value: PdiMorfologia.fechamento11, child: Text('Fechamento 11×11', style: TextStyle(fontSize: 12))),
                    DropdownMenuItem(value: PdiMorfologia.fechamento9, child: Text('Fechamento 9×9 (384px)', style: TextStyle(fontSize: 12))),
                    DropdownMenuItem(value: PdiMorfologia.fechamento7, child: Text('Fechamento 7×7 (256px)', style: TextStyle(fontSize: 12))),
                    DropdownMenuItem(value: PdiMorfologia.fechamento5, child: Text('Fechamento 5×5 (Oficial / 512px)', style: TextStyle(fontSize: 12))),
                    DropdownMenuItem(value: PdiMorfologia.fechamento3, child: Text('Fechamento 3×3', style: TextStyle(fontSize: 12))),
                    DropdownMenuItem(value: PdiMorfologia.nenhum, child: Text('Nenhuma', style: TextStyle(fontSize: 12))),
                  ],
                  onChanged: (m) {
                    if (m != null) _updateConfig(_config.copyWith(morfologia: m), immediate: true);
                  },
                ),
              ),
              SwitchListTile(
                dense: true,
                contentPadding: EdgeInsets.zero,
                title: const Text('Region Filling (preencher buracos)', style: TextStyle(fontSize: 12)),
                value: _config.regionFilling,
                onChanged: (v) =>
                    _updateConfig(_config.copyWith(regionFilling: v), immediate: true),
              ),
              _ControlRow(
                label: 'Orientação',
                child: SegmentedButton<PdiOrientacao>(
                  segments: const [
                    ButtonSegment(value: PdiOrientacao.auto, label: Text('Auto', style: TextStyle(fontSize: 11))),
                    ButtonSegment(value: PdiOrientacao.normal, label: Text('Normal', style: TextStyle(fontSize: 11))),
                    ButtonSegment(value: PdiOrientacao.inverter, label: Text('Inverter', style: TextStyle(fontSize: 11))),
                  ],
                  selected: {_config.orientacao},
                  onSelectionChanged: (s) =>
                      _updateConfig(_config.copyWith(orientacao: s.first), immediate: true),
                ),
              ),
              const SizedBox(height: 8),
              Align(
                alignment: Alignment.centerRight,
                child: TextButton.icon(
                  onPressed: () => _updateConfig(
                    _activeModel?.defaultPdiConfig ?? PdiConfig.padraoModelo,
                    immediate: true,
                  ),
                  icon: const Icon(Icons.restore_rounded, size: 16),
                  label: const Text('Restaurar Padrão do Modelo', style: TextStyle(fontSize: 12)),
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 12),

        if (_errorMsg != null)
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: Text(_errorMsg!, style: const TextStyle(color: Colors.redAccent)),
          ),

        if (_isRunning)
          const Padding(
            padding: EdgeInsets.symmetric(vertical: 20),
            child: Center(child: CircularProgressIndicator()),
          ),

        if (res == null && !_isRunning)
          Container(
            padding: const EdgeInsets.all(28),
            decoration: BoxDecoration(
              color: const Color(0xFF111114),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: const Color(0xFF27272A)),
            ),
            child: const Column(
              children: [
                Icon(Icons.science_outlined, size: 42, color: Color(0xFF52525B)),
                SizedBox(height: 10),
                Text(
                  'Tire uma foto ou escolha da galeria\npara inspecionar ROI + 6 etapas do PDI',
                  textAlign: TextAlign.center,
                  style: TextStyle(color: Color(0xFFA1A1AA), fontSize: 13),
                ),
              ],
            ),
          ),

        if (res != null) ...[
          // Etapas 1 a 4 em grade 2x2 clicável (abre tela cheia + zoom)
          GridView.count(
            crossAxisCount: 2,
            shrinkWrap: true,
            physics: const NeverScrollableScrollPhysics(),
            crossAxisSpacing: 10,
            mainAxisSpacing: 10,
            childAspectRatio: 0.85,
            children: [
              _StageImageCard(
                step: '1. Aquisição + ROI',
                subtitle: res.roiLabel,
                bytes: res.stageAcquisitionPng,
              ),
              _StageImageCard(
                step: '2. ROI + Pré-proc',
                subtitle: '${res.roiWidth}×${res.roiHeight} • ${_config.canal.name.toUpperCase()} γ=${_config.gamma.toStringAsFixed(1)}',
                bytes: res.stagePreprocPng,
              ),
              _StageImageCard(
                step: '3. Segmentação',
                subtitle: 'Otsu T=${res.otsuThreshold}${res.inverted ? ' (Inv)' : ''}',
                bytes: res.stageOtsuPng,
              ),
              _StageImageCard(
                step: '4. Morfologia',
                subtitle: 'Objeto: ${(res.foregroundRatio * 100).toStringAsFixed(1)}%',
                bytes: res.stageMorphPng,
              ),
            ],
          ),
          const SizedBox(height: 12),

          if (viz != null)
            _SectionCard(
              title: '5. Extração de Características — Onde a Imagem Caiu no Modelo',
              child: FeatureSpacePlot(viz: viz, prediction: res.prediction),
            ),
          const SizedBox(height: 12),

          _SectionCard(
            title: '6. Classificação Final (${res.elapsedMs} ms)',
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Text(
                      res.prediction.label,
                      style: TextStyle(
                        fontSize: 28,
                        fontWeight: FontWeight.w900,
                        color: res.prediction.classId == 1
                            ? const Color(0xFFFACC15)
                            : const Color(0xFF38BDF8),
                      ),
                    ),
                    Text(
                      '${(res.prediction.confidence * 100).toStringAsFixed(1)}%',
                      style: const TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                Text(
                  'P(Banana) = ${(res.prediction.probBanana * 100).toStringAsFixed(1)}%   •   P(Garrafa) = ${(res.prediction.probGarrafa * 100).toStringAsFixed(1)}%',
                  style: const TextStyle(fontSize: 12, color: Color(0xFFA1A1AA)),
                ),
                const SizedBox(height: 10),
                Align(
                  alignment: Alignment.centerRight,
                  child: OutlinedButton.icon(
                    onPressed: _sendToEsp32,
                    icon: const Icon(Icons.send_rounded, size: 16),
                    label: const Text('Enviar resultado ao ESP32'),
                  ),
                ),
              ],
            ),
          ),
        ],
      ],
    );
  }

  String _filtroLabel(PdiFiltro f) {
    switch (f) {
      case PdiFiltro.mediana5:
        return 'Mediana 5×5';
      case PdiFiltro.mediana3:
        return 'Mediana 3×3';
      case PdiFiltro.gaussiano5:
        return 'Gaussiano 5×5';
      case PdiFiltro.nenhum:
        return 'Nenhum';
    }
  }
}

class _ControlRow extends StatelessWidget {
  final String label;
  final Widget child;

  const _ControlRow({required this.label, required this.child});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: const TextStyle(fontSize: 12, color: Color(0xFFD4D4D8))),
          child,
        ],
      ),
    );
  }
}

class _StageImageCard extends StatelessWidget {
  final String step;
  final String subtitle;
  final Uint8List bytes;

  const _StageImageCard({
    required this.step,
    required this.subtitle,
    required this.bytes,
  });

  void _openFullscreen(BuildContext context) {
    showDialog<void>(
      context: context,
      barrierColor: Colors.black.withValues(alpha: 0.94),
      builder: (ctx) {
        return Dialog.fullscreen(
          backgroundColor: Colors.black,
          child: SafeArea(
            child: Column(
              children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 10, 8, 8),
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              step,
                              style: const TextStyle(
                                fontSize: 16,
                                fontWeight: FontWeight.w800,
                                color: Colors.white,
                              ),
                            ),
                            Text(
                              '$subtitle  •  Pinça para dar zoom',
                              style: const TextStyle(
                                fontSize: 12,
                                color: Color(0xFFA1A1AA),
                              ),
                            ),
                          ],
                        ),
                      ),
                      IconButton(
                        onPressed: () => Navigator.pop(ctx),
                        icon: const Icon(Icons.close_rounded, color: Colors.white, size: 26),
                      ),
                    ],
                  ),
                ),
                Expanded(
                  child: InteractiveViewer(
                    minScale: 1.0,
                    maxScale: 6.0,
                    child: Center(
                      child: Image.memory(
                        bytes,
                        fit: BoxFit.contain,
                        filterQuality: FilterQuality.none,
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: () => _openFullscreen(context),
      child: Container(
        decoration: BoxDecoration(
          color: const Color(0xFF111114),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: const Color(0xFF27272A)),
        ),
        clipBehavior: Clip.antiAlias,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Expanded(
              child: Stack(
                fit: StackFit.expand,
                children: [
                  Container(
                    color: Colors.black,
                    child: Image.memory(bytes, fit: BoxFit.contain, gaplessPlayback: true),
                  ),
                  const Positioned(
                    top: 6,
                    right: 6,
                    child: DecoratedBox(
                      decoration: BoxDecoration(
                        color: Color(0x99000000),
                        borderRadius: BorderRadius.all(Radius.circular(6)),
                      ),
                      child: Padding(
                        padding: EdgeInsets.all(3),
                        child: Icon(Icons.fullscreen_rounded, size: 15, color: Colors.white70),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(8, 6, 8, 6),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    step,
                    style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w700),
                  ),
                  Text(
                    subtitle,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(fontSize: 10, color: Color(0xFFA1A1AA)),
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

class _SectionCard extends StatelessWidget {
  final String title;
  final Widget child;

  const _SectionCard({required this.title, required this.child});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF111114),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: const Color(0xFF27272A)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            title,
            style: const TextStyle(
              fontSize: 13,
              fontWeight: FontWeight.w700,
              color: Color(0xFF22C55E),
            ),
          ),
          const SizedBox(height: 10),
          child,
        ],
      ),
    );
  }
}
