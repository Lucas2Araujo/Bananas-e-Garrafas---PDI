import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';

import 'package:tflite_flutter/tflite_flutter.dart';

class YoloDetection {
  /// Caixa normalizada [0..1] em relação ao frame original.
  final Rect normalizedRect;
  final int classId; // 39 = bottle, 46 = banana
  final String label;
  final double confidence;

  const YoloDetection({
    required this.normalizedRect,
    required this.classId,
    required this.label,
    required this.confidence,
  });
}

/// Detector de ROI usando YOLO TFLite (entrada 320x320, classes COCO bottle=39 e banana=46).
/// Se o arquivo `.tflite` não estiver disponível, o app cai automaticamente para Caixa Fixa Central.
class YoloService {
  static const int inputSize = 320;
  static const int classBottle = 39;
  static const int classBanana = 46;
  static const String defaultAssetPath = 'assets/yolo26n_fp16.tflite';

  Interpreter? _interpreter;
  bool get isLoaded => _interpreter != null;

  /// Caixa fixa central padrão (60% da largura x 60% da altura) para modo ultra-leve / fallback.
  static const Rect centralFallbackRect = Rect.fromLTWH(0.20, 0.20, 0.60, 0.60);

  Future<bool> load({String assetPath = defaultAssetPath}) async {
    try {
      final options = InterpreterOptions()..threads = 2;
      _interpreter = await Interpreter.fromAsset(assetPath, options: options);
      return true;
    } catch (_) {
      _interpreter = null;
      return false;
    }
  }

  /// Executa inferência YOLO em uma imagem RGB [srcW x srcH] e retorna a melhor ROI
  /// (bottle=39 ou banana=46) com padding de 10%, ou null se nada passar de `confMin`.
  YoloDetection? detectRoi(
    Uint8List rgbBytes,
    int srcW,
    int srcH, {
    double confMin = 0.35,
    double paddingPct = 0.10,
  }) {
    final interpreter = _interpreter;
    if (interpreter == null) return null;

    // 1. Redimensiona RGB para 320x320 normalizado [0..1] respeitando layout NCHW ou NHWC
    final inShape = interpreter.getInputTensor(0).shape; // [1, 3, 320, 320] ou [1, 320, 320, 3]
    final bool inputNchw = inShape.length == 4 && inShape[1] == 3;
    final input = Float32List(1 * 3 * inputSize * inputSize);
    final double sx = srcW / inputSize;
    final double sy = srcH / inputSize;

    if (inputNchw) {
      final int planeSize = inputSize * inputSize;
      for (int y = 0; y < inputSize; y++) {
        final int syIdx = (y * sy).floor().clamp(0, srcH - 1);
        final int rowOff = syIdx * srcW;
        final int dstRow = y * inputSize;
        for (int x = 0; x < inputSize; x++) {
          final int sxIdx = (x * sx).floor().clamp(0, srcW - 1);
          final int p = (rowOff + sxIdx) * 3;
          final int dstIdx = dstRow + x;
          input[dstIdx] = rgbBytes[p] / 255.0;
          input[planeSize + dstIdx] = rgbBytes[p + 1] / 255.0;
          input[2 * planeSize + dstIdx] = rgbBytes[p + 2] / 255.0;
        }
      }
    } else {
      int outIdx = 0;
      for (int y = 0; y < inputSize; y++) {
        final int syIdx = (y * sy).floor().clamp(0, srcH - 1);
        final int rowOff = syIdx * srcW;
        for (int x = 0; x < inputSize; x++) {
          final int sxIdx = (x * sx).floor().clamp(0, srcW - 1);
          final int p = (rowOff + sxIdx) * 3;
          input[outIdx++] = rgbBytes[p] / 255.0;
          input[outIdx++] = rgbBytes[p + 1] / 255.0;
          input[outIdx++] = rgbBytes[p + 2] / 255.0;
        }
      }
    }

    // 2. Prepara tensor de saída (YOLO26n 320x320: [1, 84, 2100] ou [1, 2100, 84])
    final outTensor = interpreter.getOutputTensor(0);
    final shape = outTensor.shape; // ex: [1, 84, 2100]
    final int d1 = shape[1];
    final int d2 = shape[2];
    final output = List.generate(
      1,
      (_) => List.generate(d1, (_) => List<double>.filled(d2, 0.0)),
    );

    final shapedInput = inputNchw
        ? input.reshape([1, 3, inputSize, inputSize])
        : input.reshape([1, inputSize, inputSize, 3]);
    interpreter.run(shapedInput, output);

    final bool channelsFirst = d1 < d2; // [1, 84, 2100]
    final int numBoxes = channelsFirst ? d2 : d1;

    double bestConf = confMin;
    int bestClass = -1;
    double bx = 0, by = 0, bw = 0, bh = 0;

    for (int i = 0; i < numBoxes; i++) {
      final double confBottle = channelsFirst ? output[0][4 + classBottle][i] : output[0][i][4 + classBottle];
      final double confBanana = channelsFirst ? output[0][4 + classBanana][i] : output[0][i][4 + classBanana];

      final double conf = math.max(confBottle, confBanana);
      if (conf > bestConf) {
        bestConf = conf;
        bestClass = confBanana >= confBottle ? classBanana : classBottle;
        bx = channelsFirst ? output[0][0][i] : output[0][i][0];
        by = channelsFirst ? output[0][1][i] : output[0][i][1];
        bw = channelsFirst ? output[0][2][i] : output[0][i][2];
        bh = channelsFirst ? output[0][3][i] : output[0][i][3];
      }
    }

    if (bestClass < 0) return null;

    // Normaliza se estiver em pixels (0..320)
    if (bx > 1.5 || by > 1.5 || bw > 1.5 || bh > 1.5) {
      bx /= inputSize;
      by /= inputSize;
      bw /= inputSize;
      bh /= inputSize;
    }

    final double padW = bw * paddingPct;
    final double padH = bh * paddingPct;
    final double left = (bx - bw / 2.0 - padW).clamp(0.0, 0.95);
    final double top = (by - bh / 2.0 - padH).clamp(0.0, 0.95);
    final double right = (bx + bw / 2.0 + padW).clamp(left + 0.05, 1.0);
    final double bottom = (by + bh / 2.0 + padH).clamp(top + 0.05, 1.0);

    return YoloDetection(
      normalizedRect: Rect.fromLTRB(left, top, right, bottom),
      classId: bestClass,
      label: bestClass == classBanana ? 'banana' : 'bottle',
      confidence: bestConf,
    );
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
  }
}
