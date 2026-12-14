import 'dart:math' as math;
import 'dart:typed_data';

import 'package:tflite_flutter/tflite_flutter.dart';

class YoloDetection {
  final double left;
  final double top;
  final double right;
  final double bottom;
  final int classId; // 39 = bottle, 46 = banana
  final String label;
  final double confidence;

  const YoloDetection({
    required this.left,
    required this.top,
    required this.right,
    required this.bottom,
    required this.classId,
    required this.label,
    required this.confidence,
  });
}

/// Detector de ROI YOLO TFLite projetado para rodar DENTRO do Isolate persistente (`PdiWorker`).
/// Detecta automaticamente resolução de entrada (256x256 ou 320x320) e layout (NCHW ou NHWC).
class YoloRunner {
  static const int classBottle = 39;
  static const int classBanana = 46;

  final Interpreter _interpreter;
  final int inputSize;
  final bool inputNchw;
  final int _outD1;
  final int _outD2;
  final bool _channelsFirstOut;
  final Float32List _inputBuf;

  YoloRunner._(
    this._interpreter,
    this.inputSize,
    this.inputNchw,
    this._outD1,
    this._outD2,
    this._channelsFirstOut,
  ) : _inputBuf = Float32List(1 * 3 * inputSize * inputSize);

  static YoloRunner? fromBuffer(Uint8List modelBytes, {int threads = 4}) {
    try {
      final options = InterpreterOptions()..threads = threads;
      final interpreter = Interpreter.fromBuffer(modelBytes, options: options);
      final inShape = interpreter.getInputTensor(0).shape;
      final bool nchw = inShape.length == 4 && inShape[1] == 3;
      final int sz = nchw ? inShape[2] : inShape[1];
      final outShape = interpreter.getOutputTensor(0).shape;
      final int d1 = outShape[1];
      final int d2 = outShape[2];
      return YoloRunner._(interpreter, sz, nchw, d1, d2, d1 < d2);
    } catch (_) {
      return null;
    }
  }

  /// Executa inferência YOLO em uma imagem RGB [srcW x srcH] já em pé (portrait)
  /// e retorna a melhor ROI (bottle=39 ou banana=46) com padding de 10%.
  YoloDetection? detectRoi(
    Uint8List rgbBytes,
    int srcW,
    int srcH, {
    double confMin = 0.20,
    double paddingPct = 0.10,
  }) {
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
          _inputBuf[dstIdx] = rgbBytes[p] / 255.0;
          _inputBuf[planeSize + dstIdx] = rgbBytes[p + 1] / 255.0;
          _inputBuf[2 * planeSize + dstIdx] = rgbBytes[p + 2] / 255.0;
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
          _inputBuf[outIdx++] = rgbBytes[p] / 255.0;
          _inputBuf[outIdx++] = rgbBytes[p + 1] / 255.0;
          _inputBuf[outIdx++] = rgbBytes[p + 2] / 255.0;
        }
      }
    }

    final output = List.generate(
      1,
      (_) => List.generate(_outD1, (_) => List<double>.filled(_outD2, 0.0)),
    );

    final shapedInput = inputNchw
        ? _inputBuf.reshape([1, 3, inputSize, inputSize])
        : _inputBuf.reshape([1, inputSize, inputSize, 3]);
    _interpreter.run(shapedInput, output);

    final int numBoxes = _channelsFirstOut ? _outD2 : _outD1;
    double bestConf = confMin;
    int bestClass = -1;
    double bx = 0, by = 0, bw = 0, bh = 0;

    for (int i = 0; i < numBoxes; i++) {
      final double confBottle = _channelsFirstOut
          ? output[0][4 + classBottle][i]
          : output[0][i][4 + classBottle];
      final double confBanana = _channelsFirstOut
          ? output[0][4 + classBanana][i]
          : output[0][i][4 + classBanana];

      final double conf = math.max(confBottle, confBanana);
      if (conf > bestConf) {
        bestConf = conf;
        bestClass = confBanana >= confBottle ? classBanana : classBottle;
        bx = _channelsFirstOut ? output[0][0][i] : output[0][i][0];
        by = _channelsFirstOut ? output[0][1][i] : output[0][i][1];
        bw = _channelsFirstOut ? output[0][2][i] : output[0][i][2];
        bh = _channelsFirstOut ? output[0][3][i] : output[0][i][3];
      }
    }

    if (bestClass < 0) return null;

    if (bx > 1.5 || by > 1.5 || bw > 1.5 || bh > 1.5) {
      bx /= inputSize;
      by /= inputSize;
      bw /= inputSize;
      bh /= inputSize;
    }

    final double padW = bw * paddingPct;
    final double padH = bh * paddingPct;
    final double left = (bx - bw / 2.0 - padW).clamp(0.0, 0.94);
    final double top = (by - bh / 2.0 - padH).clamp(0.0, 0.94);
    final double right = (bx + bw / 2.0 + padW).clamp(left + 0.06, 1.0);
    final double bottom = (by + bh / 2.0 + padH).clamp(top + 0.06, 1.0);

    return YoloDetection(
      left: left,
      top: top,
      right: right,
      bottom: bottom,
      classId: bestClass,
      label: bestClass == classBanana ? 'banana' : 'bottle',
      confidence: bestConf,
    );
  }

  void dispose() {
    _interpreter.close();
  }
}
