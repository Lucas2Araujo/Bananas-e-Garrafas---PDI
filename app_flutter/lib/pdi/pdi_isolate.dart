import 'dart:collection';
import 'dart:isolate';
import 'dart:typed_data';

import 'pdi_pipeline.dart';
import 'svm_classifier.dart';

class FrameInferenceRequest {
  final Uint8List rgbBytes;
  final int width;
  final int height;
  final String svmJson;

  const FrameInferenceRequest({
    required this.rgbBytes,
    required this.width,
    required this.height,
    required this.svmJson,
  });
}

class FrameInferenceOutput {
  final SvmPrediction prediction;
  final Uint8List maskBytes;
  final int maskWidth;
  final int maskHeight;
  final int elapsedMs;
  final int otsuThreshold;
  final double foregroundRatio;

  const FrameInferenceOutput({
    required this.prediction,
    required this.maskBytes,
    required this.maskWidth,
    required this.maskHeight,
    required this.elapsedMs,
    required this.otsuThreshold,
    required this.foregroundRatio,
  });
}

/// Executa o pipeline PDI + SVM em um Isolate separado para não travar a UI.
Future<FrameInferenceOutput> runPdiInferenceIsolate(
  FrameInferenceRequest req,
) {
  return Isolate.run(() {
    final sw = Stopwatch()..start();
    final pdi = PdiPipeline.executar(req.rgbBytes, req.width, req.height);
    final clf = SvmClassifier.fromJsonString(req.svmJson);
    final pred = clf.predict(pdi.features);
    sw.stop();

    int fg = 0;
    for (int i = 0; i < pdi.mask.length; i++) {
      if (pdi.mask[i] > 0) fg++;
    }
    final double fgRatio = pdi.mask.isEmpty ? 0.0 : fg / pdi.mask.length;

    return FrameInferenceOutput(
      prediction: pred,
      maskBytes: pdi.mask,
      maskWidth: pdi.width,
      maskHeight: pdi.height,
      elapsedMs: sw.elapsedMilliseconds,
      otsuThreshold: pdi.otsuThreshold,
      foregroundRatio: fgRatio,
    );
  });
}

/// Estabilizador por média móvel dos últimos N frames (padrão N=5).
/// Retorna 'BANANA', 'GARRAFA' ou 'WAIT' (quando confiança < limiar ou sem objeto).
class MovingAverageStabilizer {
  final int windowSize;
  final double minConfidence;
  final double minForegroundRatio;
  final Queue<double> _probBananaWindow = Queue<double>();

  MovingAverageStabilizer({
    this.windowSize = 5,
    this.minConfidence = 0.65,
    this.minForegroundRatio = 0.03,
  });

  void reset() => _probBananaWindow.clear();

  ({String state, double confidence, String espCommand}) update(
    SvmPrediction pred,
    double foregroundRatio,
  ) {
    if (foregroundRatio < minForegroundRatio || foregroundRatio > 0.92) {
      _probBananaWindow.clear();
      return (state: 'WAIT', confidence: 0.0, espCommand: 'WAIT');
    }

    _probBananaWindow.addLast(pred.probBanana);
    if (_probBananaWindow.length > windowSize) {
      _probBananaWindow.removeFirst();
    }

    final double avgBanana =
        _probBananaWindow.reduce((a, b) => a + b) / _probBananaWindow.length;
    final double avgGarrafa = 1.0 - avgBanana;
    final bool isBanana = avgBanana >= 0.5;
    final double conf = isBanana ? avgBanana : avgGarrafa;

    if (conf < minConfidence) {
      return (state: 'WAIT', confidence: conf, espCommand: 'WAIT');
    }

    final int pct = (conf * 100).round().clamp(0, 99);
    if (isBanana) {
      return (state: 'BANANA', confidence: conf, espCommand: 'B:$pct');
    } else {
      return (state: 'GARRAFA', confidence: conf, espCommand: 'G:$pct');
    }
  }
}
