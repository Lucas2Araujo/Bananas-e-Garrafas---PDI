import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import '../app_flutter/lib/pdi/pdi_pipeline.dart';
import '../app_flutter/lib/pdi/svm_classifier.dart';

/// Runner CLI em Dart puro (zero dependências externas) para verificar paridade numérica
/// contra o Python em qualquer modelo JSON (Estável 6d, Enxuto 13d, Clássico 22d, Teto 31d).
///
/// Uso:
///   dart run tools/parity_runner.dart <modelo_svm.json> <raw_rgb.bin> <width> <height>
void main(List<String> args) {
  if (args.length < 4) {
    stderr.writeln('Uso: dart run tools/parity_runner.dart <svm.json> <raw_rgb.bin> <w> <h>');
    exit(2);
  }
  final svmJson = File(args[0]).readAsStringSync();
  final rgbBytes = File(args[1]).readAsBytesSync();
  final int w = int.parse(args[2]);
  final int h = int.parse(args[3]);

  final sw = Stopwatch()..start();
  final clf = SvmClassifier.fromJsonString(svmJson);
  final cfg = PdiConfig(
    canal: PdiCanal.v,
    gamma: clf.pipelineDefaults.gamma,
    filtro: PdiFiltro.mediana5,
    morfologia: PdiMorfologia.fromKsize(clf.pipelineDefaults.morfKsize),
    regionFilling: clf.pipelineDefaults.regionFilling,
    orientacao: PdiOrientacao.auto,
    maxLado: clf.pipelineDefaults.resizeMaxLado,
  );
  final pdi = PdiPipeline.executar(
    Uint8List.fromList(rgbBytes),
    w,
    h,
    config: cfg,
    extratores: clf.extratores,
  );
  final pred = clf.predict(pdi.features, includeViz: true);
  sw.stop();

  stdout.writeln(jsonEncode({
    'model': clf.chave,
    'class_id': pred.classId,
    'label': pred.label,
    'prob_garrafa': pred.probGarrafa,
    'prob_banana': pred.probBanana,
    'confidence': pred.confidence,
    'otsu_threshold': pdi.otsuThreshold,
    'inverted': pdi.inverted,
    'elapsed_ms': sw.elapsedMilliseconds,
    'features': pdi.features,
  }));
}
