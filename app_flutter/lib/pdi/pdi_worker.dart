import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'pdi_pipeline.dart';
import 'svm_classifier.dart';

enum ModelKind { classico, enxuto }

class LiveInferenceOutput {
  final SvmPrediction prediction;
  final Uint8List maskPng;
  final int elapsedMs;
  final int otsuThreshold;
  final double foregroundRatio;

  const LiveInferenceOutput({
    required this.prediction,
    required this.maskPng,
    required this.elapsedMs,
    required this.otsuThreshold,
    required this.foregroundRatio,
  });
}

class DetailedValidationOutput {
  final SvmPrediction prediction;
  final Uint8List stageRgbPng;
  final Uint8List stagePreprocPng;
  final Uint8List stageOtsuPng;
  final Uint8List stageMorphPng;
  final int width;
  final int height;
  final int elapsedMs;
  final int otsuThreshold;
  final bool inverted;
  final double foregroundRatio;

  const DetailedValidationOutput({
    required this.prediction,
    required this.stageRgbPng,
    required this.stagePreprocPng,
    required this.stageOtsuPng,
    required this.stageMorphPng,
    required this.width,
    required this.height,
    required this.elapsedMs,
    required this.otsuThreshold,
    required this.inverted,
    required this.foregroundRatio,
  });
}

/// Worker em Isolate persistente:
/// - Carrega os modelos SVM JSON UMA ÚNICA VEZ na memória.
/// - Executa YUV→RGB (recortado na ROI), PDI, SVM e codificação PNG fora da thread de UI.
class PdiWorker {
  final Isolate _isolate;
  final SendPort _sendPort;
  final ReceivePort _responsePort;
  final Map<int, Completer<dynamic>> _pending = {};
  int _nextId = 1;

  PdiWorker._(this._isolate, this._sendPort, this._responsePort) {
    _responsePort.listen((msg) {
      if (msg is List && msg.length == 2 && msg[0] is int) {
        final int id = msg[0] as int;
        final completer = _pending.remove(id);
        if (completer != null) {
          if (msg[1] is _WorkerError) {
            completer.completeError((msg[1] as _WorkerError).message);
          } else {
            completer.complete(msg[1]);
          }
        }
      }
    });
  }

  static Future<PdiWorker> spawn({
    required String classicoJson,
    String? enxutoJson,
  }) async {
    final initPort = ReceivePort();
    final isolate = await Isolate.spawn(
      _workerEntry,
      [initPort.sendPort, classicoJson, enxutoJson],
    );
    final sendPort = await initPort.first as SendPort;
    initPort.close();
    final responsePort = ReceivePort();
    return PdiWorker._(isolate, sendPort, responsePort);
  }

  /// Processa um frame YUV420 (Android) recortando diretamente na ROI antes de converter para RGB.
  Future<LiveInferenceOutput> processLiveYuv({
    required Uint8List yBytes,
    required Uint8List uBytes,
    required Uint8List vBytes,
    required int width,
    required int height,
    required int yRowStride,
    required int uvRowStride,
    required int uvPixelStride,
    required double roiLeft,
    required double roiTop,
    required double roiRight,
    required double roiBottom,
    required ModelKind model,
    required PdiConfig config,
  }) {
    final id = _nextId++;
    final completer = Completer<LiveInferenceOutput>();
    _pending[id] = completer;
    _sendPort.send(_LiveYuvReq(
      id: id,
      replyTo: _responsePort.sendPort,
      yBytes: yBytes,
      uBytes: uBytes,
      vBytes: vBytes,
      width: width,
      height: height,
      yRowStride: yRowStride,
      uvRowStride: uvRowStride,
      uvPixelStride: uvPixelStride,
      roiLeft: roiLeft,
      roiTop: roiTop,
      roiRight: roiRight,
      roiBottom: roiBottom,
      model: model,
      config: config,
    ));
    return completer.future;
  }

  /// Processa uma imagem RGB já recortada (ex: modo Foto / Galeria / YOLO) e retorna as 6 etapas.
  Future<DetailedValidationOutput> processRgbDetailed({
    required Uint8List rgbBytes,
    required int width,
    required int height,
    required ModelKind model,
    required PdiConfig config,
  }) {
    final id = _nextId++;
    final completer = Completer<DetailedValidationOutput>();
    _pending[id] = completer;
    _sendPort.send(_DetailedRgbReq(
      id: id,
      replyTo: _responsePort.sendPort,
      rgbBytes: rgbBytes,
      width: width,
      height: height,
      model: model,
      config: config,
    ));
    return completer.future;
  }

  /// Processa uma imagem codificada (JPEG/PNG da galeria ou câmera) decodificando dentro do Isolate.
  Future<DetailedValidationOutput> processEncodedImageDetailed({
    required Uint8List fileBytes,
    required ModelKind model,
    required PdiConfig config,
  }) {
    final id = _nextId++;
    final completer = Completer<DetailedValidationOutput>();
    _pending[id] = completer;
    _sendPort.send(_EncodedImageReq(
      id: id,
      replyTo: _responsePort.sendPort,
      fileBytes: fileBytes,
      model: model,
      config: config,
    ));
    return completer.future;
  }

  void dispose() {
    _responsePort.close();
    _isolate.kill(priority: Isolate.immediate);
  }
}

class _WorkerError {
  final String message;
  const _WorkerError(this.message);
}

class _LiveYuvReq {
  final int id;
  final SendPort replyTo;
  final Uint8List yBytes;
  final Uint8List uBytes;
  final Uint8List vBytes;
  final int width;
  final int height;
  final int yRowStride;
  final int uvRowStride;
  final int uvPixelStride;
  final double roiLeft;
  final double roiTop;
  final double roiRight;
  final double roiBottom;
  final ModelKind model;
  final PdiConfig config;

  const _LiveYuvReq({
    required this.id,
    required this.replyTo,
    required this.yBytes,
    required this.uBytes,
    required this.vBytes,
    required this.width,
    required this.height,
    required this.yRowStride,
    required this.uvRowStride,
    required this.uvPixelStride,
    required this.roiLeft,
    required this.roiTop,
    required this.roiRight,
    required this.roiBottom,
    required this.model,
    required this.config,
  });
}

class _DetailedRgbReq {
  final int id;
  final SendPort replyTo;
  final Uint8List rgbBytes;
  final int width;
  final int height;
  final ModelKind model;
  final PdiConfig config;

  const _DetailedRgbReq({
    required this.id,
    required this.replyTo,
    required this.rgbBytes,
    required this.width,
    required this.height,
    required this.model,
    required this.config,
  });
}

class _EncodedImageReq {
  final int id;
  final SendPort replyTo;
  final Uint8List fileBytes;
  final ModelKind model;
  final PdiConfig config;

  const _EncodedImageReq({
    required this.id,
    required this.replyTo,
    required this.fileBytes,
    required this.model,
    required this.config,
  });
}

void _workerEntry(List<dynamic> initArgs) {
  final SendPort mainPort = initArgs[0] as SendPort;
  final String classicoJson = initArgs[1] as String;
  final String? enxutoJson = initArgs[2] as String?;

  final SvmClassifier classico = SvmClassifier.fromJsonString(classicoJson);
  final SvmClassifier? enxuto =
      enxutoJson != null ? SvmClassifier.fromJsonString(enxutoJson) : null;

  final port = ReceivePort();
  mainPort.send(port.sendPort);

  SvmClassifier selectModel(ModelKind kind) {
    if (kind == ModelKind.enxuto && enxuto != null) return enxuto;
    return classico;
  }

  port.listen((msg) {
    if (msg is _LiveYuvReq) {
      try {
        final sw = Stopwatch()..start();
        final clf = selectModel(msg.model);
        final crop = _yuv420CropToRgb(msg);
        final pdi = PdiPipeline.executar(
          crop.rgb,
          crop.width,
          crop.height,
          config: msg.config,
          extratores: clf.extratores,
          captureStages: false,
        );
        final pred = clf.predict(pdi.features, includeViz: false);
        final maskPng = _encodeGrayPng(pdi.mask, pdi.width, pdi.height);
        sw.stop();

        msg.replyTo.send([
          msg.id,
          LiveInferenceOutput(
            prediction: pred,
            maskPng: maskPng,
            elapsedMs: sw.elapsedMilliseconds,
            otsuThreshold: pdi.otsuThreshold,
            foregroundRatio: pdi.foregroundRatio,
          ),
        ]);
      } catch (e) {
        msg.replyTo.send([msg.id, _WorkerError(e.toString())]);
      }
    } else if (msg is _DetailedRgbReq) {
      try {
        final out = _runDetailed(
          msg.rgbBytes,
          msg.width,
          msg.height,
          selectModel(msg.model),
          msg.config,
        );
        msg.replyTo.send([msg.id, out]);
      } catch (e) {
        msg.replyTo.send([msg.id, _WorkerError(e.toString())]);
      }
    } else if (msg is _EncodedImageReq) {
      try {
        final decoded = img.decodeImage(msg.fileBytes);
        if (decoded == null) {
          throw StateError('Não foi possível decodificar a imagem.');
        }
        final oriented = img.bakeOrientation(decoded);
        final int w = oriented.width;
        final int h = oriented.height;
        final rgb = Uint8List(w * h * 3);
        int dst = 0;
        for (int y = 0; y < h; y++) {
          for (int x = 0; x < w; x++) {
            final pixel = oriented.getPixel(x, y);
            rgb[dst++] = pixel.r.toInt().clamp(0, 255);
            rgb[dst++] = pixel.g.toInt().clamp(0, 255);
            rgb[dst++] = pixel.b.toInt().clamp(0, 255);
          }
        }
        final out = _runDetailed(rgb, w, h, selectModel(msg.model), msg.config);
        msg.replyTo.send([msg.id, out]);
      } catch (e) {
        msg.replyTo.send([msg.id, _WorkerError(e.toString())]);
      }
    }
  });
}

DetailedValidationOutput _runDetailed(
  Uint8List rgb,
  int w,
  int h,
  SvmClassifier clf,
  PdiConfig config,
) {
  final sw = Stopwatch()..start();
  final pdi = PdiPipeline.executar(
    rgb,
    w,
    h,
    config: config,
    extratores: clf.extratores,
    captureStages: true,
  );
  final pred = clf.predict(pdi.features, includeViz: true);
  final rgbPng = _encodeRgbPng(pdi.stageRgb!, pdi.width, pdi.height);
  final preprocPng = _encodeGrayPng(pdi.stagePreproc!, pdi.width, pdi.height);
  final otsuPng = _encodeGrayPng(pdi.stageOtsu!, pdi.width, pdi.height);
  final morphPng = _encodeGrayPng(pdi.mask, pdi.width, pdi.height);
  sw.stop();

  return DetailedValidationOutput(
    prediction: pred,
    stageRgbPng: rgbPng,
    stagePreprocPng: preprocPng,
    stageOtsuPng: otsuPng,
    stageMorphPng: morphPng,
    width: pdi.width,
    height: pdi.height,
    elapsedMs: sw.elapsedMilliseconds,
    otsuThreshold: pdi.otsuThreshold,
    inverted: pdi.inverted,
    foregroundRatio: pdi.foregroundRatio,
  );
}

({Uint8List rgb, int width, int height}) _yuv420CropToRgb(_LiveYuvReq req) {
  final int x0 = (req.roiLeft * req.width).floor().clamp(0, req.width - 2);
  final int y0 = (req.roiTop * req.height).floor().clamp(0, req.height - 2);
  final int x1 = (req.roiRight * req.width).ceil().clamp(x0 + 2, req.width);
  final int y1 = (req.roiBottom * req.height).ceil().clamp(y0 + 2, req.height);
  final int cw = x1 - x0;
  final int ch = y1 - y0;

  final out = Uint8List(cw * ch * 3);
  int dst = 0;
  for (int y = y0; y < y1; y++) {
    final int yRow = y * req.yRowStride;
    final int uvRow = (y >> 1) * req.uvRowStride;
    for (int x = x0; x < x1; x++) {
      final int uvIdx = uvRow + (x >> 1) * req.uvPixelStride;
      final int yp = req.yBytes[yRow + x];
      final int up = req.uBytes[uvIdx] - 128;
      final int vp = req.vBytes[uvIdx] - 128;

      out[dst++] = (yp + ((1436 * vp) >> 10)).clamp(0, 255);
      out[dst++] = (yp - ((352 * up + 731 * vp) >> 10)).clamp(0, 255);
      out[dst++] = (yp + ((1814 * up) >> 10)).clamp(0, 255);
    }
  }
  return (rgb: out, width: cw, height: ch);
}

Uint8List _encodeGrayPng(Uint8List gray, int w, int h) {
  final image = img.Image(width: w, height: h, numChannels: 1);
  for (int y = 0; y < h; y++) {
    final int row = y * w;
    for (int x = 0; x < w; x++) {
      image.setPixelR(x, y, gray[row + x]);
    }
  }
  return Uint8List.fromList(img.encodePng(image, level: 1));
}

Uint8List _encodeRgbPng(Uint8List rgb, int w, int h) {
  final image = img.Image(width: w, height: h, numChannels: 3);
  int p = 0;
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      image.setPixelRgb(x, y, rgb[p], rgb[p + 1], rgb[p + 2]);
      p += 3;
    }
  }
  return Uint8List.fromList(img.encodePng(image, level: 1));
}
