import 'dart:async';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import '../services/yolo_service.dart';
import 'pdi_pipeline.dart';
import 'svm_classifier.dart';

enum ModelKind { classico, enxuto }

enum RoiMode {
  yolo256,     // YOLO26n 256x256 Leve (w8a32) + Fallback PDI
  yolo320,     // YOLO26n 320x320 Preciso (FP32) + Fallback PDI
  pdiClassico, // Maior contorno Otsu + 10% padding (sem rede neural)
  caixaFixa,   // Caixa fixa central 60%x60% (ultra-leve)
  semRoi,      // Imagem inteira (útil na Validação)
}

class LiveInferenceOutput {
  final SvmPrediction prediction;
  final Uint8List maskPng;
  final int elapsedMs;
  final int otsuThreshold;
  final double foregroundRatio;
  final double roiLeft;
  final double roiTop;
  final double roiRight;
  final double roiBottom;
  final String roiLabel;

  const LiveInferenceOutput({
    required this.prediction,
    required this.maskPng,
    required this.elapsedMs,
    required this.otsuThreshold,
    required this.foregroundRatio,
    required this.roiLeft,
    required this.roiTop,
    required this.roiRight,
    required this.roiBottom,
    required this.roiLabel,
  });
}

class DetailedValidationOutput {
  final SvmPrediction prediction;
  final Uint8List stageAcquisitionPng; // Foto original com caixa verde da ROI desenhada
  final Uint8List stagePreprocPng;     // ROI recortada após Canal + Filtro + Gama
  final Uint8List stageOtsuPng;        // Máscara Otsu + Orientação
  final Uint8List stageMorphPng;       // Máscara final após Fechamento + Region Filling
  final int roiWidth;
  final int roiHeight;
  final int elapsedMs;
  final int otsuThreshold;
  final bool inverted;
  final double foregroundRatio;
  final String roiLabel;

  const DetailedValidationOutput({
    required this.prediction,
    required this.stageAcquisitionPng,
    required this.stagePreprocPng,
    required this.stageOtsuPng,
    required this.stageMorphPng,
    required this.roiWidth,
    required this.roiHeight,
    required this.elapsedMs,
    required this.otsuThreshold,
    required this.inverted,
    required this.foregroundRatio,
    required this.roiLabel,
  });
}

/// Worker em Isolate persistente:
/// - Carrega modelos SVM JSON e YOLO TFLite (256 Leve + 320 Preciso) UMA ÚNICA VEZ.
/// - Executa rotação 90°/270° da câmera Android, YUV→RGB, YOLO, PDI, SVM e PNG
///   100% fora da thread de UI (zero travamentos).
class PdiWorker {
  final Isolate _isolate;
  final SendPort _sendPort;
  final ReceivePort _responsePort;
  final Map<int, Completer<dynamic>> _pending = {};
  final bool hasYolo256;
  final bool hasYolo320;
  int _nextId = 1;

  PdiWorker._(
    this._isolate,
    this._sendPort,
    this._responsePort, {
    required this.hasYolo256,
    required this.hasYolo320,
  }) {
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
    Uint8List? yolo256Bytes,
    Uint8List? yolo320Bytes,
  }) async {
    final initPort = ReceivePort();
    final isolate = await Isolate.spawn(
      _workerEntry,
      [initPort.sendPort, classicoJson, enxutoJson, yolo256Bytes, yolo320Bytes],
    );
    final initResp = await initPort.first as List<dynamic>;
    initPort.close();
    final sendPort = initResp[0] as SendPort;
    final has256 = initResp[1] as bool;
    final has320 = initResp[2] as bool;
    final responsePort = ReceivePort();
    return PdiWorker._(
      isolate,
      sendPort,
      responsePort,
      hasYolo256: has256,
      hasYolo320: has320,
    );
  }

  /// Processa frame YUV420 (Android): rotaciona para retrato, detecta ROI (YOLO/PDI/Fixa) e classifica.
  Future<LiveInferenceOutput> processLiveYuv({
    required Uint8List yBytes,
    required Uint8List uBytes,
    required Uint8List vBytes,
    required int width,
    required int height,
    required int yRowStride,
    required int uvRowStride,
    required int uvPixelStride,
    required int sensorOrientation,
    required bool mirrorHorizontal,
    required RoiMode roiMode,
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
      sensorOrientation: sensorOrientation,
      mirrorHorizontal: mirrorHorizontal,
      roiMode: roiMode,
      model: model,
      config: config,
    ));
    return completer.future;
  }

  /// Processa uma foto da câmera ou galeria com extração de ROI + 6 etapas completas.
  Future<DetailedValidationOutput> processEncodedImageDetailed({
    required Uint8List fileBytes,
    required RoiMode roiMode,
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
      roiMode: roiMode,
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
  final int sensorOrientation;
  final bool mirrorHorizontal;
  final RoiMode roiMode;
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
    required this.sensorOrientation,
    required this.mirrorHorizontal,
    required this.roiMode,
    required this.model,
    required this.config,
  });
}

class _EncodedImageReq {
  final int id;
  final SendPort replyTo;
  final Uint8List fileBytes;
  final RoiMode roiMode;
  final ModelKind model;
  final PdiConfig config;

  const _EncodedImageReq({
    required this.id,
    required this.replyTo,
    required this.fileBytes,
    required this.roiMode,
    required this.model,
    required this.config,
  });
}

void _workerEntry(List<dynamic> initArgs) {
  final SendPort mainPort = initArgs[0] as SendPort;
  final String classicoJson = initArgs[1] as String;
  final String? enxutoJson = initArgs[2] as String?;
  final Uint8List? yolo256Bytes = initArgs[3] as Uint8List?;
  final Uint8List? yolo320Bytes = initArgs[4] as Uint8List?;

  final SvmClassifier classico = SvmClassifier.fromJsonString(classicoJson);
  final SvmClassifier? enxuto =
      enxutoJson != null ? SvmClassifier.fromJsonString(enxutoJson) : null;
  final YoloRunner? yolo256 =
      yolo256Bytes != null ? YoloRunner.fromBuffer(yolo256Bytes, threads: 4) : null;
  final YoloRunner? yolo320 =
      yolo320Bytes != null ? YoloRunner.fromBuffer(yolo320Bytes, threads: 4) : null;

  final port = ReceivePort();
  mainPort.send([port.sendPort, yolo256 != null, yolo320 != null]);

  SvmClassifier selectModel(ModelKind kind) {
    if (kind == ModelKind.enxuto && enxuto != null) return enxuto;
    return classico;
  }

  ({double l, double t, double r, double b, String label}) resolveRoi(
    Uint8List rgb,
    int w,
    int h,
    RoiMode mode,
  ) {
    if (mode == RoiMode.semRoi) {
      return (l: 0.0, t: 0.0, r: 1.0, b: 1.0, label: 'Imagem Inteira');
    }
    if (mode == RoiMode.caixaFixa) {
      return (l: 0.20, t: 0.20, r: 0.80, b: 0.80, label: 'Caixa Fixa');
    }
    if (mode == RoiMode.yolo256 || mode == RoiMode.yolo320) {
      final runner = (mode == RoiMode.yolo320 ? (yolo320 ?? yolo256) : (yolo256 ?? yolo320));
      final tag = mode == RoiMode.yolo320 ? 'YOLO 320' : 'YOLO 256';
      if (runner != null) {
        final det = runner.detectRoi(rgb, w, h, confMin: 0.15, paddingPct: 0.10);
        if (det != null) {
          final pct = (det.confidence * 100).round();
          return (
            l: det.left,
            t: det.top,
            r: det.right,
            b: det.bottom,
            label: '$tag (${det.label} $pct%)',
          );
        }
      }
      // Fallback automático para PDI Clássico se YOLO não detectar nada
      final pdiBox = PdiPipeline.detectarRoiPdi(rgb, w, h);
      if (pdiBox != null) {
        return (
          l: pdiBox.left,
          t: pdiBox.top,
          r: pdiBox.right,
          b: pdiBox.bottom,
          label: '$tag → Fallback PDI',
        );
      }
      return (l: 0.20, t: 0.20, r: 0.80, b: 0.80, label: '$tag → Caixa Fixa');
    }

    // RoiMode.pdiClassico
    final pdiBox = PdiPipeline.detectarRoiPdi(rgb, w, h);
    if (pdiBox != null) {
      return (
        l: pdiBox.left,
        t: pdiBox.top,
        r: pdiBox.right,
        b: pdiBox.bottom,
        label: 'ROI PDI Clássico',
      );
    }
    return (l: 0.20, t: 0.20, r: 0.80, b: 0.80, label: 'PDI → Caixa Fixa');
  }

  port.listen((msg) {
    if (msg is _LiveYuvReq) {
      try {
        final sw = Stopwatch()..start();
        final clf = selectModel(msg.model);
        // 1. Converte YUV420 -> RGB JÁ ROTACIONADO para retrato (0/90/180/270 + espelho frontal)
        final upright = _yuv420ToUprightRgb(msg);
        // 2. Detecta ROI (YOLO 256 / YOLO 320 / PDI Clássico / Caixa Fixa)
        final roi = resolveRoi(upright.rgb, upright.width, upright.height, msg.roiMode);
        // 3. Recorta ROI e roda PDI + SVM
        final crop = _cropRgb(upright.rgb, upright.width, upright.height, roi.l, roi.t, roi.r, roi.b);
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
            roiLeft: roi.l,
            roiTop: roi.t,
            roiRight: roi.r,
            roiBottom: roi.b,
            roiLabel: roi.label,
          ),
        ]);
      } catch (e) {
        msg.replyTo.send([msg.id, _WorkerError(e.toString())]);
      }
    } else if (msg is _EncodedImageReq) {
      try {
        final sw = Stopwatch()..start();
        final decoded = img.decodeImage(msg.fileBytes);
        if (decoded == null) {
          throw StateError('Não foi possível decodificar a imagem.');
        }
        final oriented = img.bakeOrientation(decoded);
        final int fullW = oriented.width;
        final int fullH = oriented.height;
        final fullRgb = Uint8List(fullW * fullH * 3);
        int dst = 0;
        for (int y = 0; y < fullH; y++) {
          for (int x = 0; x < fullW; x++) {
            final pixel = oriented.getPixel(x, y);
            fullRgb[dst++] = pixel.r.toInt().clamp(0, 255);
            fullRgb[dst++] = pixel.g.toInt().clamp(0, 255);
            fullRgb[dst++] = pixel.b.toInt().clamp(0, 255);
          }
        }

        // 1. Extrai ROI na foto completa (alinhado ao pipeline Python do PC!)
        final roi = resolveRoi(fullRgb, fullW, fullH, msg.roiMode);

        // Desenha caixa verde da ROI sobre uma versão reduzida da Etapa 1 para visualização
        final acqSmall = PdiPipeline.redimensionarRgbProporcional(fullRgb, fullW, fullH, 360);
        final acqWithBox = _drawGreenBox(
          acqSmall.bytes,
          acqSmall.width,
          acqSmall.height,
          roi.l,
          roi.t,
          roi.r,
          roi.b,
        );

        // 2. Recorta a ROI e executa PDI + SVM completo
        final crop = _cropRgb(fullRgb, fullW, fullH, roi.l, roi.t, roi.r, roi.b);
        final clf = selectModel(msg.model);
        final pdi = PdiPipeline.executar(
          crop.rgb,
          crop.width,
          crop.height,
          config: msg.config,
          extratores: clf.extratores,
          captureStages: true,
        );
        final pred = clf.predict(pdi.features, includeViz: true);

        final acqPng = _encodeRgbPng(acqWithBox, acqSmall.width, acqSmall.height);
        final preprocPng = _encodeGrayPng(pdi.stagePreproc!, pdi.width, pdi.height);
        final otsuPng = _encodeGrayPng(pdi.stageOtsu!, pdi.width, pdi.height);
        final morphPng = _encodeGrayPng(pdi.mask, pdi.width, pdi.height);
        sw.stop();

        msg.replyTo.send([
          msg.id,
          DetailedValidationOutput(
            prediction: pred,
            stageAcquisitionPng: acqPng,
            stagePreprocPng: preprocPng,
            stageOtsuPng: otsuPng,
            stageMorphPng: morphPng,
            roiWidth: pdi.width,
            roiHeight: pdi.height,
            elapsedMs: sw.elapsedMilliseconds,
            otsuThreshold: pdi.otsuThreshold,
            inverted: pdi.inverted,
            foregroundRatio: pdi.foregroundRatio,
            roiLabel: roi.label,
          ),
        ]);
      } catch (e) {
        msg.replyTo.send([msg.id, _WorkerError(e.toString())]);
      }
    }
  });
}

/// Converte YUV420 para RGB já na orientação retrato correta (90° traseira, 270° + espelho frontal).
({Uint8List rgb, int width, int height}) _yuv420ToUprightRgb(_LiveYuvReq req) {
  final int sw = req.width;
  final int sh = req.height;
  final int rot = req.sensorOrientation % 360;
  final bool swapDims = rot == 90 || rot == 270;
  final int dw = swapDims ? sh : sw;
  final int dh = swapDims ? sw : sh;
  final out = Uint8List(dw * dh * 3);

  for (int dy = 0; dy < dh; dy++) {
    for (int dx = 0; dx < dw; dx++) {
      final int mx = req.mirrorHorizontal ? (dw - 1 - dx) : dx;
      int sx, sy;
      if (rot == 90) {
        sx = dy;
        sy = sh - 1 - mx;
      } else if (rot == 270) {
        sx = sw - 1 - dy;
        sy = mx;
      } else if (rot == 180) {
        sx = sw - 1 - mx;
        sy = sh - 1 - dy;
      } else {
        sx = mx;
        sy = dy;
      }

      final int yIdx = sy * req.yRowStride + sx;
      final int uvIdx = (sy >> 1) * req.uvRowStride + (sx >> 1) * req.uvPixelStride;
      final int yp = req.yBytes[yIdx];
      final int up = req.uBytes[uvIdx] - 128;
      final int vp = req.vBytes[uvIdx] - 128;

      final int dst = (dy * dw + dx) * 3;
      out[dst] = (yp + ((1436 * vp) >> 10)).clamp(0, 255);
      out[dst + 1] = (yp - ((352 * up + 731 * vp) >> 10)).clamp(0, 255);
      out[dst + 2] = (yp + ((1814 * up) >> 10)).clamp(0, 255);
    }
  }
  return (rgb: out, width: dw, height: dh);
}

({Uint8List rgb, int width, int height}) _cropRgb(
  Uint8List srcRgb,
  int srcW,
  int srcH,
  double l,
  double t,
  double r,
  double b,
) {
  final int x0 = (l * srcW).floor().clamp(0, srcW - 2);
  final int y0 = (t * srcH).floor().clamp(0, srcH - 2);
  final int x1 = (r * srcW).ceil().clamp(x0 + 2, srcW);
  final int y1 = (b * srcH).ceil().clamp(y0 + 2, srcH);
  final int cw = x1 - x0;
  final int ch = y1 - y0;

  final out = Uint8List(cw * ch * 3);
  int dst = 0;
  for (int y = y0; y < y1; y++) {
    final int rowStart = (y * srcW + x0) * 3;
    final int rowLen = cw * 3;
    out.setRange(dst, dst + rowLen, srcRgb, rowStart);
    dst += rowLen;
  }
  return (rgb: out, width: cw, height: ch);
}

Uint8List _drawGreenBox(
  Uint8List rgb,
  int w,
  int h,
  double l,
  double t,
  double r,
  double b,
) {
  final out = Uint8List.fromList(rgb);
  final int x0 = (l * w).round().clamp(0, w - 1);
  final int y0 = (t * h).round().clamp(0, h - 1);
  final int x1 = (r * w).round().clamp(0, w - 1);
  final int y1 = (b * h).round().clamp(0, h - 1);
  final int thick = math.max(2, math.min(w, h) ~/ 90);

  void setGreen(int x, int y) {
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    final int p = (y * w + x) * 3;
    out[p] = 34;
    out[p + 1] = 197;
    out[p + 2] = 94;
  }

  for (int k = 0; k < thick; k++) {
    for (int x = x0; x <= x1; x++) {
      setGreen(x, y0 + k);
      setGreen(x, y1 - k);
    }
    for (int y = y0; y <= y1; y++) {
      setGreen(x0 + k, y);
      setGreen(x1 - k, y);
    }
  }
  return out;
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
