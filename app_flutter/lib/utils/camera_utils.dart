import 'dart:typed_data';
import 'dart:ui';

import 'package:camera/camera.dart';
import 'package:image/image.dart' as img;

/// Converte `CameraImage` (YUV420 Android ou BGRA8888) para RGB Uint8List.
({Uint8List rgb, int width, int height}) cameraImageToRgb(CameraImage image) {
  final int width = image.width;
  final int height = image.height;
  final out = Uint8List(width * height * 3);

  if (image.format.group == ImageFormatGroup.bgra8888) {
    final bytes = image.planes[0].bytes;
    int dst = 0;
    for (int i = 0; i < bytes.length; i += 4) {
      out[dst++] = bytes[i + 2]; // R
      out[dst++] = bytes[i + 1]; // G
      out[dst++] = bytes[i]; // B
    }
    return (rgb: out, width: width, height: height);
  }

  // YUV420 (padrão Android Camera2)
  final yPlane = image.planes[0];
  final uPlane = image.planes[1];
  final vPlane = image.planes[2];
  final int yRowStride = yPlane.bytesPerRow;
  final int uvRowStride = uPlane.bytesPerRow;
  final int uvPixelStride = uPlane.bytesPerPixel ?? 1;

  int dst = 0;
  for (int y = 0; y < height; y++) {
    final int yRow = y * yRowStride;
    final int uvRow = (y >> 1) * uvRowStride;
    for (int x = 0; x < width; x++) {
      final int uvIdx = uvRow + (x >> 1) * uvPixelStride;
      final int yp = yPlane.bytes[yRow + x];
      final int up = uPlane.bytes[uvIdx] - 128;
      final int vp = vPlane.bytes[uvIdx] - 128;

      final int r = (yp + ((1436 * vp) >> 10)).clamp(0, 255);
      final int g = (yp - ((352 * up + 731 * vp) >> 10)).clamp(0, 255);
      final int b = (yp + ((1814 * up) >> 10)).clamp(0, 255);

      out[dst++] = r;
      out[dst++] = g;
      out[dst++] = b;
    }
  }
  return (rgb: out, width: width, height: height);
}

/// Recorta uma ROI normalizada [0..1] de um buffer RGB.
({Uint8List rgb, int width, int height}) cropRgbNormalized(
  Uint8List srcRgb,
  int srcW,
  int srcH,
  Rect normRect,
) {
  final int x0 = (normRect.left * srcW).floor().clamp(0, srcW - 2);
  final int y0 = (normRect.top * srcH).floor().clamp(0, srcH - 2);
  final int x1 = (normRect.right * srcW).ceil().clamp(x0 + 2, srcW);
  final int y1 = (normRect.bottom * srcH).ceil().clamp(y0 + 2, srcH);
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

/// Codifica a máscara binária (0/255) em PNG leve para exibir na miniatura da UI.
Uint8List encodeMaskPng(Uint8List mask, int width, int height) {
  final image = img.Image(width: width, height: height, numChannels: 1);
  for (int y = 0; y < height; y++) {
    final int rowOff = y * width;
    for (int x = 0; x < width; x++) {
      final int v = mask[rowOff + x];
      image.setPixelR(x, y, v);
    }
  }
  return Uint8List.fromList(img.encodePng(image));
}
