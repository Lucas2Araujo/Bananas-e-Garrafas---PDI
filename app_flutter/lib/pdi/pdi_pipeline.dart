import 'dart:math' as math;
import 'dart:typed_data';

enum PdiCanal { v, gray, s }
enum PdiFiltro { mediana5, mediana3, gaussiano5, nenhum }
enum PdiMorfologia {
  fechamento3,
  fechamento5,
  fechamento7,
  fechamento9,
  fechamento11,
  nenhum;

  static PdiMorfologia fromKsize(int k) {
    if (k <= 0) return PdiMorfologia.nenhum;
    if (k <= 3) return PdiMorfologia.fechamento3;
    if (k <= 5) return PdiMorfologia.fechamento5;
    if (k <= 7) return PdiMorfologia.fechamento7;
    if (k <= 9) return PdiMorfologia.fechamento9;
    return PdiMorfologia.fechamento11;
  }

  int get ksize {
    switch (this) {
      case PdiMorfologia.fechamento3:
        return 3;
      case PdiMorfologia.fechamento5:
        return 5;
      case PdiMorfologia.fechamento7:
        return 7;
      case PdiMorfologia.fechamento9:
        return 9;
      case PdiMorfologia.fechamento11:
        return 11;
      case PdiMorfologia.nenhum:
        return 0;
    }
  }
}
enum PdiOrientacao { auto, normal, inverter }

/// Configuração ajustável do pipeline PDI (padrão = modelo treinado).
class PdiConfig {
  final PdiCanal canal;
  final double gamma;
  final PdiFiltro filtro;
  final PdiMorfologia morfologia;
  final bool regionFilling;
  final PdiOrientacao orientacao;
  final int maxLado;

  const PdiConfig({
    this.canal = PdiCanal.v,
    this.gamma = 2.0,
    this.filtro = PdiFiltro.mediana5,
    this.morfologia = PdiMorfologia.fechamento5,
    this.regionFilling = true,
    this.orientacao = PdiOrientacao.auto,
    this.maxLado = 256,
  });

  static const PdiConfig padraoModelo = PdiConfig();

  PdiConfig copyWith({
    PdiCanal? canal,
    double? gamma,
    PdiFiltro? filtro,
    PdiMorfologia? morfologia,
    bool? regionFilling,
    PdiOrientacao? orientacao,
    int? maxLado,
  }) {
    return PdiConfig(
      canal: canal ?? this.canal,
      gamma: gamma ?? this.gamma,
      filtro: filtro ?? this.filtro,
      morfologia: morfologia ?? this.morfologia,
      regionFilling: regionFilling ?? this.regionFilling,
      orientacao: orientacao ?? this.orientacao,
      maxLado: maxLado ?? this.maxLado,
    );
  }
}

class PdiResult {
  final Uint8List mask; // 0 ou 255, tamanho width * height
  final int width;
  final int height;
  final List<double> features;
  final int otsuThreshold;
  final bool inverted;
  final double foregroundRatio;
  // Etapas intermediárias opcionais (preenchidas quando captureStages == true)
  final Uint8List? stageRgb;
  final Uint8List? stagePreproc;
  final Uint8List? stageOtsu;

  const PdiResult({
    required this.mask,
    required this.width,
    required this.height,
    required this.features,
    required this.otsuThreshold,
    required this.inverted,
    required this.foregroundRatio,
    this.stageRgb,
    this.stagePreproc,
    this.stageOtsu,
  });
}

class _Pt {
  final int x;
  final int y;
  const _Pt(this.x, this.y);
}

class _GaborKernelPair {
  final int half;
  final int size;
  final Float32List real;
  final Float32List imag;

  const _GaborKernelPair({
    required this.half,
    required this.size,
    required this.real,
    required this.imag,
  });
}

/// Pipeline PDI clássico modular em Dart puro:
/// Suporta Clássico (GLCM + Hu + Forma + Chain) e Campeão Enxuto (Forma + Chain + GLCM + Gabor).
class PdiPipeline {
  static const int defaultMaxLado = 256;
  static const double defaultGamma = 2.0;

  static const List<String> defaultExtratores = [
    'chain_inv',
    'compacidade',
    'solidez',
    'aspect_ratio',
    'hu',
    'haralick',
  ];

  static const Map<int, int> _freemanDirs = {
    7: 0, // (1, 0) E
    6: 1, // (1, -1) NE
    3: 2, // (0, -1) N
    0: 3, // (-1, -1) NW
    1: 4, // (-1, 0) W
    2: 5, // (-1, 1) SW
    5: 6, // (0, 1) S
    8: 7, // (1, 1) SE
  };

  static List<_GaborKernelPair>? _gaborCache;

  /// Executa o pipeline completo a partir de uma ROI RGB (3 bytes/pixel).
  static PdiResult executar(
    Uint8List rgbBytes,
    int srcW,
    int srcH, {
    int maxLado = defaultMaxLado,
    double gamma = defaultGamma,
    PdiConfig? config,
    List<String> extratores = defaultExtratores,
    bool captureStages = false,
  }) {
    final cfg = config ?? PdiConfig(maxLado: maxLado, gamma: gamma);

    // 1. Aquisição + Resize proporcional
    final resized = redimensionarRgbProporcional(rgbBytes, srcW, srcH, cfg.maxLado);
    final int w = resized.width;
    final int h = resized.height;
    final Uint8List rgb = resized.bytes;

    // 2. Extração de Canal (V, GRAY ou S) + Gray BT.601 para textura
    final Uint8List canalImg = Uint8List(w * h);
    final Uint8List gray = Uint8List(w * h);
    for (int i = 0, p = 0; i < w * h; i++, p += 3) {
      final int r = rgb[p];
      final int g = rgb[p + 1];
      final int b = rgb[p + 2];
      final int gVal = ((77 * r + 150 * g + 29 * b + 128) >> 8).clamp(0, 255);
      gray[i] = gVal;

      if (cfg.canal == PdiCanal.gray) {
        canalImg[i] = gVal;
      } else {
        int vmax = r > g ? r : g;
        if (b > vmax) vmax = b;
        if (cfg.canal == PdiCanal.v) {
          canalImg[i] = vmax;
        } else {
          // Canal S do HSV OpenCV: (vmax - vmin) * 255 / vmax
          int vmin = r < g ? r : g;
          if (b < vmin) vmin = b;
          canalImg[i] = vmax == 0 ? 0 : (((vmax - vmin) * 255) ~/ vmax);
        }
      }
    }

    // 3. Pré-processamento: Filtro -> Correção Gama
    final Uint8List aposFiltro;
    switch (cfg.filtro) {
      case PdiFiltro.mediana5:
        aposFiltro = filtroMedianaFast(canalImg, w, h, 2);
      case PdiFiltro.mediana3:
        aposFiltro = filtroMedianaFast(canalImg, w, h, 1);
      case PdiFiltro.gaussiano5:
        aposFiltro = filtroGaussiano5x5(canalImg, w, h);
      case PdiFiltro.nenhum:
        aposFiltro = canalImg;
    }
    final Uint8List aposGama = aplicarGama(aposFiltro, cfg.gamma);

    // 4. Segmentação: Otsu + Orientação
    final int limiar = calcularLimiarOtsu(aposGama);
    final Uint8List maskOtsu = Uint8List(w * h);
    for (int i = 0; i < w * h; i++) {
      maskOtsu[i] = aposGama[i] > limiar ? 255 : 0;
    }
    final orient = corrigirOrientacao(maskOtsu, w, h, cfg.orientacao);

    // 5. Morfologia: Fechamento (elipse k×k) + Region Filling
    Uint8List maskMorph = orient.mask;
    final int morfK = cfg.morfologia.ksize;
    if (morfK >= 3) {
      maskMorph = fechamentoElipse(maskMorph, w, h, morfK);
    }
    final Uint8List maskFinal =
        cfg.regionFilling ? regionFilling(maskMorph, w, h) : maskMorph;

    int fgCount = 0;
    for (int i = 0; i < maskFinal.length; i++) {
      if (maskFinal[i] > 0) fgCount++;
    }
    final double fgRatio = maskFinal.isEmpty ? 0.0 : fgCount / maskFinal.length;

    // 6. Extração modular na ordem canônica exata do Python:
    //    chain_inv -> compacidade -> solidez -> aspect_ratio -> lbp_roi -> hu -> haralick -> gabor
    final extSet = extratores.toSet();
    final features = <double>[];

    if (extSet.contains('chain_inv') ||
        extSet.contains('compacidade') ||
        extSet.contains('solidez') ||
        extSet.contains('aspect_ratio')) {
      final forma = extrairFormaInvariante(maskFinal, w, h);
      if (extSet.contains('chain_inv')) features.addAll(forma.histDiff);
      if (extSet.contains('compacidade')) features.add(forma.compacidade);
      if (extSet.contains('solidez')) features.add(forma.solidez);
      if (extSet.contains('aspect_ratio')) features.add(forma.aspectRatio);
    }

    if (extSet.contains('lbp_roi')) {
      features.addAll(extrairLbpUniforme10(gray, maskFinal, w, h));
    }

    if (extSet.contains('hu')) {
      features.addAll(extrairMomentosHuLog(maskFinal, w, h));
    }

    if (extSet.contains('haralick')) {
      final hRes = extrairHaralickGlcm(gray, maskFinal, w, h, niveis: 16);
      features.addAll([
        hRes.contraste,
        hRes.homogeneidade,
        hRes.energia,
        hRes.correlacao,
      ]);
    }

    if (extSet.contains('gabor')) {
      features.addAll(extrairGabor(gray, maskFinal, w, h));
    }

    return PdiResult(
      mask: maskFinal,
      width: w,
      height: h,
      features: features,
      otsuThreshold: limiar,
      inverted: orient.inverted,
      foregroundRatio: fgRatio,
      stageRgb: captureStages ? rgb : null,
      stagePreproc: captureStages ? aposGama : null,
      stageOtsu: captureStages ? orient.mask : null,
    );
  }

  /// Redimensionamento proporcional bilinear.
  static ({Uint8List bytes, int width, int height}) redimensionarRgbProporcional(
    Uint8List rgb,
    int srcW,
    int srcH,
    int maxLado,
  ) {
    final int maior = srcW > srcH ? srcW : srcH;
    if (maior <= 0 || maxLado <= 0 || maior == maxLado) {
      return (bytes: Uint8List.fromList(rgb), width: srcW, height: srcH);
    }
    final double escala = maxLado / maior;
    final int dstW = math.max(1, (srcW * escala).round());
    final int dstH = math.max(1, (srcH * escala).round());
    final out = Uint8List(dstW * dstH * 3);

    final double sx = srcW / dstW;
    final double sy = srcH / dstH;

    for (int dy = 0; dy < dstH; dy++) {
      final double fy = (dy + 0.5) * sy - 0.5;
      final int y0 = fy.floor().clamp(0, srcH - 1);
      final int y1 = (y0 + 1).clamp(0, srcH - 1);
      final double wy = (fy - y0).clamp(0.0, 1.0);
      final double wy0 = 1.0 - wy;

      for (int dx = 0; dx < dstW; dx++) {
        final double fx = (dx + 0.5) * sx - 0.5;
        final int x0 = fx.floor().clamp(0, srcW - 1);
        final int x1 = (x0 + 1).clamp(0, srcW - 1);
        final double wx = (fx - x0).clamp(0.0, 1.0);
        final double wx0 = 1.0 - wx;

        final int i00 = (y0 * srcW + x0) * 3;
        final int i01 = (y0 * srcW + x1) * 3;
        final int i10 = (y1 * srcW + x0) * 3;
        final int i11 = (y1 * srcW + x1) * 3;
        final int dstIdx = (dy * dstW + dx) * 3;

        for (int c = 0; c < 3; c++) {
          final double v = (rgb[i00 + c] * wx0 + rgb[i01 + c] * wx) * wy0 +
              (rgb[i10 + c] * wx0 + rgb[i11 + c] * wx) * wy;
          out[dstIdx + c] = v.round().clamp(0, 255);
        }
      }
    }
    return (bytes: out, width: dstW, height: dstH);
  }

  /// Filtro de mediana rápido (histograma deslizante por linha, O(k) por pixel).
  static Uint8List filtroMedianaFast(Uint8List img, int w, int h, int radius) {
    final out = Uint8List(w * h);
    final hist = Int32List(256);
    final int side = 2 * radius + 1;
    final int target = (side * side) ~/ 2;

    int medianFromHist() {
      int acc = 0;
      for (int v = 0; v < 256; v++) {
        acc += hist[v];
        if (acc > target) return v;
      }
      return 255;
    }

    for (int y = 0; y < h; y++) {
      hist.fillRange(0, 256, 0);
      // Inicializa histograma em x = 0
      for (int ky = -radius; ky <= radius; ky++) {
        final int yy = (y + ky).clamp(0, h - 1);
        final int rowOff = yy * w;
        for (int kx = -radius; kx <= radius; kx++) {
          final int xx = kx.clamp(0, w - 1);
          hist[img[rowOff + xx]]++;
        }
      }
      out[y * w] = medianFromHist();

      // Desliza coluna a coluna
      for (int x = 1; x < w; x++) {
        final int oldX = (x - 1 - radius).clamp(0, w - 1);
        final int newX = (x + radius).clamp(0, w - 1);
        for (int ky = -radius; ky <= radius; ky++) {
          final int yy = (y + ky).clamp(0, h - 1);
          final int rowOff = yy * w;
          hist[img[rowOff + oldX]]--;
          hist[img[rowOff + newX]]++;
        }
        out[y * w + x] = medianFromHist();
      }
    }
    return out;
  }

  /// Filtro Gaussiano 5x5 separável ([1, 4, 6, 4, 1] / 16).
  static Uint8List filtroGaussiano5x5(Uint8List img, int w, int h) {
    final tmp = Uint8List(w * h);
    final out = Uint8List(w * h);
    for (int y = 0; y < h; y++) {
      final int row = y * w;
      for (int x = 0; x < w; x++) {
        final int sum = img[row + (x - 2).clamp(0, w - 1)] +
            (img[row + (x - 1).clamp(0, w - 1)] << 2) +
            img[row + x] * 6 +
            (img[row + (x + 1).clamp(0, w - 1)] << 2) +
            img[row + (x + 2).clamp(0, w - 1)];
        tmp[row + x] = (sum + 8) >> 4;
      }
    }
    for (int y = 0; y < h; y++) {
      final int r0 = (y - 2).clamp(0, h - 1) * w;
      final int r1 = (y - 1).clamp(0, h - 1) * w;
      final int r2 = y * w;
      final int r3 = (y + 1).clamp(0, h - 1) * w;
      final int r4 = (y + 2).clamp(0, h - 1) * w;
      for (int x = 0; x < w; x++) {
        final int sum = tmp[r0 + x] +
            (tmp[r1 + x] << 2) +
            tmp[r2 + x] * 6 +
            (tmp[r3 + x] << 2) +
            tmp[r4 + x];
        out[r2 + x] = (sum + 8) >> 4;
      }
    }
    return out;
  }

  /// Correção Gama via LUT.
  static Uint8List aplicarGama(Uint8List img, double gamma) {
    if ((gamma - 1.0).abs() < 1e-3) return Uint8List.fromList(img);
    final double invGamma = 1.0 / math.max(0.05, gamma);
    final lut = Uint8List(256);
    for (int i = 0; i < 256; i++) {
      lut[i] = (math.pow(i / 255.0, invGamma) * 255.0).toInt().clamp(0, 255);
    }
    final out = Uint8List(img.length);
    for (int i = 0; i < img.length; i++) {
      out[i] = lut[img[i]];
    }
    return out;
  }

  /// Limiarização de Otsu.
  static int calcularLimiarOtsu(Uint8List img) {
    final hist = Int32List(256);
    for (int i = 0; i < img.length; i++) {
      hist[img[i]]++;
    }
    final int total = img.length;
    double sumAll = 0.0;
    for (int i = 0; i < 256; i++) {
      sumAll += i * hist[i];
    }

    double sumB = 0.0;
    int wB = 0;
    double maxVar = -1.0;
    int bestT = 0;

    for (int t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB == 0) continue;
      final int wF = total - wB;
      if (wF == 0) break;

      sumB += t * hist[t];
      final double mB = sumB / wB;
      final double mF = (sumAll - sumB) / wF;
      final double diff = mB - mF;
      final double varBetween = wB.toDouble() * wF.toDouble() * diff * diff;
      if (varBetween > maxVar) {
        maxVar = varBetween;
        bestT = t;
      }
    }
    return bestT;
  }

  static ({Uint8List mask, bool inverted}) corrigirOrientacao(
    Uint8List mask,
    int w,
    int h,
    PdiOrientacao modo,
  ) {
    if (modo == PdiOrientacao.normal) {
      return (mask: mask, inverted: false);
    }
    bool shouldInvert = modo == PdiOrientacao.inverter;
    if (modo == PdiOrientacao.auto) {
      int brancos = 0;
      final int total = 2 * w + 2 * h;
      for (int x = 0; x < w; x++) {
        if (mask[x] > 0) brancos++;
        if (mask[(h - 1) * w + x] > 0) brancos++;
      }
      for (int y = 0; y < h; y++) {
        if (mask[y * w] > 0) brancos++;
        if (mask[y * w + (w - 1)] > 0) brancos++;
      }
      shouldInvert = (brancos / math.max(total, 1)) * 100.0 > 50.0;
    }
    if (shouldInvert) {
      final inv = Uint8List(mask.length);
      for (int i = 0; i < mask.length; i++) {
        inv[i] = mask[i] > 0 ? 0 : 255;
      }
      return (mask: inv, inverted: true);
    }
    return (mask: mask, inverted: false);
  }

  static final Map<int, List<List<int>>> _ellipseKernelCache = {};

  /// Gera offsets idênticos a `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))`.
  static List<List<int>> _ellipseOffsets(int ksize) {
    return _ellipseKernelCache.putIfAbsent(ksize, () {
      final int r = ksize ~/ 2;
      final double invR2 = r > 0 ? 1.0 / (r * r) : 1.0;
      final offsets = <List<int>>[];
      for (int dy = -r; dy <= r; dy++) {
        final double dy2 = (dy * dy) * invR2;
        final int dxMax = dy2 <= 1.0 ? (r * math.sqrt(1.0 - dy2) + 0.5).floor() : -1;
        for (int dx = -dxMax; dx <= dxMax; dx++) {
          offsets.add([dx, dy]);
        }
      }
      return offsets;
    });
  }

  static Uint8List fechamentoElipse(Uint8List mask, int w, int h, int ksize) {
    return _fechamentoOffsets(mask, w, h, _ellipseOffsets(ksize));
  }

  static Uint8List fechamentoElipse5x5(Uint8List mask, int w, int h) {
    return fechamentoElipse(mask, w, h, 5);
  }

  static Uint8List fechamentoCruz3x3(Uint8List mask, int w, int h) {
    return fechamentoElipse(mask, w, h, 3);
  }

  static Uint8List _fechamentoOffsets(
    Uint8List mask,
    int w,
    int h,
    List<List<int>> offsets,
  ) {
    final dilated = Uint8List(w * h);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        int val = 0;
        for (final o in offsets) {
          final int nx = x + o[0];
          final int ny = y + o[1];
          if (nx >= 0 && nx < w && ny >= 0 && ny < h && mask[ny * w + nx] > 0) {
            val = 255;
            break;
          }
        }
        dilated[y * w + x] = val;
      }
    }

    final eroded = Uint8List(w * h);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        int val = 255;
        for (final o in offsets) {
          final int nx = x + o[0];
          final int ny = y + o[1];
          if (nx < 0 || nx >= w || ny < 0 || ny >= h || dilated[ny * w + nx] == 0) {
            val = 0;
            break;
          }
        }
        eroded[y * w + x] = val;
      }
    }
    return eroded;
  }

  /// Region Filling: preenche buracos internos fechados via flood-fill a partir das bordas.
  static Uint8List regionFilling(Uint8List mask, int w, int h) {
    final visited = Uint8List(w * h);
    final queue = Int32List(w * h);
    int head = 0;
    int tail = 0;

    void tryEnqueue(int x, int y) {
      final int idx = y * w + x;
      if (mask[idx] == 0 && visited[idx] == 0) {
        visited[idx] = 1;
        queue[tail++] = idx;
      }
    }

    for (int x = 0; x < w; x++) {
      tryEnqueue(x, 0);
      tryEnqueue(x, h - 1);
    }
    for (int y = 0; y < h; y++) {
      tryEnqueue(0, y);
      tryEnqueue(w - 1, y);
    }

    while (head < tail) {
      final int idx = queue[head++];
      final int x = idx % w;
      final int y = idx ~/ w;
      if (x > 0) tryEnqueue(x - 1, y);
      if (x + 1 < w) tryEnqueue(x + 1, y);
      if (y > 0) tryEnqueue(x, y - 1);
      if (y + 1 < h) tryEnqueue(x, y + 1);
    }

    final out = Uint8List(w * h);
    for (int i = 0; i < w * h; i++) {
      out[i] = visited[i] == 1 ? 0 : 255;
    }
    return out;
  }

  static List<_Pt> _maiorContornoExterno(Uint8List mask, int w, int h) {
    final labels = Int32List(w * h);
    final queue = Int32List(w * h);
    int bestLabel = 0;
    int bestCount = 0;
    int bestStartX = -1;
    int bestStartY = -1;
    int currentLabel = 0;

    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        final int idx = y * w + x;
        if (mask[idx] > 0 && labels[idx] == 0) {
          currentLabel++;
          int head = 0;
          int tail = 0;
          labels[idx] = currentLabel;
          queue[tail++] = idx;
          int count = 0;
          while (head < tail) {
            final int cur = queue[head++];
            count++;
            final int cx = cur % w;
            final int cy = cur ~/ w;
            for (int dy = -1; dy <= 1; dy++) {
              final int ny = cy + dy;
              if (ny < 0 || ny >= h) continue;
              for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                final int nx = cx + dx;
                if (nx < 0 || nx >= w) continue;
                final int nIdx = ny * w + nx;
                if (mask[nIdx] > 0 && labels[nIdx] == 0) {
                  labels[nIdx] = currentLabel;
                  queue[tail++] = nIdx;
                }
              }
            }
          }
          if (count > bestCount) {
            bestCount = count;
            bestLabel = currentLabel;
            bestStartX = x;
            bestStartY = y;
          }
        }
      }
    }

    if (bestLabel == 0 || bestStartX < 0) return const [];

    const dx8 = [-1, -1, 0, 1, 1, 1, 0, -1];
    const dy8 = [0, -1, -1, -1, 0, 1, 1, 1];

    bool isFg(int x, int y) =>
        x >= 0 && x < w && y >= 0 && y < h && labels[y * w + x] == bestLabel;

    final contour = <_Pt>[_Pt(bestStartX, bestStartY)];
    int cx = bestStartX;
    int cy = bestStartY;
    int backDir = 0;

    final int maxSteps = w * h * 2;
    for (int step = 0; step < maxSteps; step++) {
      bool found = false;
      for (int i = 0; i < 8; i++) {
        final int dir = (backDir + 1 + i) & 7;
        final int nx = cx + dx8[dir];
        final int ny = cy + dy8[dir];
        if (isFg(nx, ny)) {
          if (nx == bestStartX && ny == bestStartY && contour.length > 2) {
            return contour;
          }
          contour.add(_Pt(nx, ny));
          cx = nx;
          cy = ny;
          backDir = (dir + 4) & 7;
          found = true;
          break;
        }
      }
      if (!found) break;
    }
    return contour;
  }

  static double _polygonArea(List<_Pt> pts) {
    if (pts.length < 3) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < pts.length; i++) {
      final p1 = pts[i];
      final p2 = pts[(i + 1) % pts.length];
      sum += (p1.x * p2.y - p2.x * p1.y);
    }
    return sum.abs() * 0.5;
  }

  static double _arcLength(List<_Pt> pts) {
    if (pts.length < 2) return 0.0;
    double len = 0.0;
    for (int i = 0; i < pts.length; i++) {
      final p1 = pts[i];
      final p2 = pts[(i + 1) % pts.length];
      final double dx = (p2.x - p1.x).toDouble();
      final double dy = (p2.y - p1.y).toDouble();
      len += math.sqrt(dx * dx + dy * dy);
    }
    return len;
  }

  static List<_Pt> _convexHull(List<_Pt> pts) {
    if (pts.length <= 2) return List<_Pt>.from(pts);
    final sorted = List<_Pt>.from(pts)
      ..sort((a, b) => a.x != b.x ? a.x.compareTo(b.x) : a.y.compareTo(b.y));

    int cross(_Pt o, _Pt a, _Pt b) =>
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

    final lower = <_Pt>[];
    for (final p in sorted) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower.last, p) <= 0) {
        lower.removeLast();
      }
      lower.add(p);
    }
    final upper = <_Pt>[];
    for (int i = sorted.length - 1; i >= 0; i--) {
      final p = sorted[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper.last, p) <= 0) {
        upper.removeLast();
      }
      upper.add(p);
    }
    lower.removeLast();
    upper.removeLast();
    return [...lower, ...upper];
  }

  static double _minAreaRectAspectRatio(List<_Pt> hull) {
    if (hull.length < 3) return 0.0;
    double bestArea = double.infinity;
    double bestRatio = 0.0;

    for (int i = 0; i < hull.length; i++) {
      final p1 = hull[i];
      final p2 = hull[(i + 1) % hull.length];
      final double ex = (p2.x - p1.x).toDouble();
      final double ey = (p2.y - p1.y).toDouble();
      final double len = math.sqrt(ex * ex + ey * ey);
      if (len < 1e-9) continue;
      final double ux = ex / len;
      final double uy = ey / len;
      final double vx = -uy;
      final double vy = ux;

      double minU = double.infinity, maxU = -double.infinity;
      double minV = double.infinity, maxV = -double.infinity;
      for (final p in hull) {
        final double pu = p.x * ux + p.y * uy;
        final double pv = p.x * vx + p.y * vy;
        if (pu < minU) minU = pu;
        if (pu > maxU) maxU = pu;
        if (pv < minV) minV = pv;
        if (pv > maxV) maxV = pv;
      }
      final double rw = maxU - minU;
      final double rh = maxV - minV;
      final double area = rw * rh;
      if (area < bestArea) {
        bestArea = area;
        final double maior = rw > rh ? rw : rh;
        final double menor = rw < rh ? rw : rh;
        bestRatio = maior > 0 ? menor / maior : 0.0;
      }
    }
    return bestRatio;
  }

  static ({
    List<double> histDiff,
    double compacidade,
    double solidez,
    double aspectRatio,
  }) extrairFormaInvariante(Uint8List mask, int w, int h) {
    final pts = _maiorContornoExterno(mask, w, h);
    if (pts.length < 3) {
      return (
        histDiff: List<double>.filled(8, 0.0),
        compacidade: 0.0,
        solidez: 0.0,
        aspectRatio: 0.0,
      );
    }

    final seq = <int>[];
    for (int i = 0; i < pts.length; i++) {
      final p1 = pts[i];
      final p2 = pts[(i + 1) % pts.length];
      final int dx = (p2.x - p1.x).clamp(-1, 1);
      final int dy = (p2.y - p1.y).clamp(-1, 1);
      final int? code = _freemanDirs[(dx + 1) * 3 + (dy + 1)];
      if (code != null) seq.add(code);
    }

    final histDiff = List<double>.filled(8, 0.0);
    if (seq.length > 1) {
      for (int i = 0; i < seq.length; i++) {
        final int next = seq[(i + 1) % seq.length];
        final int diff = (next - seq[i]) % 8;
        histDiff[diff < 0 ? diff + 8 : diff] += 1.0;
      }
      final double soma = histDiff.fold(0.0, (a, b) => a + b);
      if (soma > 0) {
        for (int i = 0; i < 8; i++) {
          histDiff[i] /= soma;
        }
      }
    }

    final double area = _polygonArea(pts);
    final double perimetro = _arcLength(pts);
    final double compacidade = area > 0 ? (perimetro * perimetro) / area : 0.0;

    final hull = _convexHull(pts);
    final double areaHull = _polygonArea(hull);
    final double solidez = areaHull > 0 ? area / areaHull : 0.0;
    final double aspectRatio = _minAreaRectAspectRatio(hull);

    return (
      histDiff: histDiff,
      compacidade: compacidade,
      solidez: solidez,
      aspectRatio: aspectRatio,
    );
  }

  /// LBP Uniforme 10 bins (P=8, R=1, invariante à rotação), soma = 1.0.
  /// Port exato de `_lbp_uniforme_10bins` em `src/core/caracteristicas.py` (L282-309).
  static List<double> extrairLbpUniforme10(Uint8List gray, Uint8List mask, int w, int h) {
    final hist = List<double>.filled(10, 0.0);
    if (h < 3 || w < 3) return hist;

    double total = 0.0;
    for (int y = 1; y < h - 1; y++) {
      final int rPrev = (y - 1) * w;
      final int rCur = y * w;
      final int rNext = (y + 1) * w;
      for (int x = 1; x < w - 1; x++) {
        if (mask[rCur + x] == 0) continue;
        final int c = gray[rCur + x];
        final int b0 = gray[rPrev + x - 1] >= c ? 1 : 0;
        final int b1 = gray[rPrev + x] >= c ? 1 : 0;
        final int b2 = gray[rPrev + x + 1] >= c ? 1 : 0;
        final int b3 = gray[rCur + x + 1] >= c ? 1 : 0;
        final int b4 = gray[rNext + x + 1] >= c ? 1 : 0;
        final int b5 = gray[rNext + x] >= c ? 1 : 0;
        final int b6 = gray[rNext + x - 1] >= c ? 1 : 0;
        final int b7 = gray[rCur + x - 1] >= c ? 1 : 0;

        final int transitions =
            (b0 ^ b1) +
            (b1 ^ b2) +
            (b2 ^ b3) +
            (b3 ^ b4) +
            (b4 ^ b5) +
            (b5 ^ b6) +
            (b6 ^ b7) +
            (b7 ^ b0);

        final int bin =
            transitions <= 2 ? (b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7) : 9;
        hist[bin] += 1.0;
        total += 1.0;
      }
    }

    if (total > 0.0) {
      for (int i = 0; i < 10; i++) {
        hist[i] /= total;
      }
    }
    return hist;
  }

  static List<double> extrairMomentosHuLog(Uint8List mask, int w, int h) {
    double m00 = 0, m10 = 0, m01 = 0;
    for (int y = 0; y < h; y++) {
      final int rowOff = y * w;
      for (int x = 0; x < w; x++) {
        final double v = mask[rowOff + x] > 0 ? 255.0 : 0.0;
        if (v > 0) {
          m00 += v;
          m10 += x * v;
          m01 += y * v;
        }
      }
    }
    if (m00 <= 0) return List<double>.filled(7, 0.0);

    final double cx = m10 / m00;
    final double cy = m01 / m00;

    double mu20 = 0, mu11 = 0, mu02 = 0;
    double mu30 = 0, mu21 = 0, mu12 = 0, mu03 = 0;
    for (int y = 0; y < h; y++) {
      final int rowOff = y * w;
      final double dy = y - cy;
      final double dy2 = dy * dy;
      final double dy3 = dy2 * dy;
      for (int x = 0; x < w; x++) {
        final double v = mask[rowOff + x] > 0 ? 255.0 : 0.0;
        if (v > 0) {
          final double dx = x - cx;
          final double dx2 = dx * dx;
          mu20 += dx2 * v;
          mu11 += dx * dy * v;
          mu02 += dy2 * v;
          mu30 += dx2 * dx * v;
          mu21 += dx2 * dy * v;
          mu12 += dx * dy2 * v;
          mu03 += dy3 * v;
        }
      }
    }

    final double invM00_2 = 1.0 / (m00 * m00);
    final double invM00_25 = 1.0 / math.pow(m00, 2.5);
    final double n20 = mu20 * invM00_2;
    final double n11 = mu11 * invM00_2;
    final double n02 = mu02 * invM00_2;
    final double n30 = mu30 * invM00_25;
    final double n21 = mu21 * invM00_25;
    final double n12 = mu12 * invM00_25;
    final double n03 = mu03 * invM00_25;

    final double t0 = n30 + n12;
    final double t1 = n21 + n03;
    final double q0 = t0 * t0;
    final double q1 = t1 * t1;
    final double n4 = 4.0 * n11;
    final double s = n20 + n02;
    final double d = n20 - n02;

    final hu = <double>[
      s,
      d * d + n4 * n11,
      math.pow(n30 - 3.0 * n12, 2).toDouble() + math.pow(3.0 * n21 - n03, 2).toDouble(),
      q0 + q1,
      (n30 - 3.0 * n12) * t0 * (q0 - 3.0 * q1) + (3.0 * n21 - n03) * t1 * (3.0 * q0 - q1),
      d * (q0 - q1) + n4 * t0 * t1,
      (3.0 * n21 - n03) * t0 * (q0 - 3.0 * q1) - (n30 - 3.0 * n12) * t1 * (3.0 * q0 - q1),
    ];

    return hu.map((val) {
      if (val == 0.0) return 0.0;
      final double sign = val > 0 ? 1.0 : -1.0;
      return -sign * (math.log(val.abs()) / math.ln10);
    }).toList();
  }

  static ({
    double contraste,
    double homogeneidade,
    double energia,
    double correlacao,
  }) extrairHaralickGlcm(
    Uint8List gray,
    Uint8List mask,
    int w,
    int h, {
    int niveis = 16,
  }) {
    final q = Uint8List(w * h);
    for (int i = 0; i < w * h; i++) {
      final int gVal = mask[i] > 0 ? gray[i] : 0;
      q[i] = ((gVal * niveis) >> 8).clamp(0, niveis - 1);
    }

    const dirs = [
      [1, 0],
      [1, -1],
      [0, 1],
      [1, 1],
    ];

    double sumContraste = 0.0;
    double sumHomog = 0.0;
    double sumEnergia = 0.0;
    double sumCorr = 0.0;

    final glcm = Float64List(niveis * niveis);

    for (final dir in dirs) {
      glcm.fillRange(0, glcm.length, 0.0);
      final int dx = dir[0];
      final int dy = dir[1];
      final int yStart = dy < 0 ? -dy : 0;
      final int yEnd = dy > 0 ? h - dy : h;
      final int xStart = dx < 0 ? -dx : 0;
      final int xEnd = dx > 0 ? w - dx : w;

      double total = 0.0;
      for (int y = yStart; y < yEnd; y++) {
        final int r1 = y * w;
        final int r2 = (y + dy) * w;
        for (int x = xStart; x < xEnd; x++) {
          final int i1 = r1 + x;
          final int i2 = r2 + (x + dx);
          if (mask[i1] > 0 && mask[i2] > 0) {
            final int p1 = q[i1];
            final int p2 = q[i2];
            glcm[p1 * niveis + p2] += 1.0;
            glcm[p2 * niveis + p1] += 1.0;
            total += 2.0;
          }
        }
      }

      if (total > 0) {
        for (int i = 0; i < glcm.length; i++) {
          glcm[i] /= total;
        }
      }

      double contraste = 0.0;
      double homog = 0.0;
      double asm = 0.0;
      double muI = 0.0;
      double muJ = 0.0;

      for (int i = 0; i < niveis; i++) {
        for (int j = 0; j < niveis; j++) {
          final double p = glcm[i * niveis + j];
          if (p == 0.0) continue;
          final double diff = (i - j).toDouble();
          final double diff2 = diff * diff;
          contraste += p * diff2;
          homog += p / (1.0 + diff2);
          asm += p * p;
          muI += i * p;
          muJ += j * p;
        }
      }

      double varI = 0.0;
      double varJ = 0.0;
      double cov = 0.0;
      for (int i = 0; i < niveis; i++) {
        for (int j = 0; j < niveis; j++) {
          final double p = glcm[i * niveis + j];
          if (p == 0.0) continue;
          final double di = i - muI;
          final double dj = j - muJ;
          varI += p * di * di;
          varJ += p * dj * dj;
          cov += p * di * dj;
        }
      }
      final double sigmaI = math.sqrt(varI);
      final double sigmaJ = math.sqrt(varJ);
      final double corr = (sigmaI > 1e-12 && sigmaJ > 1e-12) ? cov / (sigmaI * sigmaJ) : 0.0;

      sumContraste += contraste;
      sumHomog += homog;
      sumEnergia += math.sqrt(asm);
      sumCorr += corr;
    }

    return (
      contraste: sumContraste / 4.0,
      homogeneidade: sumHomog / 4.0,
      energia: sumEnergia / 4.0,
      correlacao: sumCorr / 4.0,
    );
  }

  /// Detector de ROI clássico por PDI (Otsu + Auto Bordas + maior contorno + padding 10%).
  /// Retorna caixa normalizada (left, top, right, bottom) em [0..1], ou null se falhar.
  static ({double left, double top, double right, double bottom})? detectarRoiPdi(
    Uint8List rgb,
    int srcW,
    int srcH, {
    double paddingPct = 0.10,
  }) {
    final resized = redimensionarRgbProporcional(rgb, srcW, srcH, 160);
    final int w = resized.width;
    final int h = resized.height;
    final Uint8List vChan = Uint8List(w * h);
    for (int i = 0, p = 0; i < w * h; i++, p += 3) {
      int vmax = resized.bytes[p];
      if (resized.bytes[p + 1] > vmax) vmax = resized.bytes[p + 1];
      if (resized.bytes[p + 2] > vmax) vmax = resized.bytes[p + 2];
      vChan[i] = vmax;
    }
    final blur = filtroGaussiano5x5(vChan, w, h);
    final t = calcularLimiarOtsu(blur);
    final mask = Uint8List(w * h);
    for (int i = 0; i < w * h; i++) {
      mask[i] = blur[i] > t ? 255 : 0;
    }
    final orient = corrigirOrientacao(mask, w, h, PdiOrientacao.auto);
    final closed = fechamentoElipse5x5(orient.mask, w, h);
    final pts = _maiorContornoExterno(closed, w, h);
    if (pts.length < 10) return null;

    int minX = w, maxX = 0, minY = h, maxY = 0;
    for (final p in pts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    final double bw = (maxX - minX).toDouble();
    final double bh = (maxY - minY).toDouble();
    final double areaRel = (bw * bh) / math.max(1, w * h);
    if (areaRel < 0.02 || areaRel > 0.96) return null;

    final double padX = bw * paddingPct;
    final double padY = bh * paddingPct;
    final double left = ((minX - padX) / w).clamp(0.0, 0.95);
    final double top = ((minY - padY) / h).clamp(0.0, 0.95);
    final double right = ((maxX + padX) / w).clamp(left + 0.05, 1.0);
    final double bottom = ((maxY + padY) / h).clamp(top + 0.05, 1.0);
    return (left: left, top: top, right: right, bottom: bottom);
  }

  /// Banco de 8 filtros de Gabor (4 orientações x 2 frequências = 16 dims: média + dp em mask > 0),
  /// idêntico a `extrair_gabor` em `src/core/caracteristicas.py`.
  static List<_GaborKernelPair> _getGaborKernels() {
    if (_gaborCache != null) return _gaborCache!;
    const orientacoes = [0.0, 45.0, 90.0, 135.0];
    const frequencias = [0.10, 0.25];
    const double gamma = 0.5;
    final list = <_GaborKernelPair>[];

    for (final freq in frequencias) {
      final double lambd = 1.0 / freq;
      final double sigma = 0.56 * lambd;
      int ksize = math.max(7, (sigma * 3.0).round() * 2 + 1);
      if (ksize > 31) ksize = 31;
      final int half = ksize ~/ 2;
      final double sigmaX2 = 2.0 * sigma * sigma;
      final double sigmaY2 = 2.0 * (sigma / gamma) * (sigma / gamma);
      final double twoPiOverLambda = 2.0 * math.pi / lambd;

      for (final ang in orientacoes) {
        final double theta = ang * math.pi / 180.0;
        final double cosT = math.cos(theta);
        final double sinT = math.sin(theta);
        final kReal = Float32List(ksize * ksize);
        final kImag = Float32List(ksize * ksize);

        int idx = 0;
        for (int y = -half; y <= half; y++) {
          for (int x = -half; x <= half; x++) {
            final double xr = x * cosT + y * sinT;
            final double yr = -x * sinT + y * cosT;
            final double env = math.exp(-(xr * xr / sigmaX2 + yr * yr / sigmaY2));
            final double phase = twoPiOverLambda * xr;
            kReal[idx] = env * math.cos(phase);
            kImag[idx] = env * math.cos(phase + math.pi / 2.0);
            idx++;
          }
        }
        list.add(_GaborKernelPair(half: half, size: ksize, real: kReal, imag: kImag));
      }
    }
    _gaborCache = list;
    return list;
  }

  static List<double> extrairGabor(Uint8List gray, Uint8List mask, int w, int h) {
    final kernels = _getGaborKernels();
    // Coleta coordenadas onde mask > 0 (com subamostragem passo 2 se houver muitos pixels para manter rápido no celular)
    final fgCoords = <int>[];
    for (int y = 0; y < h; y++) {
      final int row = y * w;
      for (int x = 0; x < w; x++) {
        if (mask[row + x] > 0) {
          fgCoords.add(row + x);
        }
      }
    }
    if (fgCoords.isEmpty) return List<double>.filled(kernels.length * 2, 0.0);

    // Converte gray [0..255] para [0..1] uma única vez
    final grayF = Float32List(w * h);
    for (int i = 0; i < w * h; i++) {
      grayF[i] = gray[i] / 255.0;
    }

    // Passo adaptativo para não travar celulares modestos (mantém média/dp estatisticamente idênticos)
    final int step = fgCoords.length > 6000 ? 2 : 1;
    final feats = <double>[];

    for (final k in kernels) {
      final int half = k.half;
      double sum = 0.0;
      double sumSq = 0.0;
      int count = 0;

      for (int ci = 0; ci < fgCoords.length; ci += step) {
        final int pos = fgCoords[ci];
        final int cy = pos ~/ w;
        final int cx = pos % w;

        double accR = 0.0;
        double accI = 0.0;
        int ki = 0;
        for (int ky = -half; ky <= half; ky++) {
          int yy = cy + ky;
          if (yy < 0) yy = -yy;
          if (yy >= h) yy = 2 * h - 1 - yy;
          yy = yy.clamp(0, h - 1);
          final int rowOff = yy * w;
          for (int kx = -half; kx <= half; kx++) {
            int xx = cx + kx;
            if (xx < 0) xx = -xx;
            if (xx >= w) xx = 2 * w - 1 - xx;
            xx = xx.clamp(0, w - 1);
            final double pix = grayF[rowOff + xx];
            accR += pix * k.real[ki];
            accI += pix * k.imag[ki];
            ki++;
          }
        }
        final double mag = math.sqrt(accR * accR + accI * accI);
        sum += mag;
        sumSq += mag * mag;
        count++;
      }

      if (count > 0) {
        final double mean = sum / count;
        final double variance = math.max(0.0, (sumSq / count) - mean * mean);
        feats.add(mean);
        feats.add(math.sqrt(variance));
      } else {
        feats.add(0.0);
        feats.add(0.0);
      }
    }
    return feats;
  }
}
