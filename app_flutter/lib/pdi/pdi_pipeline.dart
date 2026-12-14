import 'dart:math' as math;
import 'dart:typed_data';

class PdiResult {
  final Uint8List mask; // 0 ou 255, tamanho width * height
  final int width;
  final int height;
  final List<double> features; // 22 features na ordem exata do modelo
  final int otsuThreshold;
  final bool inverted;

  const PdiResult({
    required this.mask,
    required this.width,
    required this.height,
    required this.features,
    required this.otsuThreshold,
    required this.inverted,
  });
}

class _Pt {
  final int x;
  final int y;
  const _Pt(this.x, this.y);
}

/// Pipeline PDI clássico em Dart puro, fiel ao `classico_glcm_hu_svm.pkl`:
/// Resize (max_lado=256) -> Canal V -> Mediana 5x5 -> Gama 2.0 -> Otsu ->
/// Auto (Bordas) -> Fechamento Elipse 5x5 -> Region Filling -> 22 features.
class PdiPipeline {
  static const int defaultMaxLado = 256;
  static const double defaultGamma = 2.0;

  // Direções Freeman 8-vizinhos idênticas a `src/core/caracteristicas.py`
  static const Map<int, int> _freemanDirs = {
    // key = (dx + 1) * 3 + (dy + 1)
    7: 0, // (1, 0) E
    6: 1, // (1, -1) NE
    3: 2, // (0, -1) N
    0: 3, // (-1, -1) NW
    1: 4, // (-1, 0) W
    2: 5, // (-1, 1) SW
    5: 6, // (0, 1) S
    8: 7, // (1, 1) SE
  };

  /// Executa o pipeline completo a partir de uma ROI RGB (3 bytes/pixel).
  static PdiResult executar(
    Uint8List rgbBytes,
    int srcW,
    int srcH, {
    int maxLado = defaultMaxLado,
    double gamma = defaultGamma,
  }) {
    // 1. Resize proporcional (max_lado = 256)
    final resized = redimensionarRgbProporcional(rgbBytes, srcW, srcH, maxLado);
    final int w = resized.width;
    final int h = resized.height;
    final Uint8List rgb = resized.bytes;

    // 2. Canal V (max(R, G, B)) e Escala de Cinza (BT.601 como cv2.cvtColor BGR2GRAY)
    final Uint8List canalV = Uint8List(w * h);
    final Uint8List gray = Uint8List(w * h);
    for (int i = 0, p = 0; i < w * h; i++, p += 3) {
      final int r = rgb[p];
      final int g = rgb[p + 1];
      final int b = rgb[p + 2];
      int vmax = r > g ? r : g;
      if (b > vmax) vmax = b;
      canalV[i] = vmax;
      // OpenCV BGR2GRAY: 0.299*R + 0.587*G + 0.114*B
      gray[i] = ((77 * r + 150 * g + 29 * b + 128) >> 8).clamp(0, 255);
    }

    // 3. Pré-processamento: Mediana 5x5 -> Correção Gama (gamma = 2.0)
    final Uint8List aposMediana = filtroMediana5x5(canalV, w, h);
    final Uint8List aposGama = aplicarGama(aposMediana, gamma);

    // 4. Otsu + Auto (Bordas)
    final int limiar = calcularLimiarOtsu(aposGama);
    final Uint8List maskOtsu = Uint8List(w * h);
    for (int i = 0; i < w * h; i++) {
      maskOtsu[i] = aposGama[i] > limiar ? 255 : 0;
    }
    final orient = corrigirOrientacaoBordas(maskOtsu, w, h);

    // 5. Morfologia: Fechamento (elipse 5x5) + Region Filling
    final Uint8List maskFechada = fechamentoElipse5x5(orient.mask, w, h);
    final Uint8List maskFinal = regionFilling(maskFechada, w, h);

    // 6. Extração das 22 características na ordem exata do Python:
    //    chain_inv(8) + compacidade(1) + solidez(1) + aspect_ratio(1) + hu(7) + haralick(4)
    final forma = extrairFormaInvariante(maskFinal, w, h);
    final huLog = extrairMomentosHuLog(maskFinal, w, h);
    final haralick = extrairHaralickGlcm(gray, maskFinal, w, h, niveis: 16);

    final features = <double>[
      ...forma.histDiff,
      forma.compacidade,
      forma.solidez,
      forma.aspectRatio,
      ...huLog,
      haralick.contraste,
      haralick.homogeneidade,
      haralick.energia,
      haralick.correlacao,
    ];

    return PdiResult(
      mask: maskFinal,
      width: w,
      height: h,
      features: features,
      otsuThreshold: limiar,
      inverted: orient.inverted,
    );
  }

  /// Redimensionamento proporcional (área para redução, bilinear para ampliação).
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

  /// Filtro de mediana 5x5 com replicação de borda (como cv2.medianBlur(img, 5)).
  static Uint8List filtroMediana5x5(Uint8List img, int w, int h) {
    final out = Uint8List(w * h);
    final window = Uint8List(25);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        int idx = 0;
        for (int ky = -2; ky <= 2; ky++) {
          final int yy = (y + ky).clamp(0, h - 1);
          final int rowOff = yy * w;
          for (int kx = -2; kx <= 2; kx++) {
            final int xx = (x + kx).clamp(0, w - 1);
            window[idx++] = img[rowOff + xx];
          }
        }
        window.sort();
        out[y * w + x] = window[12];
      }
    }
    return out;
  }

  /// Correção Gama via LUT (idêntica a `aplicar_correcao_gama` no Python).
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

  /// Limiarização de Otsu (maximiza variância entre classes).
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

  /// Auto (Bordas): se >50% dos pixels das 4 bordas forem brancos, inverte.
  static ({Uint8List mask, bool inverted}) corrigirOrientacaoBordas(
    Uint8List mask,
    int w,
    int h,
  ) {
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
    final double pct = (brancos / math.max(total, 1)) * 100.0;
    if (pct > 50.0) {
      final inv = Uint8List(mask.length);
      for (int i = 0; i < mask.length; i++) {
        inv[i] = mask[i] > 0 ? 0 : 255;
      }
      return (mask: inv, inverted: true);
    }
    return (mask: mask, inverted: false);
  }

  /// Fechamento morfológico (Dilatação -> Erosão) com elemento estruturante elipse 5x5.
  static Uint8List fechamentoElipse5x5(Uint8List mask, int w, int h) {
    // Kernel elipse 5x5 do OpenCV (getStructuringElement(MORPH_ELLIPSE, (5,5)))
    const offsets = <List<int>>[
      [0, -2],
      [-2, -1], [-1, -1], [0, -1], [1, -1], [2, -1],
      [-2, 0], [-1, 0], [0, 0], [1, 0], [2, 0],
      [-2, 1], [-1, 1], [0, 1], [1, 1], [2, 1],
      [0, 2],
    ];

    // Dilatação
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

    // Erosão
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

  /// Extrai o maior componente conexo e traça seu contorno externo (Moore-Neighbor).
  static List<_Pt> _maiorContornoExterno(Uint8List mask, int w, int h) {
    // 1. Encontra o maior componente conexo (8-conectividade)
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

    // 2. Moore-Neighbor contour tracing no sentido horário
    // 8 vizinhos em sentido horário começando de W (-1, 0)
    const dx8 = [-1, -1, 0, 1, 1, 1, 0, -1];
    const dy8 = [0, -1, -1, -1, 0, 1, 1, 1];

    bool isFg(int x, int y) =>
        x >= 0 && x < w && y >= 0 && y < h && labels[y * w + x] == bestLabel;

    final contour = <_Pt>[_Pt(bestStartX, bestStartY)];
    int cx = bestStartX;
    int cy = bestStartY;
    int backDir = 0; // veio de W (pixel à esquerda é fundo)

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
          // Novo backtrack = direção de onde viemos (oposta a dir)
          backDir = (dir + 4) & 7;
          found = true;
          break;
        }
      }
      if (!found) break;
    }
    return contour;
  }

  /// Área de polígono pela fórmula de Shoelace (idêntica a cv2.contourArea).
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

  /// Perímetro de contorno fechado (idêntico a cv2.arcLength(pts, True)).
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

  /// Convex Hull (Andrew's monotone chain).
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

  /// Aspect Ratio do Minimum Area Bounding Rectangle (testando cada aresta do Convex Hull).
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

  /// Extrai ChainDiff (8 bins) + Compacidade + Solidez + AspectRatio.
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

  /// Calcula os 7 Momentos de Hu em escala logarítmica (-sign(h) * log10(|h|)).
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

  /// GLCM simétrica em 4 direções (0°, 45°, 90°, 135°), d=1, quantizada em 16 níveis.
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

    // 4 direções: (dx, dy) = (1, 0), (1, -1), (0, 1), (1, 1)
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
}
