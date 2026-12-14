import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../pdi/svm_classifier.dart';

/// Gráfico visual do espaço de características (PCA 2D + barras das top features)
/// desenhado em CustomPainter puro para mostrar onde a imagem atual se encaixa no modelo.
class FeatureSpacePlot extends StatelessWidget {
  final ModelVizData viz;
  final SvmPrediction prediction;

  const FeatureSpacePlot({
    super.key,
    required this.viz,
    required this.prediction,
  });

  @override
  Widget build(BuildContext context) {
    final double var0 = viz.explainedVariance.isNotEmpty ? viz.explainedVariance[0] * 100 : 0;
    final double var1 = viz.explainedVariance.length > 1 ? viz.explainedVariance[1] * 100 : 0;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // Legenda
        const Wrap(
          spacing: 14,
          runSpacing: 6,
          children: [
            _LegendDot(color: Color(0xFFFACC15), label: 'Bananas (treino)'),
            _LegendDot(color: Color(0xFF38BDF8), label: 'Garrafas (treino)'),
            _LegendDot(color: Color(0xFF22C55E), label: 'Imagem atual', isRing: true),
          ],
        ),
        const SizedBox(height: 10),

        // Scatter 2D PCA
        Container(
          height: 210,
          width: double.infinity,
          decoration: BoxDecoration(
            color: const Color(0xFF09090B),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(color: const Color(0xFF27272A)),
          ),
          padding: const EdgeInsets.all(8),
          child: CustomPaint(
            painter: _PcaScatterPainter(
              points: viz.points,
              currentX: prediction.pcaX,
              currentY: prediction.pcaY,
              isBanana: prediction.classId == 1,
              xLabel: 'PC1 (${var0.toStringAsFixed(0)}%)',
              yLabel: 'PC2 (${var1.toStringAsFixed(0)}%)',
            ),
          ),
        ),
        const SizedBox(height: 14),

        // Barras das Top Features (z-score)
        if (prediction.topBars.isNotEmpty) ...[
          const Text(
            'Top Features Discriminativas (escala padronizada z-score)',
            style: TextStyle(
              fontSize: 12,
              fontWeight: FontWeight.w700,
              color: Color(0xFFD4D4D8),
            ),
          ),
          const SizedBox(height: 8),
          ...prediction.topBars.map((bar) => _FeatureZBar(item: bar)),
        ],
      ],
    );
  }
}

class _LegendDot extends StatelessWidget {
  final Color color;
  final String label;
  final bool isRing;

  const _LegendDot({
    required this.color,
    required this.label,
    this.isRing = false,
  });

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 10,
          height: 10,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: isRing ? Colors.transparent : color,
            border: isRing ? Border.all(color: color, width: 2.5) : null,
          ),
        ),
        const SizedBox(width: 5),
        Text(
          label,
          style: const TextStyle(fontSize: 11, color: Color(0xFFA1A1AA)),
        ),
      ],
    );
  }
}

class _PcaScatterPainter extends CustomPainter {
  final List<PcaPoint> points;
  final double? currentX;
  final double? currentY;
  final bool isBanana;
  final String xLabel;
  final String yLabel;

  _PcaScatterPainter({
    required this.points,
    required this.currentX,
    required this.currentY,
    required this.isBanana,
    required this.xLabel,
    required this.yLabel,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (points.isEmpty) return;

    const double padL = 26;
    const double padR = 12;
    const double padT = 10;
    const double padB = 22;
    final double plotW = math.max(10, size.width - padL - padR);
    final double plotH = math.max(10, size.height - padT - padB);

    double minX = double.infinity, maxX = -double.infinity;
    double minY = double.infinity, maxY = -double.infinity;
    for (final p in points) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    // Inclui margem de 12% para visualização limpa
    final double spanX = math.max(1e-3, maxX - minX);
    final double spanY = math.max(1e-3, maxY - minY);
    minX -= spanX * 0.12;
    maxX += spanX * 0.12;
    minY -= spanY * 0.12;
    maxY += spanY * 0.12;

    double toSx(double x) =>
        padL + ((x.clamp(minX, maxX) - minX) / (maxX - minX)) * plotW;
    double toSy(double y) =>
        padT + (1.0 - (y.clamp(minY, maxY) - minY) / (maxY - minY)) * plotH;

    // Grade sutil
    final gridPaint = Paint()
      ..color = const Color(0xFF1F1F24)
      ..strokeWidth = 1;
    for (int i = 0; i <= 4; i++) {
      final gx = padL + plotW * (i / 4.0);
      final gy = padT + plotH * (i / 4.0);
      canvas.drawLine(Offset(gx, padT), Offset(gx, padT + plotH), gridPaint);
      canvas.drawLine(Offset(padL, gy), Offset(padL + plotW, gy), gridPaint);
    }

    // Eixos centrais (0, 0)
    final axisPaint = Paint()
      ..color = const Color(0xFF3F3F46)
      ..strokeWidth = 1.2;
    if (0 >= minX && 0 <= maxX) {
      final zx = toSx(0);
      canvas.drawLine(Offset(zx, padT), Offset(zx, padT + plotH), axisPaint);
    }
    if (0 >= minY && 0 <= maxY) {
      final zy = toSy(0);
      canvas.drawLine(Offset(padL, zy), Offset(padL + plotW, zy), axisPaint);
    }

    // Pontos do treino
    final paintBanana = Paint()..color = const Color(0xB8FACC15);
    final paintGarrafa = Paint()..color = const Color(0xB838BDF8);
    for (final p in points) {
      canvas.drawCircle(
        Offset(toSx(p.x), toSy(p.y)),
        3.4,
        p.label == 1 ? paintBanana : paintGarrafa,
      );
    }

    // Ponto da imagem atual
    if (currentX != null && currentY != null) {
      final cx = toSx(currentX!);
      final cy = toSy(currentY!);
      final accent = isBanana ? const Color(0xFFFACC15) : const Color(0xFF38BDF8);

      // Halo translúcido
      canvas.drawCircle(
        Offset(cx, cy),
        14,
        Paint()..color = const Color(0x3322C55E),
      );
      // Mira (crosshair)
      final crossPaint = Paint()
        ..color = Colors.white
        ..strokeWidth = 1.6;
      canvas.drawLine(Offset(cx - 10, cy), Offset(cx + 10, cy), crossPaint);
      canvas.drawLine(Offset(cx, cy - 10), Offset(cx, cy + 10), crossPaint);
      // Anel verde + centro da classe
      canvas.drawCircle(
        Offset(cx, cy),
        7,
        Paint()
          ..color = const Color(0xFF22C55E)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.6,
      );
      canvas.drawCircle(Offset(cx, cy), 4, Paint()..color = accent);
    }

    // Rótulos dos eixos
    final xTp = TextPainter(
      text: TextSpan(
        text: xLabel,
        style: const TextStyle(color: Color(0xFF71717A), fontSize: 10),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    xTp.paint(canvas, Offset(padL + (plotW - xTp.width) / 2, size.height - 15));

    final yTp = TextPainter(
      text: TextSpan(
        text: yLabel,
        style: const TextStyle(color: Color(0xFF71717A), fontSize: 10),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    yTp.paint(canvas, const Offset(2, 2));
  }

  @override
  bool shouldRepaint(covariant _PcaScatterPainter oldDelegate) =>
      oldDelegate.currentX != currentX ||
      oldDelegate.currentY != currentY ||
      oldDelegate.points != points;
}

class _FeatureZBar extends StatelessWidget {
  final FeatureBarItem item;

  const _FeatureZBar({required this.item});

  @override
  Widget build(BuildContext context) {
    // Mapeia z-score [-2.5 .. +2.5] para [0.0 .. 1.0]
    double norm(double z) => ((z.clamp(-2.5, 2.5) + 2.5) / 5.0);

    return Padding(
      padding: const EdgeInsets.only(bottom: 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                item.label,
                style: const TextStyle(fontSize: 11, color: Color(0xFFE4E4E7)),
              ),
              Text(
                'z = ${item.currentZ.toStringAsFixed(2)}',
                style: const TextStyle(
                  fontSize: 10,
                  color: Color(0xFF22C55E),
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
          const SizedBox(height: 3),
          SizedBox(
            height: 14,
            width: double.infinity,
            child: LayoutBuilder(
              builder: (context, constraints) {
                final w = constraints.maxWidth;
                final double posG = norm(item.garrafaMeanZ) * w;
                final double posB = norm(item.bananaMeanZ) * w;
                final double posCur = norm(item.currentZ) * w;

                return Stack(
                  alignment: Alignment.centerLeft,
                  children: [
                    // Trilha base
                    Container(
                      height: 4,
                      width: w,
                      decoration: BoxDecoration(
                        color: const Color(0xFF27272A),
                        borderRadius: BorderRadius.circular(2),
                      ),
                    ),
                    // Marcador média Garrafa (ciano)
                    Positioned(
                      left: (posG - 3).clamp(0, w - 6),
                      child: Container(
                        width: 6,
                        height: 10,
                        decoration: BoxDecoration(
                          color: const Color(0xFF38BDF8),
                          borderRadius: BorderRadius.circular(2),
                        ),
                      ),
                    ),
                    // Marcador média Banana (amarelo)
                    Positioned(
                      left: (posB - 3).clamp(0, w - 6),
                      child: Container(
                        width: 6,
                        height: 10,
                        decoration: BoxDecoration(
                          color: const Color(0xFFFACC15),
                          borderRadius: BorderRadius.circular(2),
                        ),
                      ),
                    ),
                    // Marcador imagem atual (verde com borda branca)
                    Positioned(
                      left: (posCur - 6).clamp(0, w - 12),
                      child: Container(
                        width: 12,
                        height: 12,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: const Color(0xFF22C55E),
                          border: Border.all(color: Colors.white, width: 1.8),
                        ),
                      ),
                    ),
                  ],
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}
