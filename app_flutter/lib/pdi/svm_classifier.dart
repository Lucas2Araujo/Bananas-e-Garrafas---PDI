import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

class SvmPrediction {
  final int classId; // 0 = GARRAFA, 1 = BANANA
  final String label;
  final double probGarrafa;
  final double probBanana;
  final double confidence;

  const SvmPrediction({
    required this.classId,
    required this.label,
    required this.probGarrafa,
    required this.probBanana,
    required this.confidence,
  });
}

class _CalibratedFold {
  final double gamma;
  final double intercept;
  final Float64List dualCoef;
  final Float64List supportVectorsFlat;
  final int nSv;
  final int nFeat;
  final double sigmoidA;
  final double sigmoidB;

  _CalibratedFold({
    required this.gamma,
    required this.intercept,
    required this.dualCoef,
    required this.supportVectorsFlat,
    required this.nSv,
    required this.nFeat,
    required this.sigmoidA,
    required this.sigmoidB,
  });

  /// Calcula P(y=1 | x_scaled) exatamente como CalibratedClassifierCV(_SigmoidCalibration).
  double predictProbPositive(Float64List xScaled) {
    double decision = intercept;
    int offset = 0;
    for (int i = 0; i < nSv; i++) {
      double sqDist = 0.0;
      for (int j = 0; j < nFeat; j++) {
        final double d = supportVectorsFlat[offset + j] - xScaled[j];
        sqDist += d * d;
      }
      decision += dualCoef[i] * math.exp(-gamma * sqDist);
      offset += nFeat;
    }
    // _SigmoidCalibration.predict: 1 / (1 + exp(a * f + b))
    final double z = sigmoidA * decision + sigmoidB;
    if (z >= 0) {
      final double ez = math.exp(-z);
      return ez / (1.0 + ez);
    } else {
      return 1.0 / (1.0 + math.exp(z));
    }
  }
}

/// Inferidor Dart puro para Pipeline(StandardScaler + CalibratedClassifierCV(SVC RBF)).
class SvmClassifier {
  final String titulo;
  final Float64List mean;
  final Float64List scale;
  final List<_CalibratedFold> _folds;
  final int nFeatures;

  SvmClassifier._({
    required this.titulo,
    required this.mean,
    required this.scale,
    required List<_CalibratedFold> folds,
    required this.nFeatures,
  }) : _folds = folds;

  factory SvmClassifier.fromJsonString(String jsonStr) {
    final Map<String, dynamic> data = jsonDecode(jsonStr) as Map<String, dynamic>;
    final scalerMap = data['scaler'] as Map<String, dynamic>;
    final meanList = (scalerMap['mean'] as List).cast<num>();
    final scaleList = (scalerMap['scale'] as List).cast<num>();
    final int nFeat = meanList.length;

    final mean = Float64List(nFeat);
    final scale = Float64List(nFeat);
    for (int i = 0; i < nFeat; i++) {
      mean[i] = meanList[i].toDouble();
      scale[i] = scaleList[i].toDouble();
    }

    final foldsJson = (data['folds'] as List).cast<Map<String, dynamic>>();
    final folds = <_CalibratedFold>[];
    for (final f in foldsJson) {
      final dualList = (f['dual_coef'] as List).cast<num>();
      final svRows = (f['support_vectors'] as List);
      final int nSv = svRows.length;
      final dualCoef = Float64List(nSv);
      final svFlat = Float64List(nSv * nFeat);
      for (int i = 0; i < nSv; i++) {
        dualCoef[i] = dualList[i].toDouble();
        final row = (svRows[i] as List).cast<num>();
        final int base = i * nFeat;
        for (int j = 0; j < nFeat; j++) {
          svFlat[base + j] = row[j].toDouble();
        }
      }
      folds.add(
        _CalibratedFold(
          gamma: (f['gamma'] as num).toDouble(),
          intercept: (f['intercept'] as num).toDouble(),
          dualCoef: dualCoef,
          supportVectorsFlat: svFlat,
          nSv: nSv,
          nFeat: nFeat,
          sigmoidA: (f['sigmoid_a'] as num).toDouble(),
          sigmoidB: (f['sigmoid_b'] as num).toDouble(),
        ),
      );
    }

    return SvmClassifier._(
      titulo: (data['titulo'] as String?) ?? 'SVM RBF',
      mean: mean,
      scale: scale,
      folds: folds,
      nFeatures: nFeat,
    );
  }

  SvmPrediction predict(List<double> features) {
    if (features.length != nFeatures) {
      throw ArgumentError('Esperado $nFeatures features, recebido ${features.length}');
    }
    final xScaled = Float64List(nFeatures);
    for (int i = 0; i < nFeatures; i++) {
      final double s = scale[i];
      xScaled[i] = s == 0.0 ? 0.0 : (features[i] - mean[i]) / s;
    }

    double sumProb1 = 0.0;
    for (final fold in _folds) {
      sumProb1 += fold.predictProbPositive(xScaled);
    }
    final double probBanana = (sumProb1 / _folds.length).clamp(0.0, 1.0);
    final double probGarrafa = (1.0 - probBanana).clamp(0.0, 1.0);
    final int classId = probBanana >= 0.5 ? 1 : 0;
    final String label = classId == 1 ? 'BANANA' : 'GARRAFA';
    final double confidence = classId == 1 ? probBanana : probGarrafa;

    return SvmPrediction(
      classId: classId,
      label: label,
      probGarrafa: probGarrafa,
      probBanana: probBanana,
      confidence: confidence,
    );
  }
}
