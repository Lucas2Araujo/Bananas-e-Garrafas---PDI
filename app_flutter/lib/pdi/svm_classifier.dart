import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

class PcaPoint {
  final double x;
  final double y;
  final int label; // 0 = GARRAFA, 1 = BANANA

  const PcaPoint({required this.x, required this.y, required this.label});
}

class FeatureBarItem {
  final String label;
  final double currentZ;
  final double garrafaMeanZ;
  final double bananaMeanZ;

  const FeatureBarItem({
    required this.label,
    required this.currentZ,
    required this.garrafaMeanZ,
    required this.bananaMeanZ,
  });
}

class ModelVizData {
  final Float64List pcaMean;
  final Float64List pcaComp0;
  final Float64List pcaComp1;
  final List<double> explainedVariance;
  final List<PcaPoint> points;
  final Float64List class0Mean;
  final Float64List class1Mean;
  final List<int> topIndices;
  final List<String> topLabels;

  const ModelVizData({
    required this.pcaMean,
    required this.pcaComp0,
    required this.pcaComp1,
    required this.explainedVariance,
    required this.points,
    required this.class0Mean,
    required this.class1Mean,
    required this.topIndices,
    required this.topLabels,
  });

  ({double x, double y}) project(Float64List xScaled) {
    double px = 0.0;
    double py = 0.0;
    for (int i = 0; i < xScaled.length; i++) {
      final double d = xScaled[i] - pcaMean[i];
      px += d * pcaComp0[i];
      py += d * pcaComp1[i];
    }
    return (x: px, y: py);
  }

  List<FeatureBarItem> topFeatureBars(Float64List xScaled) {
    final items = <FeatureBarItem>[];
    for (int k = 0; k < topIndices.length; k++) {
      final int idx = topIndices[k];
      items.add(
        FeatureBarItem(
          label: topLabels[k],
          currentZ: xScaled[idx],
          garrafaMeanZ: class0Mean[idx],
          bananaMeanZ: class1Mean[idx],
        ),
      );
    }
    return items;
  }
}

class ModelPipelineDefaults {
  final int resizeMaxLado;
  final int morfKsize;
  final double gamma;
  final bool regionFilling;

  const ModelPipelineDefaults({
    this.resizeMaxLado = 256,
    this.morfKsize = 5,
    this.gamma = 2.0,
    this.regionFilling = true,
  });
}

class SvmPrediction {
  final int classId; // 0 = GARRAFA, 1 = BANANA
  final String label;
  final double probGarrafa;
  final double probBanana;
  final double confidence;
  final double? pcaX;
  final double? pcaY;
  final List<FeatureBarItem> topBars;

  const SvmPrediction({
    required this.classId,
    required this.label,
    required this.probGarrafa,
    required this.probBanana,
    required this.confidence,
    this.pcaX,
    this.pcaY,
    this.topBars = const [],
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
    final double z = sigmoidA * decision + sigmoidB;
    if (z >= 0) {
      final double ez = math.exp(-z);
      return ez / (1.0 + ez);
    } else {
      return 1.0 / (1.0 + math.exp(z));
    }
  }
}

/// Inferidor Dart puro para Pipeline(StandardScaler / ColumnTransformer + CalibratedClassifierCV(SVC RBF))
/// com suporte a `feature_indices`, `pipeline_cfg` dinâmico e projeção PCA 2D.
class SvmClassifier {
  final String chave;
  final String titulo;
  final String labelCurto;
  final List<String> extratores;
  final List<int>? featureIndices;
  final ModelPipelineDefaults pipelineDefaults;
  final double accMean;
  final double f1Mean;
  final Float64List mean;
  final Float64List scale;
  final List<_CalibratedFold> _folds;
  final int nFeatures;
  final ModelVizData? viz;

  SvmClassifier._({
    required this.chave,
    required this.titulo,
    required this.labelCurto,
    required this.extratores,
    required this.featureIndices,
    required this.pipelineDefaults,
    required this.accMean,
    required this.f1Mean,
    required this.mean,
    required this.scale,
    required List<_CalibratedFold> folds,
    required this.nFeatures,
    required this.viz,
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

    ModelVizData? viz;
    final vizJson = data['viz'] as Map<String, dynamic>?;
    if (vizJson != null) {
      final pcaMeanRaw = (vizJson['pca_mean'] as List).cast<num>();
      final pcaComps = (vizJson['pca_components'] as List);
      final c0 = (pcaComps[0] as List).cast<num>();
      final c1 = (pcaComps[1] as List).cast<num>();
      final m0 = (vizJson['class0_mean'] as List).cast<num>();
      final m1 = (vizJson['class1_mean'] as List).cast<num>();
      final ptsRaw = (vizJson['points'] as List);

      viz = ModelVizData(
        pcaMean: Float64List.fromList(pcaMeanRaw.map((e) => e.toDouble()).toList()),
        pcaComp0: Float64List.fromList(c0.map((e) => e.toDouble()).toList()),
        pcaComp1: Float64List.fromList(c1.map((e) => e.toDouble()).toList()),
        explainedVariance:
            ((vizJson['explained_variance'] as List?) ?? const [0.0, 0.0])
                .cast<num>()
                .map((e) => e.toDouble())
                .toList(),
        points: ptsRaw
            .map((p) {
              final row = (p as List).cast<num>();
              return PcaPoint(
                x: row[0].toDouble(),
                y: row[1].toDouble(),
                label: row[2].toInt(),
              );
            })
            .toList(),
        class0Mean: Float64List.fromList(m0.map((e) => e.toDouble()).toList()),
        class1Mean: Float64List.fromList(m1.map((e) => e.toDouble()).toList()),
        topIndices: (vizJson['top_indices'] as List).cast<num>().map((e) => e.toInt()).toList(),
        topLabels: (vizJson['top_labels'] as List).cast<String>(),
      );
    }

    final extr = ((data['extratores'] as List?) ??
            const ['chain_inv', 'compacidade', 'solidez', 'aspect_ratio', 'hu', 'haralick'])
        .cast<String>();

    final rawIdx = data['feature_indices'] as List?;
    final List<int>? featIndices =
        rawIdx != null ? rawIdx.cast<num>().map((e) => e.toInt()).toList() : null;

    final pCfg = (data['pipeline_cfg'] as Map<String, dynamic>?) ??
        (data['cfg'] as Map<String, dynamic>?) ??
        const {};
    final defaults = ModelPipelineDefaults(
      resizeMaxLado: (pCfg['resize_max_lado'] as num?)?.toInt() ?? 256,
      morfKsize: (pCfg['morf_ksize'] as num?)?.toInt() ?? 5,
      gamma: (pCfg['gamma'] as num?)?.toDouble() ?? 2.0,
      regionFilling: (pCfg['region_filling'] as bool?) ?? true,
    );

    final metricas = data['metricas_treino'] as Map<String, dynamic>?;

    return SvmClassifier._(
      chave: (data['chave'] as String?) ?? 'classico_glcm_hu_svm',
      titulo: (data['titulo'] as String?) ?? 'SVM RBF',
      labelCurto: (data['label_curto'] as String?) ?? (data['chave'] as String? ?? 'SVM'),
      extratores: extr,
      featureIndices: featIndices,
      pipelineDefaults: defaults,
      accMean: (metricas?['acc_mean'] as num?)?.toDouble() ?? 0.0,
      f1Mean: (metricas?['f1_mean'] as num?)?.toDouble() ?? 0.0,
      mean: mean,
      scale: scale,
      folds: folds,
      nFeatures: nFeat,
      viz: viz,
    );
  }

  /// Aceita o vetor bruto dos extratores e aplica automaticamente `featureIndices` (se definido).
  SvmPrediction predict(List<double> rawFeatures, {bool includeViz = false}) {
    final List<double> features;
    if (featureIndices != null && rawFeatures.length != nFeatures) {
      features = [for (final idx in featureIndices!) rawFeatures[idx]];
    } else {
      features = rawFeatures;
    }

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

    double? px;
    double? py;
    List<FeatureBarItem> bars = const [];
    if (includeViz && viz != null) {
      final proj = viz!.project(xScaled);
      px = proj.x;
      py = proj.y;
      bars = viz!.topFeatureBars(xScaled);
    }

    return SvmPrediction(
      classId: classId,
      label: label,
      probGarrafa: probGarrafa,
      probBanana: probBanana,
      confidence: confidence,
      pcaX: px,
      pcaY: py,
      topBars: bars,
    );
  }
}
