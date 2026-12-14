# Contexto do Repositório (`repo_context.md`)

Este documento resume a arquitetura atual do projeto **Bananas e Garrafas - PDI**, organizado de forma modular e didática para inspeção de cada etapa do pipeline.

## 1. Visão Geral

- **Classes**: `reciclavel` (`0`, Garrafa PET) e `organico` (`1`, Banana).
- **Detector de ROI**: `yolo26n.pt` na raiz (prioriza classes COCO `39` *bottle* e `46` *banana*), com fallback clássico por saliência em espaço CIELAB (`_fallback_roi_pdi` em `src/segmentacao.py`).

## 2. Módulos Principais (`src/`)

- [processamento.py](src/processamento.py): Decomposição RGB/HSV e geração de histogramas RGB, HSV e por canal individual (com marcador de Otsu).
- [segmentacao.py](src/segmentacao.py):
  - `aplicar_segmentacao`: Otsu, Adaptativa Gaussiana e Watershed (*Distance Transform*).
  - `detectar_roi_yolo`, `detectar_roi_pdi`, `aplicar_grabcut`, `aplicar_correcao_gama`, `aplicar_morfologia`, `corrigir_orientacao_mascara`.
  - `executar_pipeline_unificado`: Motor de 6 etapas (Entrada → ROI → Canal + Gama + Pré-filtro → Segmentação + Auto-Bordas → Morfologia → Entrada do Classificador).
- [caracteristicas.py](src/caracteristicas.py):
  - `aplicar_bifurcacao`: Separa a entrada de **Forma** (máscara binária) da entrada de **Textura** (`bitwise_and` em escala de cinza).
  - Descritores: Momentos de Hu (`extrair_momentos_hu`), Código de Cadeia de Freeman (`extrair_codigo_cadeia`), LBP (`extrair_lbp`, `_lbp_uniforme_10bins`) e Haralick/GLCM (`extrair_haralick_glcm`).
  - `extrair_vetor_caracteristicas`: Concatena extratores selecionados (`chain`, `lbp`, `hu`, `haralick`).
- [gerar_dataset_features.py](src/gerar_dataset_features.py) e [treinar_rf.py](src/treinar_rf.py): Geração de `dataset/features_xy.npz` e treinamento de `RandomForestClassifier` (5-Fold `StratifiedKFold`) salvo em `dataset/modelo_rf.pkl`.
- [validar_segmentacao.py](src/validar_segmentacao.py) e [validacao_metricas.py](src/validacao_metricas.py): Métricas IoU/Dice, acurácia, F1-macro, matriz de confusão, importância de features e comparação entre experimentos (`gt_para_gt`, `gt_para_pipeline`, `grabcut_para_pipeline`).
- [main.py](src/main.py): Interface Tkinter em 6 abas (*Espaços RGB & HSV*, *Segmentação Clássica*, *YOLO ROI + Segmentação*, *Extração de Características*, *Classificação Random Forest* e *Validação & Explicabilidade* via [aba_validacao.py](src/aba_validacao.py)).
- [estudio_pdi.py](src/estudio_pdi.py): Interface PySide6 em 2 abas (*Estúdio Visual* e *Benchmark & Métricas do Dataset*).

## 3. Utilitários (`tools/`)

- [tinder_rotulador.py](tools/tinder_rotulador.py): Interface de triagem e rotulagem semiautomática de máscaras entre `dataset_staging/` e `dataset/`.
- [download_datasets.py](tools/download_datasets.py): Helper de raspagem e deduplicação via `icrawler` usado pelo rotulador.
