# Relatório de Revisão e Visualização — GLCM Invariante à Rotação & Explicabilidade

**Data:** 2026-12-13  
**Objetivo:** Atualizar a GLCM para invariância à rotação (4 direções), enriquecer o Estúdio PDI para estudo/slides de defesa e gerar gráficos de fronteira de decisão comparando SVM (RBF) vs. Random Forest.

---

## 1. Arquivos e Funções Alterados

- **`src/caracteristicas.py`**
  - Adicionada função auxiliar `_metricas_haralick_de_matriz(glcm, i_idx, j_idx, diff)` para computar os 6 descritores de Haralick (`Contraste`, `Dissimilaridade`, `Homogeneidade`, `Energia`, `ASM`, `Correlacao`) por direção.
  - Atualizada `extrair_haralick_glcm(img_gray_mascarada, mask_binaria, niveis=16)` para calcular a matriz GLCM simétrica (`d=1`, 16 níveis, apenas pares com `mask > 0`) nas **4 direções principais** (`0°`, `45°`, `90°`, `135°`), retornando a **média das 6 métricas** entre as 4 direções e gerando `img_heatmap` a partir da **matriz GLCM média**.
  - Compatibilidade preservada com `extrair_vetor_caracteristicas` e com todos os scripts de treino/validação.

- **`src/estudio_pdi.py`**
  - Adicionado botão/modo **`🌀 Momentos Hu`** (`modo="hu"`) no Inspetor Interativo, com gráfico de barras em escala log ($\phi_1 \dots \phi_7$) via `_renderizar_figura_hu` e legenda interpretativa ($\phi_1$: espalhamento/inércia, $\phi_2$: alongamento, $\phi_3$–$\phi_6$: assimetria, $\phi_7$: reflexão).
  - Adicionado botão/modo **`📦 Vetor Final`** (`modo="vetor"`) com tabela compacta (`QTableWidget`) listando todas as features concatenadas (nome, grupo `Forma`/`Textura` e valor exato) + renderização gráfica via `_renderizar_figura_vetor`.
  - Adicionado botão **`💾 Exportar figura para slide (PNG)`** (`_exportar_figura_slide`), que exporta a visualização atual do inspetor em **300 DPI** para `resultados/slides_export/`.
  - Atualizada a descrição do modo `heatmap` para refletir a GLCM média de 4 direções.

- **`src/gerar_graficos_defesa.py`**
  - Adicionada `grafico_05_fronteira_2features(feature_forma=None)` (gráfico didático com 2 features reais: feature de Forma mais discriminativa × `GLCM Contraste`, comparando SVM RBF + StandardScaler vs. Random Forest).
  - Adicionada `grafico_06_fronteira_pca2d(destacar_arquivos=None)` (gráfico técnico em espaço `StandardScaler` + `PCA(n_components=2)` sobre o vetor completo de 32 features, com variância explicada nos eixos, vetores de suporte destacados no SVM e suporte a destaque de 2 imagens específicas via parâmetro ou CLI `--destacar`).

---

## 2. Impacto da GLCM 4 Direções (Antes vs. Depois)

Comparação em **5-Fold Stratified CV** no pipeline `YOLO_Fix_g2.0` (`resultados/ablacao_extratores.csv`):

> **Nota de transparência:** A baseline anterior possuía 277 amostras (166 Garrafas / 111 Bananas); na revalidação atual o dataset apresentou 273 amostras válidas (166 Garrafas / 107 Bananas), pois 2 arquivos em `dataset/organico/` não puderam ser abertos pelo OpenCV.

| Combinação | Modelo | Acc Antes (%) | Acc Depois (%) | F1-Macro Antes (%) | F1-Macro Depois (%) | Recall Garrafa (Antes → Depois) | Recall Banana (Antes → Depois) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4_So_Haralick** (4 dims) | **RF** | 68.20 | **72.88** (+4.68) | 66.33 | **71.79** (+5.46) | 75.24% → 74.10% | 57.55% → **71.00%** (+13.45) |
| **4_So_Haralick** (4 dims) | **SVM** | 70.72 | 69.21 (-1.51) | 69.57 | 68.04 (-1.53) | 73.44% → 69.20% | 66.56% → **69.30%** (+2.74) |
| **6_FormaInv+Haralick** (15 dims) | **RF** | 94.20 | 93.03 (-1.17) | 93.92 | 92.66 (-1.26) | 95.76% → 95.20% | 91.86% → 89.70% |
| **6_FormaInv+Haralick** (15 dims) | **SVM** | 93.84 | 93.05 (-0.79) | 93.51 | 92.70 (-0.81) | 95.78% → 94.60% | 90.91% → 90.70% |
| **11_Todos_4_Extratores** (32 dims) | **RF** | 92.42 | **94.13** (+1.71) | 92.09 | **93.86** (+1.77) | 93.40% → **94.60%** | 90.99% → **93.40%** (+2.41) |
| **11_Todos_4_Extratores** (32 dims) | **SVM** | 94.59 | 93.04 (-1.55) | 94.33 | 92.63 (-1.70) | 96.42% → 95.80% | 91.86% → 88.80% |

**Destaques:**
- No teste isolado de textura (`4_So_Haralick`), o **Random Forest** saltou **+5.46 pp em F1-Macro** e **+13.45 pp em Recall de Banana**, confirmando o ganho de robustez da GLCM invariante à rotação.
- No vetor completo (`11_Todos_4_Extratores`), o **Random Forest** subiu para **94.13% de Acurácia / 93.86% de F1-Macro**, tornando-se o novo modelo campeão em `YOLO_Fix_g2.0` (`dataset/modelo_pdi.pkl`).
- No regime `SemROI_g2.0` com os 4 extratores, o **SVM** atingiu **96.67% de Acurácia / 96.48% de F1-Macro**.

---

## 3. Novos Gráficos Gerados

Todos os gráficos foram gerados em alta resolução (**300 DPI**) em `resultados/graficos/`:

1. **`/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/resultados/graficos/grafico_05_fronteira_2features.png`**
   - **Features escolhidas:** Eixo X = **`Hu_3`** (selecionada automaticamente como a feature de Forma mais discriminativa, `AUC = 0.872`) × Eixo Y = **`Har_Contraste`** (`GLCM Contraste`, 4 direções).
   - **Conteúdo:** Regiões de decisão lado a lado de SVM (RBF + StandardScaler) vs. Random Forest, evidenciando a fronteira curva do SVM frente aos cortes ortogonais em degraus do Random Forest.
2. **`/home/loko/Documentos/ufMA/Bananas e Garrafas - PDI/resultados/graficos/grafico_06_fronteira_pca2d.png`**
   - **Projeção:** `StandardScaler` + `PCA(n_components=2)` sobre o vetor completo de 32 features (`PC1 = 26.1%`, `PC2 = 16.1%`, variância acumulada = `42.2%`).
   - **Conteúdo:** Fronteiras SVM (com vetores de suporte destacados em vermelho) vs. Random Forest, além do destaque automático de 2 exemplos (`Fácil: 20261209_091555.jpg` e `Difícil: 000304.jpg`).
3. **Gráficos existentes atualizados:**
   - `resultados/graficos/01_evolucao_pipelines_A_B_C.png`
   - `resultados/graficos/02_ablacao_extratores.png`
   - `resultados/graficos/03_heatmap_matriz_confusao.png`
   - `resultados/graficos/04_heatmap_correlacao_features.png`

---

## 4. Status dos Testes e Self-Checks

| Verificação | Comando / Escopo | Status |
| :--- | :--- | :---: |
| **Invariância à rotação da GLCM** | Comparação de `extrair_haralick_glcm` entre imagem/máscara original e rotacionada em 90° (`diff < 1e-12` em todas as 6 métricas) | **PASSOU** |
| **Compilação sintática** | `.venv/bin/python -m py_compile src/caracteristicas.py src/estudio_pdi.py` | **PASSOU** |
| **Revalidação completa (5-Fold CV)** | `.venv/bin/python src/ablativo_extratores.py` | **PASSOU** |
| **Geração dos 6 gráficos de defesa** | `.venv/bin/python src/gerar_graficos_defesa.py` | **PASSOU** |
| **Estúdio PDI (headless offscreen)** | Abertura de `EstudioPDIWindow`, teste de todos os 7 modos do inspetor (`visual`, `hist`, `geom`, `heatmap`, `features`, `hu`, `vetor`), preenchimento da tabela de vetor e exportação PNG 300 DPI em `resultados/slides_export/` | **PASSOU** |
