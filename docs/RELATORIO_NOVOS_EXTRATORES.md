# Relatório de Confirmação — Novos Extratores Experimentais e Polimento de Gráficos

**Data:** 2026-12-13  
**Dataset avaliado:** 334 imagens rotuladas (`164 Garrafas / 49,1%`, `170 Bananas / 50,9%`, incluindo novas bananas maduras/escuras) | `IoU médio = 0,7514`  
**Protocolo:** Stratified 5-Fold Cross-Validation (`pipeline_para_pipeline`), Pipeline Campeão (`YOLO + Fallback PDI`, `GRAY`, Gaussiano `5×5` → Gama `1.5`, Otsu, Fechamento `5×5` + Region Filling, Resize `256 px`).

---

## 1. Funções Adicionadas em `src/caracteristicas.py`

Todos os 4 extratores foram integrados mantendo **100% de compatibilidade** com os extratores e modelos `.pkl` já existentes (`forma_inv` permanece com 11 dims e `haralick` com 4 dims):

| Chave em `extratores` | Função em `src/caracteristicas.py` | Grupo | Dimensões | Descrição Técnica |
|---|---|---|---:|---|
| `"excentricidade"` | `extrair_excentricidade(mask_binaria)` | Forma | **1** | Excentricidade $e = \sqrt{1 - (b/a)^2} \in [0, 1]$ obtida via `cv2.fitEllipse` no maior contorno externo (com fallback para momentos centrais quando há menos de 5 pontos). |
| `"fourier"` | `extrair_descritores_fourier(mask_binaria, n_descritores=12)` | Forma | **12** | Contorno externo como sinal complexo $z = x + jy$ → FFT → invariância à translação ($F_0 = 0$), rotação ($|F_k|$) e escala (divisão por $|F_1|$), retornando as 12 primeiras harmônicas não-triviais ($k = 2 \dots 13$). |
| `"hog"` | `extrair_hog(img_gray, resize_shape=(64, 64), ...)` | Forma | **324** | *Histogram of Oriented Gradients* (`skimage.feature.hog`) sobre a ROI em cinza redimensionada para `64×64`, `pixels_per_cell=(16, 16)`, `cells_per_block=(2, 2)`, `orientations=9`, `block_norm="L2-Hys"`. Também avaliado com **PCA de 16 componentes ajustado estritamente dentro do fold** via `ColumnTransformer`. |
| `"gabor"` | `extrair_gabor(img_gray, mask_binaria)` | Textura | **16** | Banco de **8 filtros de Gabor em quadratura** (4 orientações `0°, 45°, 90°, 135°` × 2 frequências `0,10` e `0,25`), extraindo média e desvio padrão da magnitude $\sqrt{R_0^2 + R_{\pi/2}^2}$ estritamente dentro de `mask > 0`. |

Os metadados de nomes e grupos também foram atualizados em `src/validacao_metricas.py` (`nomes_features` e `grupos_features`).

---

## 2. Tabela Comparativa — 5-Fold Stratified CV (SVM RBF vs. Random Forest)

Resultados gerados por `src/benchmark_novos_extratores.py` e salvos em `resultados/novos_extratores.csv` e `resultados/novos_extratores.json`:

| Combinação | Dims | SVM Acurácia (%) | SVM F1-Macro (%) | RF Acurácia (%) | RF F1-Macro (%) |
|---|---:|---:|---:|---:|---:|
| Ref: FormaInv + Haralick (Campeão Anterior) | 15 | 92,52 ± 2,10 | 92,50 ± 2,12 | 89,83 ± 3,02 | 89,80 ± 3,03 |
| Ref: 4 Clássicos (`forma_inv+haralick+hu+lbp_roi`) | 32 | 94,01 ± 1,64 | 94,00 ± 1,64 | 91,00 ± 2,74 | 90,96 ± 2,79 |
| Novo: Excentricidade | 1 | 62,27 ± 4,85 | 61,89 ± 4,78 | 64,10 ± 5,44 | 63,37 ± 5,54 |
| Novo: Fourier (12 harm.) | 12 | 68,57 ± 7,59 | 67,36 ± 8,39 | 79,03 ± 2,59 | 78,93 ± 2,60 |
| Novo: Gabor (4×2) | 16 | 84,15 ± 5,19 | 84,04 ± 5,24 | 83,25 ± 3,41 | 83,13 ± 3,45 |
| Novo: HOG 64×64 Bruto | 324 | 94,32 ± 4,46 | 94,31 ± 4,48 | 91,63 ± 4,48 | 91,62 ± 4,49 |
| Novo: HOG 64×64 + PCA16 | 16 | 94,03 ± 4,99 | 94,00 ± 5,02 | 89,83 ± 5,19 | 89,80 ± 5,21 |
| Campeão Ant. + Excentricidade | 16 | 92,82 ± 1,96 | 92,81 ± 1,96 | 90,43 ± 1,99 | 90,39 ± 1,99 |
| Campeão Ant. + Fourier | 27 | 94,31 ± 2,56 | 94,31 ± 2,56 | 92,51 ± 4,55 | 92,48 ± 4,57 |
| Campeão Ant. + Gabor | 31 | 93,72 ± 2,18 | 93,70 ± 2,20 | 91,92 ± 1,51 | 91,89 ± 1,52 |
| Campeão Ant. + HOG Bruto | 339 | 94,32 ± 4,36 | 94,31 ± 4,38 | 93,13 ± 4,28 | 93,11 ± 4,29 |
| **Campeão Ant. + HOG PCA16** | **31** | 95,22 ± 3,58 | 95,21 ± 3,58 | **94,62 ± 2,01** | **94,61 ± 2,01** |
| Campeão Ant. + Exc + Fourier + Gabor | 44 | 95,21 ± 1,73 | 95,21 ± 1,74 | 93,41 ± 3,63 | 93,39 ± 3,64 |
| 4 Clássicos + Exc + Fourier + Gabor | 61 | 95,21 ± 1,75 | 95,20 ± 1,76 | 93,71 ± 1,48 | 93,70 ± 1,48 |
| **NOVO TOP (C=1.0): 4 Clássicos + Gabor + HOG PCA16** | **64** | **96,41 ± 2,23** | **96,41 ± 2,23** | — | — |
| **NOVO TOP (C=2.0): 4 Clássicos + Gabor + HOG PCA16** | **64** | **96,71 ± 2,19** | **96,71 ± 2,19** | — | — |

### Análise Técnica e Decisão sobre o Modelo Salvo
- **Impacto das 66 novas bananas maduras/escuras (334 imagens, 50,9% vs. 49,1%):** com a inclusão de casos mais difíceis de casca escura/manchada, o antigo campeão enxuto (`FormaInv + Haralick`, 15d) caiu de `96,09%` para `92,50%` F1 (`25 erros`).
- **Novo líder absoluto:** **`4 Clássicos + Gabor + HOG_PCA16 (64d)`** com SVM RBF atingiu **`96,41%` F1 (`C=1.0`, 12 erros)** e **`96,71%` F1 (`C=2.0`, apenas 11 erros em 334 imagens — CM `[160, 4 / 7, 163]`)**, um ganho real de **`+4,21 pp`** sobre o campeão anterior de 15 dimensões!
- **Para o Random Forest:** `Campeão Ant. + HOG PCA16 (31d)` elevou o F1 de `89,80%` → **`94,61 ± 2,01%`** (`+4,81 pp`).
- O modelo salvo em disco ainda foi preservado intacto aguardando sua confirmação para promover o novo campeão (`4 Clássicos + Gabor + HOG_PCA16`) para produção/esteira.

> Para re-executar esta mesma tabela após aprovar novas imagens no Tinder Rotulador:
> ```bash
> .venv/bin/python src/benchmark_novos_extratores.py
> .venv/bin/python src/gerar_graficos_defesa.py
> ```

---

## 3. Confirmação Visual dos Gráficos (`src/gerar_graficos_defesa.py`)

- **`resultados/graficos/02_ablacao_extratores.png`:** regerado e inspecionado visualmente — textos de porcentagem reposicionados em `media + dp + 0.9` (zero sobreposição com as barras de erro), eixo X expandido dinamicamente e legenda movida para o topo fora da área de plotagem (`bbox_to_anchor=(0.5, 1.075)`), deixando `Todos 4 Extratores` completamente livre.
- **`resultados/graficos/02b_novos_extratores.png`:** novo gráfico comparativo gerado com o mesmo padrão visual limpo e linha vertical de referência no F1-Macro do campeão atual (`96,1%`).
