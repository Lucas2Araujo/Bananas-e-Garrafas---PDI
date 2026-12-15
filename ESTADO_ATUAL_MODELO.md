# Estado Oficial do Modelo — `Bananas X Garrafas` (PDI / UFMA)

> **Fonte única da verdade** para o pipeline, parâmetros de extração, ordem exata das features e métricas oficiais do projeto (Desktop/Atom, Mobile/Flutter e Apresentação).  
> Atualizado em: **15/12/2026** | Configuração vigente: **`enxuto_13d_svm` (`512 px`, `Mediana 5×5`, `γ = 2,0`, `Otsu`, `Fechamento 5×5 + Region Filling`, `SVM RBF`)**

---

## 1. Modelos Salvos e Sincronização

| Artefato | Caminho | Status | Observação |
| :--- | :--- | :--- | :--- |
| **Modelo Principal (Demo Desktop / Atom)** | `dataset/modelo_pdi.pkl` | **Sincronizado (`5×5`)** | Cópia oficial de `enxuto_13d_svm.pkl`, treinado em `2220` amostras (`569` originais filtradas por `IoU >= 0,25` + `n_aug = 3`), `CalibratedClassifierCV(cv=5)` |
| **Preset Oficial** | `dataset/modelos_demo/enxuto_13d_svm.pkl` | **Sincronizado (`5×5`)** | Definido em `src/esteira/presets.py` (`PRESETS_DEMO["enxuto_13d_svm"]`) |
| **Backup anterior (`11×11`)** | `legacy/modelos_11x11/` | Arquivado | Backup das versões antigas em `morf_ksize=11` |
| **Detector ROI** | `yolo26n.onnx` / `yolo26n.tflite` | Ativo | Usado apenas para localizar a bounding box ROI (nunca classifica) |

---

## 2. Especificação Exata do Pipeline (Paridade Python / Mobile / Atom)

Para garantir **zero discrepância** entre o treino em Python (`src/`) e a inferência no **Mobile (Flutter)** ou **Atom**, siga exatamente esta ordem e estes hiperparâmetros:

1. **Dataset base rotulado:** `n = 569` imagens (`288` Garrafas PET / classe `0`; `281` Bananas / classe `1`), máscaras *Ground Truth* em `dataset/masks/`.
2. **Detecção de ROI:**
   - **Oficial:** `modo_roi = "YOLO + Fallback PDI"` com `padding_roi = 10` (%).
   - **Fallback clássico (`PDI Clássico`):** estima a cor mediana das bordas, aplica diferença absoluta + Otsu e recorta o maior contorno (`+10%` de margem).
3. **Resize Proporcional (`resize_pos = "antes_seg"`):**
   - Redimensiona a ROI **mantendo a proporção**, fixando o **maior lado em `512 px`** (`resize_max_lado = 512`), usando `INTER_AREA` na redução.
4. **Espaço de Cor:**
   - Converter BGR $\to$ HSV e extrair exclusivamente o **Canal `V`** ($V = \max(R, G, B)$). **Não usar** `cv2.COLOR_BGR2GRAY`.
5. **Suavização (`ordem_preproc = "filtro_gamma"`):**
   - **Filtro oficial:** **`Mediana 5×5`** (`filtro = "Mediana"`, `filtro_ksize = 5`, latência média `1,02 ms/img`).
   - ⚠️ **Regra crítica de compatibilidade:** nunca treinar com `Bilateral` e inferir com `Mediana` (o *mismatch* derruba a acurácia de `92,97%` para `92,62%` e sobe o desvio para `± 3,70%`). Se algum port futuro adotar `Bilateral 5×5` (`93,50%`, `1,98 ms`), deve fazê-lo tanto no treino quanto na inferência.
6. **Expansão Gama (`γ = 2,0`):**
   - Aplicada na escala `0–255` após o filtro:
     $$s = 255 \cdot \left(\frac{r}{255}\right)^{1/2{,}0}$$
7. **Segmentação + Orientação:**
   - Limiarização de **Otsu** (`cv2.THRESH_BINARY + cv2.THRESH_OTSU`) seguida de orientação automática pelas bordas (`Auto (Bordas)` — garante objeto branco `255` e fundo preto `0`).
8. **Pós-processamento Morfológico (Atualizado para `5×5`):**
   - **Fechamento (`cv2.MORPH_CLOSE`) com kernel elíptico `5×5`** (`morf_ksize = 5`), seguido de **`Region Filling`** (preenchimento de buracos internos fechados via *flood fill* a partir da borda).
9. **Bifurcação de Extração:**
   - **Ramo Forma:** entra exclusivamente a **máscara binária** pós-`5×5 + Region Filling`.
   - **Ramo Textura:** entra a **ROI em tons de cinza mascarada** pelos pixels internos da máscara (`mask_feat > 0`).

---

## 3. Ordem Exata das 13 Features & Classificador

A ordem abaixo é obrigatória (`PRESETS_DEMO["enxuto_13d_svm"]["features_selecionadas"]` e `StandardScaler` acoplado no `Pipeline`):

| Índice | Nome exato no código | Ramo | Extrator | Descrição |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `Solidez` | Forma | `solidez` | `Area / Area(ConvexHull)` |
| `1` | `Har_Correl` | Textura | `haralick` | GLCM Correlação (16 níveis, `d=1`, média 4 ângulos) |
| `2` | `ChainDiff_2` | Forma | `chain_inv` | Chain Code Diferencial — bin `+90°` |
| `3` | `ChainDiff_1` | Forma | `chain_inv` | Chain Code Diferencial — bin `+45°` |
| `4` | `ChainDiff_0` | Forma | `chain_inv` | Chain Code Diferencial — bin `0°` (passos retos) |
| `5` | `Compacidade` | Forma | `compacidade` | `Perimetro² / Area` |
| `6` | `LBP_2` | Textura | `lbp_roi` | Histograma LBP Uniforme (`P=8, R=1`, `method="uniform"`) — Bin 2 |
| `7` | `Hu_4` | Forma | `hu` | 4º Momento de Hu (`log10` com sinal preservado) |
| `8` | `Har_Contraste` | Textura | `haralick` | GLCM Contraste (16 níveis, `d=1`, média 4 ângulos) |
| `9` | `ChainDiff_7` | Forma | `chain_inv` | Chain Code Diferencial — bin `-45°` |
| `10` | `Hu_5` | Forma | `hu` | 5º Momento de Hu (`log10` com sinal preservado) |
| `11` | `LBP_6` | Textura | `lbp_roi` | Histograma LBP Uniforme (`P=8, R=1`, `method="uniform"`) — Bin 6 |
| `12` | `Hu_1` | Forma | `hu` | 1º Momento de Hu (`log10` com sinal preservado) |

- **Padronização:** `StandardScaler()` (média e desvio aprendidos apenas no treino).
- **Classificador:** `SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)` (no modelo exportado `.pkl` é envolvido com `CalibratedClassifierCV(svc, cv=5)` e `class_weight="balanced"` para gerar probabilidades calibradas).
- **Protocolo de Treino/Validação:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (80% treino / 20% validação por fold, sem vazamento). Filtro `iou >= 0.25` e *Data Augmentation* fotométrico (`n_aug = 3`) aplicados **exclusivamente no conjunto de treino**.

---

## 4. Métricas Oficiais Consolidadas (`n = 569`, Fechamento `5×5`)

Fontes JSON verificadas: `resultados/matriz_testes_5x5.json`, `resultados/teste_bilateral_mismatch.json` e `resultados/anexos_5x5.json`.

### 4.1 Classificadores (`13d`, `512 px`, `Fechamento 5×5`)

| Modelo | Acurácia ± DP | Precisão | Recall PET | Recall Banana | Erros (%) | Matriz de Confusão (`[[PET→PET, PET→Ban], [Ban→PET, Ban→Ban]]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SVM RBF (c/ aug — Oficial)** | **92,97% ± 2,77** | **93,02%** | **94,11%** (`271/288`) | **91,82%** (`258/281`) | **7,03%** (`40/569`) | `[[271, 17], [23, 258]]` |
| SVM RBF (sem aug) | 92,97% ± 2,88 | 93,24% | 96,55% (`278/288`) | 89,32% (`251/281`) | 7,03% (`40/569`) | `[[278, 10], [30, 251]]` |
| Random Forest (c/ aug) | 90,51% ± 3,89 | 90,55% | 90,99% | 90,02% | 9,49% (`54/569`) | `[[262, 26], [28, 253]]` |
| Random Forest (sem aug) | 89,81% ± 4,17 | 90,01% | 92,73% | 86,82% | 10,19% (`58/569`) | `[[267, 21], [37, 244]]` |

### 4.2 Varredura de Morfologia (`sem aug`, `Mediana 5×5`, `SVM 13d`)

| Configuração | IoU Geral | Acurácia ± DP | Precisão | Recall PET / Ban | Erros (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Otsu puro (sem morfologia) | 0,7830 | 91,92% ± 2,95 | 92,41% | 96,55% / 87,19% | 8,08% |
| **Fechamento `5×5` + Region Filling (Oficial)** | **0,8155** | **92,97% ± 2,88** | **93,24%** | **96,55% / 89,32%** | **7,03%** |
| Fechamento `11×11` + Region Filling | 0,8301 | 92,10% ± 3,27 | 92,35% | 95,16% / 88,97% | 7,91% |
| Fechamento `15×15` + Region Filling | 0,8369 | 92,10% ± 4,43 | 92,19% | 94,12% / 90,03% | 7,91% |
| Fechamento `19×19` + Region Filling | 0,8432 | 90,17% ± 4,12 | 90,36% | 92,73% / 87,56% | 9,84% |

### 4.3 Filtros de Suavização, Latência e Mismatch (`5×5`, `SVM 13d`)

| Configuração | IoU | Acurácia ± DP | Erros (%) | Tempo filtro / img |
| :--- | :---: | :---: | :---: | :---: |
| **Mediana `5×5` (treino e val. — Oficial)** | 0,8155 | **92,97% ± 2,88** | **7,03%** | **1,02 ms** |
| Bilateral `5×5` (treino e val.) | 0,8215 | 93,50% ± 2,96 | 6,50% | 1,98 ms |
| Bilateral (treino) $\to$ Mediana (val.) | — | 92,62% ± 3,70 | 7,38% | 1,02 ms (mismatch) |
| Gaussiano `5×5` (treino e val.) | 0,8213 | 92,80% ± 2,79 | 7,21% | 0,05 ms |

### 4.4 Bifurcação, Estratégia de ROI e Ablação (`Fechamento 5×5`)

- **Bifurcação (`sem aug`, todos com máscara):**
  - Só Textura (`4d`): **72,76%** (`27,24%` erros)
  - Só Forma (`9d`): **89,11%** (`10,90%` erros)
  - **Forma + Textura (`13d`):** **92,97%** (`7,03%` erros)
- **Estratégias de ROI (`c/ aug`, `Fechamento 5×5`):**
  - **YOLO + Fallback PDI:** IoU `0,8155` | Acurácia **`92,97%`** | `77,5 ms/img`
  - **100% PDI Clássico:** IoU `0,8118` | Acurácia `92,09%` | `93,9 ms/img`
  - **Sem ROI (img. inteira):** IoU `0,8170` | Acurácia `93,15%` | `57,3 ms/img` *(no dataset estático limpo; na webcam ao vivo o ROI é necessário para isolar o objeto do fundo amplo)*
- **Ablação `ChainDiff_7` (`13d` vs. `12d`):**
  - Sem aug: `92,97%` (`13d`) vs. `92,62%` (`12d`)
  - Com aug: `92,97%` (`13d`) vs. `92,80%` (`12d`)

---

## 5. Checklist Rápido para Mobile (Flutter) e Atom

1. Garantir que a etapa morfológica no port C++/Dart/Python execute **`Fechamento` elíptico `5×5` + `Region Filling`** (não `11×11`).
2. Garantir resize proporcional com maior lado **`512 px`** antes de converter para HSV Canal `V`.
3. Manter filtro **`Mediana 5×5`** + gama **`γ = 2,0`** antes do Otsu.
4. Exportar/consumir as **13 features na ordem exata da Seção 3** com o mesmo `StandardScaler` (`mean_` e `scale_`) do `.pkl` treinado em `5×5`.
5. No **Atom**, carregar diretamente `dataset/modelo_pdi.pkl` (`modelo, extratores, cfg = carregar_modelo(MODELO_PADRAO)`), que já traz `cfg["morf_ksize"] == 5` embutido.
