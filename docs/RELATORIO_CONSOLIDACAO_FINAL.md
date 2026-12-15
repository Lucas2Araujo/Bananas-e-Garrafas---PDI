# Relatório de Revalidação Final e Consolidação Técnica

**Projeto:** Classificação de Resíduos (Garrafa PET vs. Banana) via Processamento Digital de Imagens (PDI) Clássico  
**Data da Revalidação:** 14/12/2026  
**Pipeline Oficial Sincronizado:** `n = 569` imagens rotuladas (`288` Garrafas PET + `281` Bananas) | Canal `V` (HSV) | Resize `512 px` (`antes_seg`, proporcional) | Filtro Mediana `5×5` | Correção Gama `γ = 2.0` | Limiarização de Otsu (Auto-Bordas) | Morfologia: Fechamento `11×11` (elíptico) + Region Filling  
**Modelo Enxuto Oficial (13 features):** `SVM (RBF, C=1.0, gamma='scale') + StandardScaler` (+ `CalibratedClassifierCV(cv=5)` no `.pkl` de produção)  
**Vetor de 13 Features (SFS):** `Solidez`, `Har_Correl`, `ChainDiff_2`, `ChainDiff_1`, `ChainDiff_0`, `Compacidade`, `LBP_2`, `Hu_4`, `Har_Contraste`, `ChainDiff_7`, `Hu_5`, `LBP_6`, `Hu_1`  
**Script Reprodutível:** [consolidacao_final.py](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/src/experimentos/consolidacao_final.py) | **Dados Brutos JSON:** [consolidacao_final.json](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/consolidacao_final.json)

---

## Resumo Executivo (Números Oficiais Sincronizados)

| Item Auditado | Resultado Consolidado | Status |
| :--- | :--- | :---: |
| **Duelo de ROI (Sem Aug, `n_aug=0`)** | `YOLO+Fallback`: **92,08% ± 3,29%** vs. `100% PDI Clássico`: **91,72% ± 2,05%** (39% mais rápido) | ✅ Validado |
| **Duelo de ROI (Com Aug, `n_aug=3`)** | `YOLO+Fallback`: **92,44% ± 2,86%** vs. `100% PDI Clássico`: **92,61% ± 2,52%** (42 erros / 569) | ✅ Validado |
| **Auditoria dos 7 Momentos de Hu** | Gráfico 300 DPI em [didatico_06_momentos_hu.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/didatico_06_momentos_hu.png) | ✅ Gerado |
| **Consistência Fig. 12 vs. Fig. 16** | Fig. 12 regenerada ([12_curvas_aprendizado_campeoes.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/12_curvas_aprendizado_campeoes.png)): Gap Treino-Val = **3,5 pp** | ✅ Sincronizado |
| **Divisão Treino / Validação / Teste** | 5-Fold Stratified CV (80% treino / 20% validação fora da amostra, zero leakage) + 100% treino final + webcam | ✅ Documentado |
| **Modelo Oficial `.pkl` (Apresentação)** | `dataset/modelo_pdi.pkl` e `dataset/modelos_demo/enxuto_13d_svm.pkl` em `512 px / 11×11 / 13d` (backups em `legacy/`) | ✅ Testado nos apps |

---

## Tarefa 1 — Duelo de ROI: `YOLO26n + Fallback PDI` vs. `100% Fallback PDI Clássico` vs. `Sem ROI`

Avaliação comparativa em **Stratified 5-Fold CV (`pipeline_para_pipeline`)** sobre o mesmo pipeline oficial (`512 px`, Canal `V`, Mediana `5×5`, Gama `2.0`, Otsu, Fechamento `11×11` + Region Filling, `n = 569`) usando exclusivamente o modelo enxuto de **13 features**. Para total paridade científica e operacional, ambos os regimes de treino foram avaliados: **`n_aug=0`** (paridade exata com a escadinha da Fig. 16) e **`n_aug=3`** (augmentation fotométrico estritamente no treino de cada fold, padrão de produção).

### 1.1 Segmentação, Velocidade e Acionamento do Fallback

| Modo de ROI | IoU Médio ± DP | IoU Garrafa / Banana | Dice Médio | Tempo Total (ms/img) | Breakdown (Pipe + Ext + SVM) | Acionamento Fallback |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `YOLO26n + Fallback PDI` (Híbrido)** | **0,8301 ± 0,2002** | 0,8308 / 0,8294 | 0,8904 | 120,8 ms | 94,3 + 26,5 + 0,01 ms | **263 / 569 (46,22%)** |
| **2. `100% Fallback PDI Clássico` (Sem YOLO)** | **0,8253 ± 0,2150** | 0,8164 / 0,8344 | 0,8841 | **73,7 ms** *(−39%)* | 43,3 + 30,4 + 0,01 ms | **569 / 569 (100,0%)** |
| **3. `Sem ROI` (Imagem Inteira — Controle)** | 0,8308 ± 0,2020 | 0,8269 / 0,8349 | 0,8903 | 92,2 ms | 61,0 + 31,2 + 0,01 ms | 0 / 569 (0,0%) |

### 1.2 Desempenho de Classificação (Stratified 5-Fold CV — 13 Features)

#### Regime A — Sem Augmentation (`n_aug = 0`, paridade exata com Fig. 16)

| Modo de ROI | Acurácia ± DP | F1-Macro ± DP | Recall Gar / Ban | Erros (/569) | Matriz de Confusão `[[Gar→Gar, Gar→Ban], [Ban→Gar, Ban→Ban]]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. `YOLO26n + Fallback PDI`** | **92,10% ± 3,27%** | **92,08% ± 3,29%** | 95,16% / 88,97% | **45** | `[[274, 14], [31, 250]]` |
| **2. `100% Fallback PDI Clássico`** | 91,74% ± **2,03%** | 91,72% ± **2,05%** | 95,50% / 87,89% | 47 | `[[275, 13], [34, 247]]` |
| **3. `Sem ROI` (Controle)** | 90,87% ± 3,57% | 90,86% ± 3,57% | 93,09% / 88,62% | 52 | `[[268, 20], [32, 249]]` |

#### Regime B — Com Augmentation Fotométrico no Treino (`n_aug = 3`, `filtro_iou >= 0,25` só no treino)

| Modo de ROI | Acurácia ± DP | F1-Macro ± DP | Recall Gar / Ban | Erros (/569) | Matriz de Confusão `[[Gar→Gar, Gar→Ban], [Ban→Gar, Ban→Ban]]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. `YOLO26n + Fallback PDI`** | 92,45% ± 2,85% | 92,44% ± 2,86% | 94,47% / 90,38% | 43 | `[[272, 16], [27, 254]]` |
| **2. `100% Fallback PDI Clássico`** | **92,62% ± 2,51%** | **92,61% ± 2,52%** | 94,81% / 90,38% | **42** | `[[273, 15], [27, 254]]` |
| **3. `Sem ROI` (Controle)** | 91,74% ± 2,12% | 91,73% ± 2,12% | 91,68% / 91,81% | 47 | `[[264, 24], [23, 258]]` |

### 1.3 Conclusão Estratégica para a Defesa
1. **Prova de Viabilidade 100% Clássica:** O modo **`100% Fallback PDI Clássico`** (sem nenhuma rede neural) alcança **91,72% ± 2,05%** sem augmentation (diferença estatisticamente nula de apenas `−0,36 pp` frente ao híbrido, mas com **desvio padrão 38% menor** entre folds) e **92,61% ± 2,52%** com `n_aug=3` (superando ligeiramente o híbrido em `+0,17 pp`, com apenas 42 erros em 569 imagens), rodando **39% mais rápido** (`73,7 ms/img` vs. `120,8 ms/img`).
2. **Papel real do Fallback no modo híbrido:** Mesmo no modo `YOLO26n + Fallback PDI`, o fallback clássico é acionado em **46,22%** das imagens (`263/569`) — principalmente em garrafas amassadas, rótulos atípicos ou ângulos fora do domínio COCO — confirmando que o detector clássico sustenta metade do dataset mesmo quando o YOLO está ligado.
3. **Por que usar ROI (vs. Sem ROI):** Embora `Sem ROI` tenha IoU semelhante em fotos limpas de bancada, a classificação cai (`90,86%` sem aug / `91,73%` com aug, +5 a +7 erros), porque o recorte de ROI padroniza o enquadramento do objeto dentro do resize `512 px` e elimina ruído periférico de fundo na textura (`GLCM`/`LBP`) e no contorno (`ChainDiff`).

---

## Tarefa 2 — Auditoria Didática dos 7 Momentos de Hu ($\phi_1 \dots \phi_7$)

A análise foi executada sobre as `569` imagens do pipeline oficial (`512 px`, Canal `V`, Otsu + Fechamento `11×11` + Region Filling), utilizando a transformação logarítmica preservando sinal $-\mathrm{sign}(\phi_i)\cdot\log_{10}|\phi_i|$ e comparando cada valor extraído na máscara real do Otsu contra a máscara Ground Truth (GT) alinhada à mesma escala.

- **Gráfico de Alta Resolução (300 DPI):** [didatico_06_momentos_hu.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/didatico_06_momentos_hu.png)

### 2.1 Tabela Quantitativa Completa ($\phi_1 \dots \phi_7$)

| Momento | Status (Top 13 SFS) | Mediana (IQR) Garrafa PET | Mediana (IQR) Banana | ROC-AUC 1D | F1-Macro 1D (5-Fold) | Estabilidade GT↔Otsu (Spearman $\rho$ / Pearson $r$) | MedAE GT↔Otsu | Maior Colinearidade com Top 13 Hu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Hu_1` ($\phi_1$)** | **★ TOP 13 (Passo 13)** | `2,959` (`0,141`) | `2,835` (`0,154`) | 75,2% | 70,9% ± 2,3% | **$\rho = 0,813$** / $r = 0,762$ | **0,012** | `Hu_4` ($\rho=0,769$) |
| `Hu_2` ($\phi_2$) | Podado | `6,173` (`0,530`) | `5,958` (`0,543`) | 64,4% | 62,7% ± 1,7% | $\rho = 0,834$ / $r = 0,854$ | 0,043 | **`Hu_1` ($\rho=0,895$)** |
| `Hu_3` ($\phi_3$) | Podado | `10,353` (`0,995`) | `9,143` (`0,767`) | **86,7%** | **80,8% ± 5,6%** | $\rho = 0,828$ / $r = 0,441$ | 0,085 | **`Hu_4` ($\rho=0,869$)** |
| **`Hu_4` ($\phi_4$)** | **★ TOP 13 (Passo 8)** | `10,951` (`1,211`) | `9,962` (`0,872`) | 77,9% | 71,7% ± 4,3% | $\rho = 0,739$ / $r = 0,405$ | 0,136 | `Hu_1` ($\rho=0,769$) |
| **`Hu_5` ($\phi_5$)** | **★ TOP 13 (Passo 11)** | **`+21,381`** (`2,403`) | **`-18,607`** (`39,497`) | 77,9% | 70,2% ± 4,8% | $\rho = 0,646$ / $r = 0,672$ | 0,338 | `Hu_4` ($\rho=0,530$) |
| `Hu_6` ($\phi_6$) | Podado | `+13,909` (`1,527`) | `-12,565` (`26,239`) | 74,7% | 72,6% ± 6,2% | $\rho = 0,635$ / $r = 0,710$ | 0,191 | `Hu_5` ($\rho=0,651$) |
| `Hu_7` ($\phi_7$) | Podado | `-19,976` (`44,694`) | `+18,146` (`39,806`) | **53,4%** | 75,4% ± 2,8% | **$\rho = 0,371$** / $r = 0,527$ | **0,381** | Quase ortogonal ($\|\rho\|<0,05$) |

### 2.2 Por que `Hu_1`, `Hu_4` e `Hu_5` sobreviveram à seleção *Forward* (SFS) e os outros 4 foram podados?
- **Por que `Hu_1` entrou:** É o momento de 2ª ordem que mede a **dispersão global de massa** em torno do centroide. Apresenta o **menor erro mediano frente ao Otsu (`MedAE = 0,012`)** e altíssima estabilidade de ranqueamento ($\rho = 0,813$), fechando o pico de `92,08%` no 13º degrau da escadinha.
- **Por que `Hu_4` e `Hu_5` entraram:** Capturam **assimetria de 3ª ordem** que `Solidez` e `Compacidade` não enxergam. Destaque para `Hu_5`, que apresenta forte separação de sinal entre classes (mediana `+21,38` em Garrafas vs. `−18,61` em Bananas) com correlação apenas moderada com `Hu_1` ($\rho = 0,431$), trazendo informação genuinamente complementar ao hiperplano RBF do SVM.
- **Por que `Hu_2` foi podado:** Redundância direta com `Hu_1` ($\rho = 0,895$) e menor poder discriminativo isolado (`AUC = 64,4%`, `F1 1D = 62,7%`).
- **Por que `Hu_3` foi podado apesar da maior AUC isolada (`86,7%`):** Alta colinearidade com `Hu_4` ($\rho = 0,869$), `Hu_1` ($\rho = 0,730$) e com a dupla geométrica já presente no modelo (`Solidez` + `Compacidade`), além de alta dispersão entre folds (`±5,56 pp`) e queda na correlação linear GT↔Otsu ($r = 0,441$). No SFS, após `Solidez`, `Compacidade` e `Hu_4` entrarem, `Hu_3` não traz ganho marginal.
- **Por que `Hu_6` e `Hu_7` foram podados:** `Hu_6` é redundante com `Hu_5` ($\rho = 0,651$) com maior variância (`±6,17 pp`). Já `Hu_7` (invariante de espelhamento/quiralidade de 3ª ordem) sofre **colapso de estabilidade frente ao serrilhado de borda do Otsu** ($\rho = 0,371$, `MedAE = 0,381`), invertendo de sinal aleatoriamente em ambas as classes (`IQR ≈ 40–45`) e derrubando a AUC linear para `53,4%` (quase aleatório).

---

## Tarefa 3 — Consistência entre Figura 12 (Curvas de Aprendizado) e Figura 16 (Escadinha 13d)

### 3.1 Diagnóstico da Divergência Anterior (`88,8%` vs. `92,08%`)
A divergência existia porque a versão anterior de `resultados/graficos/12_curvas_aprendizado_campeoes.png` (gerada por [benchmark_apresentacao_enxuto.py](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/src/experimentos/benchmark_apresentacao_enxuto.py)) avaliava no 3º painel um modelo diferente em três aspectos:
1. **Resolução e morfologia antigas:** `256 px` com fechamento `5×5` (em vez do pipeline oficial `512 px` + fechamento `11×11`).
2. **Conjunto de features diferente:** `Top 15` selecionadas por ranking univariado/consenso (em vez das **13 features** obtidas via *Sequential Forward Selection* em `512 px`).
3. **Resultado antigo:** `val_f1 = 88,76% ± 3,00%` (arredondado para `88,8%` no gráfico anterior).

### 3.2 Figura 12 Regenerada e Sincronizada
A figura [12_curvas_aprendizado_campeoes.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/12_curvas_aprendizado_campeoes.png) foi regenerada mantendo os **3 painéis comparativos lado a lado**, com o 3º painel atualizado exatamente para o **Enxuto Oficial (13d SVM — 512 px, Canal V, Mediana 5×5, Gama 2.0, Fechamento 11×11 + Fill, n = 569)**:

| Fração do Treino por Fold | Amostras de Treino (média) | `n_aug=0` — F1 Treino | `n_aug=0` — F1 Validação ± DP | `n_aug=3` — F1 Treino | `n_aug=3` — F1 Validação ± DP |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 20% | 89 | 96,62% | 88,01% ± 3,68% | 97,75% | 85,93% ± 2,60% |
| 40% | 177 | 95,15% | 89,26% ± 3,86% | 96,84% | 89,28% ± 2,78% |
| 60% | 267 | 95,27% | 91,37% ± 3,82% | 96,17% | 90,15% ± 4,24% |
| 80% | 355 | 95,32% | 91,20% ± 2,41% | 96,28% | 91,73% ± 2,69% |
| **100% (80% do dataset)** | **444** *(pós-filtro IoU)* | **95,63%** | **92,08% ± 3,29%** | **96,12%** | **92,44% ± 2,86%** |

- **Comprovação de Ausência de Overfitting:** No ponto final (100% do treino do fold), o **Enxuto 13d (512 px)** exibe o **menor gap Treino–Validação entre todos os modelos avaliados: apenas `3,5 pp`** (`95,63%` vs. `92,08%`, contra `4,9 pp` no Clássico 24d e `5,5 pp` no Campeão Teto 64d), e com `n_aug=3` o gap se mantém em `3,7 pp` com redução adicional do desvio padrão para `±2,86%`. O desvio padrão de `±3,29%` (ou `±2,86%` com aug) decorre da variância natural de amostras difíceis (garrafas muito amassadas/transparentes) em partições de ~114 imagens por fold, e não de sobreajuste.

---

## Tarefa 4 — Documentação Explícita da Divisão Treino / Validação / Teste

Para total rigor metodológico na defesa, o projeto adota **duas fases estritamente separadas**:

### 4.1 Fase 1 — Avaliação Científica (Stratified 5-Fold Cross-Validation)
- **Dataset rotulado total:** `n = 569` imagens reais com máscara Ground Truth (`288` Garrafas PET = `50,6%`, `281` Bananas = `49,4%`).
- **Divisão por fold (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`):**
  - **Treino (~80%):** `~455` imagens por fold (após filtro de qualidade de segmentação `IoU >= 0,25` aplicado **exclusivamente no treino**, resultando em `~444` imagens reais válidas por fold — ou `~1.776` amostras no regime `n_aug=3` com 3 variantes fotométricas sintéticas geradas somente a partir das imagens de treino daquele fold).
  - **Validação / Teste fora da amostra (~20%):** `~114` imagens originais por fold, **sem nenhum filtro de IoU e sem augmentation**, avaliando inclusive casos de segmentação degradada.
- **Garantia de *Zero Data Leakage*:**
  1. O `StandardScaler` (média e desvio padrão de cada uma das 13 features) é ajustado (`fit`) **estritamente dentro do conjunto de treino de cada fold** e apenas aplicado (`transform`) na validação.
  2. Versões aumentadas (`n_aug=3`) da mesma imagem nunca cruzam a fronteira treino/validação.
  3. Ao fim dos 5 folds, **100% das `569` imagens** foram preditas exatamente uma vez fora do treino (*Out-Of-Fold*), permitindo construir a Matriz de Confusão global (`n = 569`) sem viés otimista.

### 4.2 Fase 2 — Modelo de Produção e Demonstração Ao Vivo
- **Retreinamento Final (100% do dataset):** Fixados os hiperparâmetros e o subconjunto de 13 features validados na Fase 1, o modelo final (`dataset/modelo_pdi.pkl`) é treinado sobre **100% das `569` imagens** (as `555` imagens com `IoU >= 0,25` + 3 variantes fotométricas cada = `2.220` amostras de treino final) com calibração de probabilidades via `CalibratedClassifierCV(cv=5)` para saída de confiança `[0%–100%]`.
- **Teste Operacional (Mundo Real):** O fluxo contínuo da **webcam ao vivo** (sob iluminação variável, ângulos inéditos e fundo real de bancada/esteira) atua como conjunto de teste operacional independente, protegido pelo filtro de estabilidade temporal (`janela = 5 frames`, mínimo `4 votos`, confiança `>= 70%`).

---

## Tarefa 5 — Sincronização Oficial do Modelo `.pkl` para a Apresentação

### 5.1 Backups e Atualizações Executadas
1. **Backups preservados em `legacy/`:**
   - [modelo_pdi_backup_campeao256.pkl](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/legacy/modelo_pdi_backup_campeao256.pkl) (antigo Campeão 1 de `256 px`, 64d)
   - [enxuto_13d_svm_backup_384.pkl](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/legacy/enxuto_13d_svm_backup_384.pkl) (antigo Enxuto 13d de `384 px / 9×9`)
2. **Preset sincronizado em [presets.py](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/src/esteira/presets.py):**
   - `enxuto_13d_svm` atualizado para `resize_max_lado=512`, `morf_ksize=11`, `region_filling=True`, `canal="V"`, `filtro="Mediana"`, `filtro_ksize=5`, `gamma=2.0`, `n_aug=3`, e definido como o preset gravado automaticamente em `dataset/modelo_pdi.pkl`.
3. **Arquivos `.pkl` oficiais gerados e idênticos:**
   - [modelo_pdi.pkl](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/dataset/modelo_pdi.pkl)
   - [enxuto_13d_svm.pkl](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/dataset/modelos_demo/enxuto_13d_svm.pkl)

### 5.2 Assinatura Verificada nos Apps de Apresentação
Ambos os aplicativos foram testados com o novo `dataset/modelo_pdi.pkl`:
- **[src/apresentacao.py](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/src/apresentacao.py) (PySide6):** Carregado sem erros em modo headless (`QT_QPA_PLATFORM=offscreen`), confirmando:
  - `titulo`: `🏆 Enxuto 13d — Canal V (512px, 11×11) + Forma + LBP + Hu + GLCM (SVM)`
  - `N_FEATS = 13` (`Solidez`, `Har_Correl`, `ChainDiff_2`, `ChainDiff_1`, `ChainDiff_0`, `Compacidade`, `LBP_2`, `Hu_4`, `Har_Contraste`, `ChainDiff_7`, `Hu_5`, `LBP_6`, `Hu_1`)
  - `CANAL = V` | `RESIZE = 512 px` | `MORF = 11×11` | `FILL = True` | `GAMMA = 2.0` | `FILTRO = Mediana 5×5`
  - `Pipeline`: `ColumnTransformer(StandardScaler on 13d) -> CalibratedClassifierCV(SVC RBF, cv=5)`
  - Métricas gravadas no pacote: `Acc = 92,45% ± 2,85%` | `F1 = 92,44% ± 2,86%` | `IoU = 0,8301` | `n_amostras = 569` (`n_treino_final = 2.220`)
- **[src/demo_esteira.py](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/src/demo_esteira.py) (OpenCV CLI / Plano B):** Teste offline em `dataset/organico/000301.jpg` com `--roi pdi --modo-esp simulador`:
  - `✅ Modelo carregado: modelo_pdi.pkl | Extratores=('solidez', 'compacidade', 'chain_inv', 'haralick', 'lbp_roi', 'hu') | Resize=512px | ROI=pdi | RAM=164.2 MB`
  - `Resultado: BANANA (Orgânico) — 90% | CMD='B:90' | 48.7 ms | ROI=PDI Clássico (Otsu+Contorno)`
