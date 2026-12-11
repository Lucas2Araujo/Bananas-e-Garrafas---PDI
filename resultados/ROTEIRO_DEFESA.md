# Roteiro de Apresentação e Defesa — Bananas vs. Garrafas (PDI Clássico)

> **Nota para atualização pós-rotulagem:** quando finalizar a rotulagem das novas fotos (`20261209_*`), basta rodar:
> ```bash
> python3 src/benchmark_pipelines.py --regimes pipeline_para_pipeline gt_mais_pipeline_para_pipeline gt_para_pipeline gt_para_gt
> python3 src/ablativo_extratores.py
> python3 src/gerar_graficos_defesa.py
> ```
> Todos os CSVs, o modelo campeão (`dataset/modelo_pdi.pkl`) e os 4 gráficos PNG em `resultados/graficos/` serão atualizados automaticamente.

---

## 1. Estrutura Sugerida da Apresentação (10–15 min)

### Slide 1 — Problema e Restrição Metodológica
- **Objetivo**: classificar resíduos em duas classes (`0 = Reciclável / Garrafa PET`, `1 = Orgânico / Banana`) com foco em interpretabilidade e execução em tempo real.
- **Restrição acadêmica**: proibição de redes neurais classificadoras (CNNs/Deep Learning ponta a ponta). Todo o pré-processamento, segmentação, morfologia, extração de características e classificação é **estritamente clássico**; o `yolo26n.pt` é usado **somente** como detector de região de interesse (ROI), com fallback clássico em espaço CIELAB.

### Slide 2 — Arquitetura do Pipeline & Estúdio Visual (`src/estudio_pdi.py`)
- Mostrar a esteira de 6 etapas ao vivo no **Estúdio Visual PDI**:
  1. **Entrada** →
  2. **ROI (`YOLO + Fallback PDI`) + Resize Proporcional (`256 px` no maior lado)** →
  3. **Pré-processamento (`GRAY` → `Gaussiano 5×5` → `Gama 2.0`)** →
  4. **Segmentação (`Otsu` + heurística `Auto-Bordas`)** →
  5. **Morfologia (`Fechamento 5×5` + `Region Filling`)** →
  6. **Bifurcação Forma / Textura → Classificador Clássico (`RF` / `SVM RBF`)**.
- Destacar o papel didático da ferramenta: inspeção visual, histograma com limiar de Otsu, **Geometria (`ConvexHull` + `minAreaRect`)** e **Mapas de Calor de Textura (`LBP` + `GLCM`)**.

### Slide 3 — Evolução Científica: Pipelines A1 → A2 → B → C
- Usar o gráfico **`resultados/graficos/01_evolucao_pipelines_A_B_C.png`**.
- Narrativa dos gargalos diagnosticados e resolvidos um a um:
  1. **Canal S (HSV) + Fechamento 21×21 (`A1`)**: `IoU = 0.57`, `F1 = 86.6%`. Garrafas transparentes/brancas têm saturação próxima de zero (igual ao fundo) e o kernel `21×21` deformava a curvatura das bananas. Mesmo colocando o Canal S nas melhores condições possíveis (com `Region Filling` e descritores invariantes), ele estacionou em `IoU = 0.59 / Acc = 86.0%` contra `IoU = 0.82–0.84` do `GRAY`.
  2. **Morfologia leve + Region Filling + Resize Proporcional 256 px (`B`)**: trocar o fechamento grande por `5×5` + preenchimento de buracos preservou a silhueta externa e garantiu invariância física dos kernels entre fotos web (`600×400`) e fotos de celular (`4080×3060`), usando `INTER_AREA`/`INTER_LINEAR` na imagem e `INTER_NEAREST` na máscara.
  3. **Descritores Invariantes (`C`)**: remoção de `Perimetro` bruto, `Razao_PA` (sensíveis à escala) e `ChainDir` absoluto (sensível à rotação); entrada de `ChainDiff` (8 bins), `Compacidade (P²/A)`, `Solidez (Área/ConvexHull)` e `AspectRatio (minAreaRect)`.
  4. **Correção do acionamento YOLO + Fallback**: filtrar apenas classes-alvo (`bottle=39`, `banana=46`) com confiança `≥ 45%` e área `≥ 3%` eliminou falsas detecções em garrafas amassadas (`frisbee`, `bowl`), elevando o **`IoU Garrafa` de `0.8177` para `0.8618`** (e recuperando casos críticos de `IoU 0.00–0.12` para `0.89–0.98`).

### Slide 4 — Comparação de Segmentadores (Tempo Real vs. Qualidade)
- **Otsu (`antes_seg`, 256 px)**: `~4 ms/img`, `IoU ~0.82–0.84` equilibrado entre Garrafa e Banana → vencedor claro para tempo real.
- **Limiarização Adaptativa**: rápida (`~4–7 ms`), mas cria buracos no interior homogêneo da banana (`IoU Banana = 0.48–0.51`).
- **Watershed**: rápido (`~5 ms`), mas perde nas garrafas (`IoU Garrafa = 0.63`).
- **GrabCut**: bom em garrafas (`IoU Garrafa = 0.84`), mas leva **`1.290 ms/img`** na resolução bruta (`330×` mais lento que Otsu — inviável em tempo real).

### Slide 5 — Estudo de Ablação: Forma Invariante, Hu, LBP e Haralick GLCM
- Usar **`resultados/graficos/02_ablacao_extratores.png`** e **`04_heatmap_correlacao_features.png`**.
- **Descoberta principal (128 imagens rotuladas, `Stratified 5-Fold CV`, `YOLO_Fix_g2.0`)**:
  - **Forma isolada**: `Forma_Inv (11d)` = **92.9% F1 (SVM)** / **92.0% (RF)** vs. `Hu (7d)` = **84.2% (RF)** / **77.8% (SVM)** (Momentos de Hu de ordem alta são mais sensíveis a ruído de segmentação).
  - **Textura isolada**: `LBP (10d)` ≈ **81.2% F1** e `Haralick GLCM (4d)` ≈ **82.3% F1** — textura sozinha não basta, mas complementa a forma.
  - **Campeão da ablação (`Forma_Inv + Haralick GLCM`, apenas 15 features + `SVM RBF`)**:
    - **Acurácia**: **96.83 ± 2.99%**
    - **F1-Macro**: **96.77 ± 3.03%**
    - **Recall Macro**: **96.75 ± 3.05%** (`Recall Garrafa = 96.4%` | `Recall Banana = 97.1%`)
    - **Precisão Macro**: **96.92 ± 3.02%**
    - **Matriz de Confusão**: **`[54, 2 / 2, 70]`** (apenas **4 erros em 128 imagens**).
  - **Por que 15 features venceu 32 features (`Todos os 4`)?** Com `~102` amostras de treino por fold, um vetor compacto (`11 Forma + 4 GLCM`) reduz a maldição da dimensionalidade e a redundância entre descritores (visível no Heatmap de Correlação).

### Slide 6 — Matriz de Confusão & Demonstração Ao Vivo
- Mostrar **`resultados/graficos/03_heatmap_matriz_confusao.png`** (Controle `A1` vs. Campeão).
- Abrir o **Estúdio Visual PDI** (`python3 src/estudio_pdi.py`), mostrar:
  - Uma banana e uma garrafa amassada no modo **`📐 Geometria`** (Solidez + `minAreaRect`);
  - O modo **`🔥 Mapa LBP + GLCM`** (diferença visual de textura entre plástico com reflexo e casca orgânica);
  - Classificação em tempo real na **Webcam Live** usando o modelo campeão (`dataset/modelo_pdi.pkl`).

---

## 2. Perguntas Prováveis da Banca (e Respostas Fundamentadas)

1. **"Por que usar `Stratified 5-Fold CV` com média ± desvio padrão em vez de um split simples 80/20?"**
   > Com ~128–250 amostras, um único corte 80/20 depende muito de quais imagens caem no teste. O *Stratified 5-Fold CV* mantém a proporção das classes em todos os folds, avalia 100% das imagens fora do treino e reporta `média ± dp`, comprovando estabilidade (ex.: `±3.0%`).

2. **"Por que encapsular o SVM em `Pipeline(StandardScaler(), SVC(kernel='rbf'))`?"**
   > O kernel RBF calcula distâncias euclidianas entre vetores; sem padronização, uma feature como `Compacidade` (escala `15–50`) dominaria `Solidez` (`0.5–1.0`). Ajustar o `StandardScaler` **dentro** de cada fold evita *data leakage* (vazamento de média/desvio do conjunto de validação para o treino).

3. **"Por que não treinar o classificador nas máscaras perfeitas (GT) e testar no pipeline real (Otsu)?"**
   > Nós testamos exatamente isso (`gt_para_pipeline`) e medimos o *domain shift*: a acurácia caiu ~8–10 pp porque o modelo treinado só em bordas perfeitas de GT estranha as micro-imperfeições do Otsu (errando principalmente garrafas transparentes). Treinar no domínio real (`pipeline_para_pipeline`) eliminou esse viés.

4. **"Por que usar `INTER_NEAREST` na máscara e `INTER_AREA`/`INTER_LINEAR` na imagem ao redimensionar para 256 px?"**
   > Interpolações suaves (`LINEAR`/`CUBIC`) criam níveis de cinza intermediários nas bordas de uma máscara binária `0/255`, distorcendo o contorno e o Código de Cadeia. `INTER_NEAREST` preserva a máscara estritamente binária; já na imagem cinza, `INTER_AREA` evita *aliasing* na redução (como nas fotos de `4080×3060` px).

5. **"Por que `gamma = 2.0` melhorou tanto o Otsu se teoricamente ele clareia a imagem?"**
   > Na nossa formulação `LUT(i) = 255 * (i/255)^(1/γ)`, `γ = 1.5–2.0` expande os tons escuros e médios. Como muitas fotos têm fundo escuro ou sombras sobre a garrafa, levantar os tons médios da garrafa aumentou a separação bimodal no histograma, fazendo o `IoU Garrafa` subir de `0.629` (`γ = 1.0`) para `0.818–0.862` (`γ = 2.0`).

6. **"Por que o YOLO às vezes atrapalhou em garrafas amassadas e como vocês resolveram?"**
   > O YOLO pré-treinado no COCO espera garrafas íntegras; quando amassadas, gerava detecções espúrias (`frisbee`, `bowl`) ou `bottle` com 25% de confiança. Restringindo o YOLO às classes-alvo (`39`/`46`) com confiança `≥ 45%` e área `≥ 3%` e acionando o **Fallback PDI Clássico (CIELAB)** nos demais casos, o `IoU Garrafa` subiu para `0.8618` sem perder a robustez do YOLO em cenas poluídas (webcam).
