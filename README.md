# Pipeline de Processamento Digital de Imagens — Bananas vs. Garrafas

Classificação binária de resíduos (`0 = Reciclável / Garrafa PET`, `1 = Orgânico / Banana`) baseada em técnicas clássicas de Processamento Digital de Imagens (PDI) e Aprendizado de Máquina clássico, com detecção de região de interesse (ROI) assistida por YOLO e fallback clássico.

```mermaid
flowchart LR
    A["1. Entrada (BGR)"] --> B["2. Detecção de ROI<br/>(YOLO + Fallback PDI)"]
    B --> C["3. Resize Proporcional<br/>(Maior lado = 256 px)"]
    C --> D["4. Pré-processamento<br/>(Canal V HSV → Mediana 5×5 → Gama)"]
    D --> E["5. Segmentação<br/>(Otsu + Auto-Bordas)"]
    E --> F["6. Morfologia<br/>(Fechamento 5×5 + Region Filling)"]
    F --> G1["7a. Ramo Forma (Atômico)<br/>Solidez + Compacidade + AspectRatio + ChainInv + Hu"]
    F --> G2["7b. Ramo Textura & Estrutura<br/>Haralick GLCM + Gabor + LBP_ROI + HOG (PCA16)"]
    G1 --> H["8. Classificação<br/>StandardScaler + SVM (RBF) / RF"]
    G2 --> H
    H --> I["9. Saída<br/>Classe + Confiança (%) → Tela / ESP Serial"]
```

---

## Etapas do Pipeline em Detalhes

### 1. Aquisição / Entrada
- Recebe uma imagem colorida no espaço **BGR** (dataset estático em resoluções variadas, de `~600×400` até `4080×3060`, ou frames de webcam `640×480` em tempo real).

### 2. Detecção e Recorte da ROI (Região de Interesse)
- **Primário (`YOLO + Fallback PDI`)**: executa `yolo26n.pt` aceitando exclusivamente caixas das classes-alvo (`39 = bottle`, `46 = banana`) com confiança `≥ 45%` e área relativa `≥ 3%` da imagem.
- **Fallback Clássico (`GRAY`)**: quando o YOLO não encontra nenhuma classe-alvo com confiança suficiente (caso frequente em garrafas muito amassadas ou cascas de banana) — ou no modo leve sem PyTorch — estima a ROI por contraste de intensidade em **tons de cinza (`GRAY`)** (distância absoluta em relação à mediana das bordas, seguida de Gaussiano `5×5`, Otsu relaxado a `65%`, morfologia e maior contorno externo).
- Aplica **padding de 10%** ao redor da caixa delimitadora antes do recorte da ROI.

### 3. Normalização de Escala (Resize Proporcional)
- Redimensiona a ROI **antes da segmentação e morfologia**, fixando o **maior lado em `256 px`** e preservando integralmente a razão de aspecto (*aspect ratio*), sem achatar para quadrado.
- **Interpolação**:
  - Imagem (`BGR`/`GRAY`): `cv2.INTER_AREA` ao reduzir (evita *aliasing* em fotos de alta resolução) e `cv2.INTER_LINEAR` ao ampliar.
  - Máscaras binárias (quando redimensionadas ou reprojetadas para avaliação de IoU/Dice): obrigatoriamente `cv2.INTER_NEAREST`, mantendo exclusivamente valores `0` e `255`.
- Garante escala física constante para os kernels espaciais, morfológicos e descritores de textura/forma.

### 4. Pré-processamento (Padrão Oficial: Canal V do HSV)
1. **Extração do Canal `V` (*Value* do espaço HSV)**: $V = \max(R, G, B)$ preserva o contraste máximo tanto de garrafas coloridas/transparentes quanto de bananas maduras ou manchadas sobre o fundo escuro, superando o `GRAY` tradicional em IoU (`~0,80–0,82`) e F1-Macro.
2. **Suavização Espacial**: **Filtro da Mediana `5×5`** (preserva bordas do contorno sem borramento) ou **Gaussiano `5×5`** para atenuar ruído antes da limiarização.
3. **Correção Gama (`γ = 1.5` no Campeão 1; `γ = 2.0` nos demais sabores)**: aplica tabela de consulta `LUT(i) = 255 · (i / 255)^(1/γ)`, expandindo tons escuros/médios e aumentando a separação bimodal entre objeto e fundo.

### 5. Segmentação e Orientação da Máscara
- **Limiarização de Otsu**: calcula automaticamente o limiar global ótimo `T` que maximiza a variância inter-classe ($\sigma_B^2$) no histograma da ROI pré-processada. *(Alternativas clássicas também suportadas na bancada: Limiarização Adaptativa Gaussiana, Watershed via Distance Transform e GrabCut).*
- **Heurística `Auto (Bordas)`**: mede a fração de pixels brancos nas 4 bordas externas da máscara; se `> 50%`, inverte a máscara para garantir sempre **objeto = branco (`255`)** e **fundo = preto (`0`)**.

### 6. Pós-processamento Morfológico
1. **Fechamento Morfológico (`5×5`, elemento estruturante elíptico)**: une pequenas quebras de contorno sem achatar a curvatura característica da banana.
2. **Preenchimento de Buracos (*Region Filling*)**: extrai os contornos externos (`cv2.RETR_EXTERNAL`) e os preenche internamente (`thickness=cv2.FILLED`), eliminando buracos causados por reflexos especulares ou transparência em garrafas PET sem alterar a silhueta externa.

### 7. Bifurcação e Extração de Características (Descritores Atômicos)

A partir da máscara binária final e da ROI em tons de cinza (`256 px`), o fluxo se bifurca em descritores modulares (selecionáveis individualmente em `src/core/caracteristicas.py`):

- **Ramo Forma (extraídos da máscara binária — 100% invariantes à escala e rotação)**:
  - **`solidez` (1 dim)**: $\text{Área} / \text{Área}(\text{ConvexHull})$ — descritor individual mais discriminativo (garrafas convexas vs. bananas/cascas côncavas).
  - **`compacidade` (1 dim)**: $P^2 / A$ sobre o maior contorno externo.
  - **`aspect_ratio` (1 dim)**: $\min(w, h) / \max(w, h)$ via `cv2.minAreaRect`.
  - **`chain_inv` (8 dims)**: histograma normalizado da 1ª diferença modular `(c[i+1] - c[i]) mod 8` do Código de Cadeia de Freeman.
  - **`hu` (7 dims)**: 7 Momentos Invariantes de Hu em escala logarítmica.
  - *(Experimentais adicionais na bancada: `excentricidade` [1d] e `fourier` [12d]).*

- **Ramo Textura & Estrutura Interna (extraídos da ROI em cinza)**:
  - **`haralick` (4 dims)**: GLCM quantizada em `16` níveis, simétrica (`d = 1`) e invariante à rotação (média em `0°`, `45°`, `90°`, `135°`) estritamente dentro de `mask > 0` (`Contraste`, `Homogeneidade`, `Energia`, `Correlação`).
  - **`gabor` (16 dims)**: banco de 8 filtros de Gabor em quadratura (`4 orientações × 2 frequências`), extraindo média e desvio padrão da magnitude dentro de `mask > 0`.
  - **`lbp_roi` (10 dims)**: LBP uniforme invariante à rotação sobre a ROI cinza intacta filtrando `mask > 0` no histograma.
  - **`hog` (324 dims → `PCA 16` dentro do fold)**: *Histogram of Oriented Gradients* sobre ROI `64×64` (`16×16` cell, `2×2` block, `9` orientações) para capturar estrutura interna (gargalo, tampa, anéis).

### 8. Classificação, Anti-Distratores e os 4 Sabores Oficiais

Todos os 4 sabores oficiais (`src/esteira/presets.py`, salvos em `dataset/modelos_demo/*.pkl`) são treinados no padrão **Canal V (HSV) + Otsu** com **Data Augmentation fotométrico (`n_aug = 3`: brilho, contraste, gama e ruído leve)** e **filtro anti-distrator (`IoU ≥ 0,25`) aplicados estritamente no conjunto de treino** (validação Stratified 5-Fold CV 100% pura sobre **571 imagens pareadas** — 290 Garrafas, 281 Bananas):

| Sabor Oficial (chave `--preset`) | Categoria | Pré-proc (Canal V + Otsu) | Extratores (Dims efetivas) | Classificador | Acurácia CV | F1-Macro CV |
|---|---|---|---|---|---:|---:|
| **`campeao_completo_svm`** *(padrão `modelo_pdi.pkl`)* | 🏆 Campeão 1 | Mediana `5×5`, `γ=1.5` | `Haralick + Gabor + LBP_ROI + Solidez + Compacidade + AspectRatio + ChainInv + Hu + HOG(PCA16)` (**64d**) | SVM RBF (`C=1.0, γ=0.01`) | **94,40%** | **94,39%** |
| **`campeao_enxuto_svm`** | 🥈 Campeão 2 | Mediana `5×5`, `γ=2.0` | `Solidez + Compacidade + AspectRatio + ChainInv + Haralick + Gabor` (**31d**, 100% inv. rotação) | SVM RBF (`C=1.0, scale`) | **93,17%** | **93,16%** |
| **`classico_glcm_hu_svm`** | 📐 Clássico 1 | Mediana `5×5`, `γ=2.0` | `Haralick + Hu + Solidez + Compacidade + AspectRatio + ChainInv` (**22d**) | SVM RBF (`C=1.0, scale`) | 88,97% | 88,95% |
| **`classico_forma_lbp_rf`** | 🔬 Clássico 2 | Gaussiano `5×5`, `γ=2.0` | `Solidez + Compacidade + AspectRatio + ChainInv + LBP_ROI` (**21d**) | Random Forest (200 árv.) | 89,15% | 89,11% |

### 9. Saída e Atuação em Tempo Real
- **Saída**: classe predita (`Garrafa (0)` ou `Banana (1)`) acompanhada da confiança percentual (`0–100%`), suavizada por média móvel de `5` frames no modo contínuo de esteira (com detecção de esteira vazia para cobertura `< 2%` ou `> 88%`).
- **Interface com Hardware**: envia comandos pela porta Serial USB (`115200 baud`) no formato `B:<conf>\n`, `G:<conf>\n` ou `WAIT\n` para acionamento de LEDs indicadores e exibição da classe/confiança em display LCD `16×2` I2C via ESP32/ESP8266.

---

## Arquitetura Modular do Repositório

```text
├── src/
│   ├── core/               # Núcleo de PDI e validação (processamento, segmentação, características, métricas)
│   ├── esteira/            # Motor de tempo real (presets, câmera, Serial ESP32, estabilidade temporal, HUD OpenCV)
│   ├── ui/                 # Interface PySide6 modular (Estúdio PDI + Modo Apresentação acadêmico)
│   ├── experimentos/       # Scripts reprodutíveis de benchmark, ablação e geração de gráficos
│   ├── estudio_pdi.py      # Atalho CLI → Estúdio Visual PDI
│   ├── apresentacao.py     # Atalho CLI → Modo Apresentação (tela limpa para projeção)
│   └── demo_esteira.py     # Atalho CLI → Plano B Ultra-Leve (OpenCV puro, sem PySide6)
├── tools/                  # Ferramentas de coleta e rotulagem do dataset (Tinder Rotulador, CLIP, máscaras)
├── hardware/               # Firmware Arduino/ESP32 da esteira e esquema de ligações
├── docs/                   # Relatórios técnicos e registros de experimentos
├── dataset/                # Imagens, máscaras GT e modelos treinados (.pkl)
└── resultados/             # CSVs, JSONs, gráficos 300 DPI e roteiro de defesa
```

---

## Como Executar

```bash
# 1. Instalar dependências (ambiente completo) ou modo ultra-leve (esteira sem PyTorch/PySide6)
pip install -r requirements.txt
# pip install -r requirements_lite.txt

# 2. Modo Apresentação (tela limpa acadêmica para projetor/defesa — atalhos: F11, H, Espaço, R, W)
python3 -m src.apresentacao
# ou direto em tela cheia iniciando a câmera automaticamente:
python3 src/apresentacao.py --fullscreen --auto

# 3. Estúdio Visual PDI (bancada interativa completa + benchmark + aba Esteira)
python3 src/estudio_pdi.py

# 4. Plano B Ultra-Leve da Esteira (OpenCV puro, ~120 MB RAM)
python3 src/demo_esteira.py --preset campeao_completo_svm --roi pdi --porta auto
# ou re-treinar os 4 sabores oficiais em dataset/modelos_demo/:
python3 src/demo_esteira.py --treinar-presets

# 5. Reproduzir benchmarks e gráficos de defesa
python3 src/experimentos/ablativo_extratores.py
python3 src/experimentos/gerar_graficos_defesa.py
```
