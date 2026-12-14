# Pipeline de Processamento Digital de Imagens — Bananas vs. Garrafas

Classificação binária de resíduos (`0 = Reciclável / Garrafa PET`, `1 = Orgânico / Banana`) baseada em técnicas clássicas de Processamento Digital de Imagens (PDI) e Aprendizado de Máquina clássico, com detecção de região de interesse (ROI) assistida por YOLO e fallback clássico.

```mermaid
flowchart LR
    A["1. Entrada (BGR)"] --> B["2. Detecção de ROI<br/>(YOLO + Fallback GRAY)"]
    B --> C["3. Resize Proporcional<br/>(Maior lado = 256 px)"]
    C --> D["4. Pré-processamento<br/>(GRAY → Gauss 5×5 → Gama)"]
    D --> E["5. Segmentação<br/>(Otsu + Auto-Bordas)"]
    E --> F["6. Morfologia<br/>(Fechamento 5×5 + Region Filling)"]
    F --> G1["7a. Ramo Forma (11 dims)<br/>ChainDiff + Compacidade + Solidez + AspectRatio"]
    F --> G2["7b. Ramo Textura (4 dims)<br/>Haralick GLCM sobre ROI cinza"]
    G1 --> H["8. Classificação<br/>StandardScaler + SVM (RBF)"]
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

### 4. Pré-processamento
1. **Conversão para Escala de Cinza (`GRAY`)**: descarta informação cromática na segmentação, evitando falhas em garrafas transparentes/brancas e mantendo independência de cor.
2. **Suavização Espacial**: **Filtro Gaussiano `5×5`** para atenuar ruído de alta frequência antes da limiarização.
3. **Correção Gama (`γ = 1.5` no modelo campeão; `γ = 2.0` como alternativa)**: aplica tabela de consulta `LUT(i) = 255 · (i / 255)^(1/γ)`, expandindo tons escuros/médios e aumentando a separação bimodal entre objeto e fundo.

### 5. Segmentação e Orientação da Máscara
- **Limiarização de Otsu**: calcula automaticamente o limiar global ótimo `T` que maximiza a variância inter-classe ($\sigma_B^2$) no histograma da ROI pré-processada. *(Alternativas clássicas também suportadas na bancada: Limiarização Adaptativa Gaussiana, Watershed via Distance Transform e GrabCut).*
- **Heurística `Auto (Bordas)`**: mede a fração de pixels brancos nas 4 bordas externas da máscara; se `> 50%`, inverte a máscara para garantir sempre **objeto = branco (`255`)** e **fundo = preto (`0`)**.

### 6. Pós-processamento Morfológico
1. **Fechamento Morfológico (`5×5`, elemento estruturante elíptico)**: une pequenas quebras de contorno sem achatar a curvatura característica da banana.
2. **Preenchimento de Buracos (*Region Filling*)**: extrai os contornos externos (`cv2.RETR_EXTERNAL`) e os preenche internamente (`thickness=cv2.FILLED`), eliminando buracos causados por reflexos especulares ou transparência em garrafas PET sem alterar a silhueta externa.

### 7. Bifurcação e Extração de Características (`15` dimensões no pipeline campeão)

A partir da máscara binária final e da ROI em tons de cinza (`256 px`), o fluxo se bifurca em dois ramos estritamente invariantes à escala e à rotação:

- **Ramo Forma (`forma_inv` — 11 dimensões, extraídas da máscara binária)**:
  - **Código de Cadeia — 1ª Diferença (`ChainDiff_0..7`, 8 dimensões)**: histograma da primeira diferença modular `(c[i+1] - c[i]) mod 8` do Código de Cadeia de Freeman (8 direções) do maior contorno externo, normalizado pelo total de passos (soma = `1.0`). Invariante à rotação e à escala.
  - **Compacidade (1 dimensão)**: $P^2 / A$, calculada sobre o perímetro (`cv2.arcLength`) e a área (`cv2.contourArea`) do maior contorno.
  - **Solidez (1 dimensão)**: $\text{Área} / \text{Área}(\text{ConvexHull})$ via `cv2.convexHull`, medindo concavidade (bananas curvas apresentam menor solidez que garrafas retas).
  - **Razão de Aspecto Rotacionada (1 dimensão)**: $\min(w, h) / \max(w, h)$ obtida do retângulo delimitador de área mínima (`cv2.minAreaRect`), invariante à orientação.

- **Ramo Textura (`haralick` — 4 dimensões, extraídas da ROI em cinza sobre `mask > 0`)**:
  - **Matriz de Co-ocorrência de Níveis de Cinza (GLCM)**: quantizada em `16` níveis, simétrica (`d = 1`) e **invariante à rotação** (média sobre as 4 direções `0°`, `45°`, `90°`, `135°`), contabilizando exclusivamente pares de pixels vizinhos ambos pertencentes à máscara (`mask > 0`), sem contaminação de borda.
  - **Descritores de Haralick**: `Contraste`, `Homogeneidade`, `Energia` ($\sqrt{\text{ASM}}$) e `Correlação`.

*(Descritores adicionais suportados na bancada para estudos de ablação: `LBP` uniforme invariante à rotação em 10 bins sobre a ROI cinza intacta filtrando `mask > 0` no histograma, e os `7 Momentos Invariantes de Hu` em escala logarítmica).*

### 8. Classificação e Protocolo de Validação
- **Classificador Campeão**: **SVM com kernel RBF** encapsulado em `Pipeline(StandardScaler(), SVC(kernel='rbf', class_weight='balanced'))`, com `StandardScaler` ajustado exclusivamente no conjunto de treino de cada fold (prevenção de *data leakage*). Para inferência com probabilidades em tempo real, calibrado via `CalibratedClassifierCV`. *(Alternativa nativa na bancada: `RandomForestClassifier` com 100 árvores, `max_depth=5`, `min_samples_leaf=2`, `class_weight='balanced'`).*
- **Validação**: **Stratified 5-Fold Cross-Validation** no regime `Pipeline → Pipeline` (evitando *domain shift* entre máscaras GT e máscaras reais de Otsu), avaliando IoU, Dice, Acurácia, F1-Macro, Recall (Macro e por classe), Precisão Macro (`média ± desvio padrão`) e Matriz de Confusão agregada.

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
python3 src/demo_esteira.py --roi pdi --porta auto

# 5. Reproduzir benchmarks e gráficos de defesa
python3 src/experimentos/ablativo_extratores.py
python3 src/experimentos/gerar_graficos_defesa.py
```
