# 🍌🍾 Bananas e Garrafas — Estúdio Didático de PDI

Projeto acadêmico de **Processamento Digital de Imagens (PDI)** e **Visão Computacional** desenvolvido na Universidade Federal do Maranhão (**UFMA**), voltado para a inspeção passo a passo da classificação de resíduos em duas classes:

- **Orgânico (`1`)**: Bananas
- **Reciclável (`0`)**: Garrafas plásticas PET

---

## 📁 Estrutura do Projeto

```text
├── src/
│   ├── main.py                    # Interface Tkinter (6 abas didáticas)
│   ├── estudio_pdi.py             # Interface PySide6 (Estúdio Visual + Benchmark)
│   ├── processamento.py           # Decomposição RGB/HSV e histogramas (com limiar Otsu)
│   ├── segmentacao.py             # ROI (YOLO26n + Fallback CIELAB), Otsu, Adaptativa, Watershed, GrabCut e Morfologia
│   ├── caracteristicas.py         # Bifurcação Forma/Textura: Hu, Código de Cadeia, LBP e Haralick (GLCM)
│   ├── gerar_dataset_features.py  # Geração do dataset de features (dataset/features_xy.npz)
│   ├── treinar_rf.py              # Treino Random Forest com StratifiedKFold (dataset/modelo_rf.pkl)
│   ├── validar_segmentacao.py     # Cálculo de IoU e Dice contra máscaras Ground Truth
│   ├── validacao_metricas.py      # Validação cruzada completa, matriz de confusão e importância de features
│   ├── aba_validacao.py           # Aba de Validação & Explicabilidade da interface Tkinter
│   ├── componentes.py             # Card reutilizável de imagem com zoom e inspeção de pixel
│   ├── visualizador.py            # Janela flutuante de Zoom/Pan e leitura RGB/HSV por pixel
│   └── webcam.py                  # Captura assíncrona de webcam para análise em tempo real
├── tools/
│   ├── tinder_rotulador.py        # Ferramenta de triagem e rotulagem semiautomática de máscaras
│   └── download_datasets.py       # Utilitário de download e deduplicação de imagens (icrawler)
├── dataset/                       # Imagens (organico/, reciclavel/), máscaras (masks/), features_xy.npz e modelo_rf.pkl
├── dataset_staging/               # Imagens em triagem para o rotulador
├── models/                        # Diretório auxiliar de modelos
├── yolo26n.pt                     # Detector YOLO26 Nano usado para localização de ROI
└── requirements.txt               # Dependências do projeto
```

---

## 📦 Instalação

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 🚀 Como Executar

### Estúdio Completo em Tkinter (6 abas)
```bash
python src/main.py
```

### Estúdio Visual + Benchmark em PySide6
```bash
python src/estudio_pdi.py
```

### Ferramenta de Rotulagem (Tinder Rotulador)
```bash
python tools/tinder_rotulador.py
```

### Scripts de Linha de Comando (opcional)
```bash
python src/gerar_dataset_features.py   # Extrai features das máscaras Ground Truth -> dataset/features_xy.npz
python src/treinar_rf.py               # Treina Random Forest (5-Fold) -> dataset/modelo_rf.pkl
python src/validar_segmentacao.py      # Avalia IoU e Dice das segmentações clássicas
```
