# Roteiro Completo de Apresentação — Classificação Clássica de Resíduos (Bananas vs. Garrafas PET)

> **Formato**: 12 slides enxutos + 2 slides de apêndice/backup, projetados para montagem rápida em **LaTeX Beamer**, PowerPoint ou Canva.  
> **Pacing base**: **~13–15 minutos** (10–12 min de narrativa + 2–3 min de demonstração ao vivo com ESP32), com **ganchos modulares** para expandir qualquer tópico conforme o interesse da banca.  
> **Base teórica**: *Gonzalez & Woods — Processamento Digital de Imagens* (Espaço HSV, Transformação Gama, Limiarização de Otsu, Morfologia Matemática / Region Filling, Descritores Regionais e de Fronteira).

---

## Mapa Geral de Pacing

| Bloco | Slides | Tempo Alvo | Foco Principal |
| :--- | :---: | :---: | :--- |
| **1. Abertura & Retrospectiva** | 1–2 | `2 min` | Problema, restrição metodológica e evolução do caos inicial ao pipeline estruturado |
| **2. Dataset, ROI & Pré-proc** | 3–4 | `2,5 min` | Dataset (`n=569`), YOLO + Fallback PDI, Resize `512 px`, Canal `V` + Expansão Gama |
| **3. Segmentação & Morfologia** | 5 | `1,5 min` | Otsu vs. alternativas + Morfologia `11×11` + Region Filling (`IoU = 0,830`) |
| **4. Extratores & Descritores** | 6–8 | `4 min` | Clássicos (GLCM, LBP, Hu, Chain) + **Descritores Geométricos** (Solidez, Compacidade, ChainDiff) |
| **5. Escadinha Enxuta & Teto** | 9–10 | `2,5 min` | Seleção *Forward* (`6d` estável → **`13d` pico `92,08%`**) + Teto exploratório (HOG/Gabor `94,39%`) |
| **6. Hardware & Demo Ao Vivo** | 11–12 | `2,5 min` | Sistema embarcado **ESP32** (Wi-Fi AP + Fallback Serial) + Demo (`apresentacao.py`) + Conclusões |

---

## Slide 1 — Capa & O Problema
- **Tempo sugerido**: `45 s`
- **Layout**: Título centralizado + subtítulo + foto limpa lado a lado (1 garrafa PET + 1 banana da Linha 2 de `13_auditoria_imagens_melhores_piores.png`).
- **Conteúdo do Slide**:
  - **Título**: Classificação de Resíduos (Garrafas PET vs. Bananas) via PDI Clássico
  - **Subtítulo**: Da Segmentação à Seleção Enxuta de Atributos com Sistema Embarcado ESP32
  - **Restrição central**: Classificação **100% clássica** (forma + textura, sem CNNs ponta a ponta), interpretável e em tempo real.
- **Guia de Fala**:
  - *"O objetivo deste trabalho é classificar resíduos em reciclável (garrafa PET) e orgânico (banana) usando Processamento Digital de Imagens clássico — sem redes neurais classificadoras — chegando até um protótipo embarcado funcional com ESP32."*
  - **Transição**: *"Antes de mostrar o sistema final, quero contar rapidamente a retrospectiva científica de como saímos dos testes iniciais caóticos até um pipeline sólido."*

---

## Slide 2 — Retrospectiva: Do Caos Inicial à Arquitetura do Pipeline
- **Tempo sugerido**: `1 min 15 s`
- **Layout**: Fluxograma horizontal de 6 blocos no topo + 3 marcos de evolução embaixo.
- **Conteúdo do Slide**:
  - **Fluxo final**: `Entrada → ROI (YOLO + Fallback PDI) → Resize 512px + Canal V + Mediana + Gama → Otsu → Fechamento 11×11 + Region Filling → Extratores (Forma + Textura) → SVM RBF → ESP32`
  - **3 fases da jornada**:
    1. *Início exploratório*: testes sem padronização (Canal S, morfologia pesada `21×21`, Otsu mal calibrado).
    2. *Reformulação*: curadoria do dataset (`n = 569` com máscaras GT), validação cruzada (`Stratified 5-Fold CV`) e métricas de segmentação (`IoU`).
    3. *Refinamento*: descritores invariantes + seleção enxuta (`13 features`) + integração embarcada.
- **Figura sugerida**: Diagrama limpo de blocos (TikZ no LaTeX Beamer ou fluxograma simples) + opcionalmente `resultados/graficos/01_evolucao_pipelines_A_B_C.png`.
- **Guia de Fala**:
  - Mencione de forma leve e honesta o início: *"No começo eu estava testando tudo sem dominar a fundo — inclusive um Otsu meio maluco sugerido por IA e Canal S do HSV que sumia com garrafas transparentes. Quando reformulamos o dataset e passamos a medir cada etapa com IoU e validação cruzada, cada decisão passou a ter justificativa matemática."*

---

## Slide 3 — Dataset, Detecção de ROI (YOLO + Fallback PDI) e Resize `512 px`
- **Tempo sugerido**: `1 min 15 s`
- **Layout**: 2 colunas — Esquerda: tabela curta de ROI e Resize; Direita: explicação visual do Fallback PDI.
- **Conteúdo do Slide**:
  - **Dataset**: `569` imagens rotuladas com Ground Truth (após auditoria que removeu 2 outliers extremos).
  - **ROI sem classificação neural**: `YOLO26n` atua **apenas como detector de caixa** (`bottle`/`banana`, confiança `≥ 45%`, área `≥ 3%`).
  - **Fallback PDI Clássico** *(subtração da mediana das bordas + Otsu relaxado + maior contorno)*:
    - Acionado em **46,4%** do dataset (especialmente garrafas amassadas/transparentes).
    - Fundamental na **esteira ao vivo** para isolar o objeto do fundo real da sala.
  - **Resize proporcional `512 px` (`antes_seg`)**:
    - Padroniza escala física de kernels, LBP e Chain Code (`19,4 ms/img`, ~50 FPS; melhor equilíbrio entre `256 px` e `768 px`).
- **Tabela compacta para o slide**:
  | Resize (`antes_seg`) | IoU | Tempo/img | F1 (SVM) |
  | :---: | :---: | :---: | :---: |
  | `256 px` | `0,814` | `15,8 ms` | `89,05%` |
  | **`512 px`** *(escolhido)* | **`0,816`** | **`19,4 ms`** | **`89,76%`** |
  | `768 px` | `0,816` | `27,1 ms` | `88,52%` |
- **Guia de Fala**:
  - Reforce que o YOLO **nunca classifica** o objeto (só recorta a janela) e destaque que, no dataset estático com fundo liso, o YOLO sozinho e com fallback empatam, mas na demonstração ao vivo o fallback salva garrafas amassadas.

---

## Slide 4 — Pré-processamento: Canal `V` (HSV), Filtro Mediana e Expansão Gama
- **Tempo sugerido**: `1 min 15 s`
- **Layout**: Esquerda (35%): 3 bullets teóricos curtos; Direita (65%): **Figura 14**.
- **Conteúdo do Slide**:
  - **Por que Canal `V` (`max(R, G, B)`)?**
    - Desacopla luminância da crominância (*Gonzalez & Woods, Cap. 6*).
    - Canal `S` falha em garrafas PET transparentes/acromáticas (`S ≈ 0`); `V` preserva tanto a banana amarela quanto o contorno da garrafa.
  - **Filtro Mediana `5×5`**: suaviza ruído/reflexos pontuais preservando bordas antes da limiarização.
  - **Expansão Gama (`γ = 2,0`, $(i/255)^{1/\gamma}$)**: expande tons escuros e médios, criando um **vale bimodal limpo** para o Otsu (`IoU: 0,656 → 0,986` no exemplo).
- **Figura obrigatória**: [14_efeito_gama_histograma.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/14_efeito_gama_histograma.png) (`reciclavel/001502.jpg`).
- **Guia de Fala**:
  - Aponte direto para os dois histogramas da figura: *"Sem gama, o corpo escuro da garrafa fica colado no fundo e o Otsu rasga a garrafa ao meio (`IoU 0,656`). Com `γ = 2,0`, os tons médios avançam para a direita, abre-se um vale nítido, o Otsu cai no limiar 91 e a máscara sai praticamente perfeita (`IoU 0,986`)."*

---

## Slide 5 — Segmentação (Otsu) e Pós-processamento: Morfologia + Region Filling
- **Tempo sugerido**: `1 min 30 s`
- **Layout**: Topo: 2 linhas de comparação de segmentadores; Base (destaque principal): **Figura 15**.
- **Conteúdo do Slide**:
  - **Escolha do Segmentador**: **Otsu** (`~4 ms`, tempo real) venceu Adaptativa (cria buracos), Watershed (`IoU` baixo em garrafas) e GrabCut (`~1.290 ms`, inviável ao vivo).
  - **Evolução Morfológica**:
    - *Antes*: `Fechamento 21×21` inflava a silhueta e deformava a curvatura.
    - *Agora*: **`Fechamento 11×11` (escala de `512 px`) + `Region Filling`** (`RETR_EXTERNAL` + preenchimento interno) → tapa buracos internos sem engordar a fronteira externa.
  - **Resultado Global (`n = 569`)**: **`IoU = 0,8301`** (Garrafas `0,831` | Bananas `0,829`).
- **Figura obrigatória**: [15_morfologia_21_vs_5_regionfill.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/15_morfologia_21_vs_5_regionfill.png) (`reciclavel/000608.jpg`).
- **Guia de Fala**:
  - *"O `Region Filling` resolve o problema clássico de reflexos no interior da garrafa PET preenchendo os buracos internos sem deformar a borda. Com isso, a morfologia precisa apenas de um fechamento moderado (`11×11` em `512 px`), elevando o IoU dessa garrafa de `0,843` para `0,934`."*

---

## Slide 6 — Bifurcação e Panorama dos Extratores Clássicos
- **Tempo sugerido**: `1 min`
- **Layout**: Diagrama simples de bifurcação (Máscara → Forma | ROI cinza mascarada → Textura) + tabela resumo dos 4 extratores clássicos.
- **Conteúdo do Slide**:
  - **Bifurcação do Pipeline**:
    - **Ramo Forma** *(máscara binária pura)*: Descritores Geométricos (`Solidez`, `Compacidade`), **Chain Code Diferencial** e **Momentos de Hu**.
    - **Ramo Textura** *(intensidade dentro da máscara)*: **Haralick (GLCM)** e **LBP Uniforme**.
  - **Por que combinar Forma + Textura?**
    - Só Textura (`GLCM + LBP`, `14d`): `84,69% F1` (`87 erros`).
    - Textura + apenas 5 descritores geométricos (`13d`): **`90,83% F1`** (`52 erros`) → **+6,14 pp**!
- **Guia de Fala**:
  - *"Textura sozinha (GLCM + LBP) distingue bem plástico reflexivo de casca orgânica, mas estaciona em ~85%. O grande salto do projeto veio dos descritores geométricos invariantes à rotação e à escala."*

---

## Slide 7 — Descritores Geométricos I: Solidez & Compacidade
- **Tempo sugerido**: `1 min 45 s`
- **Layout**: Empilhamento vertical ou 2 blocos visuais com as figuras didáticas reais + fórmulas em LaTeX.
- **Conteúdo do Slide**:
  - **1. Solidez**: $\text{Solidez} = \dfrac{A}{A_{\text{ConvexHull}}} \in (0, 1]$
    - Analogia do elástico (*Casco Convexo*): Garrafa (`med = 0,93`) vs. Banana curva (`med = 0,64`).
    - **1 única feature** atinge **`81,69% F1`** no pipeline real!
  - **2. Compacidade**: $C = \dfrac{P^2}{A} \ge 4\pi \approx 12{,}57$
    - Área via **Teorema de Green** (`cv2.contourArea`); $P^2$ garante invariância à escala.
    - Salva **bananas retas** (Solidez alta, mas ainda finas/pontudas → Compacidade alta).
- **Figuras sugeridas** (escolha 1 ou coloque em 2 slides se quiser folga):
  - [didatico_01_solidez.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/didatico_01_solidez.png)
  - [didatico_02b_compacidade_formas.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/didatico_02b_compacidade_formas.png) *(mostra em 1 segundo o efeito das 5 formas de mesma área + serrilhado do Otsu!)*
- **Guia de Fala**:
  - Destaque como os dois se completam: *"A Solidez é nossa feature mais forte, mas falha em bananas quase retas e garrafas muito amassadas. A Compacidade entra justamente aí — e o quadrado no perímetro é o que cancela a escala."*

---

## Slide 8 — Descritores Geométricos II: Chain Code Diferencial & Poda de Redundâncias
- **Tempo sugerido**: `1 min 15 s`
- **Layout**: Esquerda (60%): **Figura Chain Code**; Direita (40%): por que `Aspect Ratio` e `Excentricidade` ficaram de fora.
- **Conteúdo do Slide**:
  - **Chain Code Diferencial (1ª Diferença de Freeman)**:
    - $\Delta c_i = (c_{i+1} - c_i) \bmod 8$ → mede *curvatura/giro* (invariante à rotação e ponto inicial).
    - Histograma normalizado (`÷ soma`) + `Resize 512 px` → invariância à escala.
    - Garrafas têm mais trechos retos (`Bin 0: 58,4% vs. 51,1%`); bananas giram mais (`Bins 1 e 7: 48,5% vs. 41,4%`); `Bins 3, 4, 5 ≈ 0%` (podados!).
  - **O que foi descartado por redundância**:
    - `Excentricidade` (`fitEllipse`): forte correlação com `Aspect Ratio` ($r = -0{,}73$) e ganho marginal negativo (`-0,38 pp`).
    - `Aspect Ratio` (`minAreaRect`): sobreposição alta entre garrafas e bananas alongadas; saiu na seleção enxuta.
- **Figura sugerida**: [didatico_05_chain_diff.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/didatico_05_chain_diff.png) *(e guarde `didatico_05b_chain_escala.png` + `didatico_03_aspect_ratio.png` no apêndice se a banca perguntar)*.
- **Guia de Fala**:
  - *"Além de incluir bons descritores, removemos o que era redundante. No Chain Code vimos que metade dos bins era praticamente zero, e a Excentricidade tinha correlação de `-0,73` com o Aspect Ratio — menos dimensões significa menos overfitting."*

---

## Slide 9 — Seleção Enxuta: A "Escadinha" Feature-a-Feature (`6d` → `13d`)
- **Tempo sugerido**: `1 min 45 s`
- **Layout**: Topo (70%): **Figura 16** em largura total; Base (30%): 2 cards de destaque (`Estabilidade 6d` vs. `Pico Enxuto 13d`).
- **Conteúdo do Slide**:
  - **Método**: *Sequential Forward Feature Selection* (`SVM RBF`, `Stratified 5-Fold CV`, `StandardScaler` dentro do fold, `n = 569`, `512 px + Fechamento 11×11 + Fill`).
  - **Dois marcos claros na curva**:
    - **Degrau 6 (`6 features` — Estabilidade Máxima)**: `Solidez + Har_Correl + ChainDiff(0,1,2) + Compacidade` → **`88,89 ± 1,80% F1`** (`63 erros`).
    - **Degrau 13 (`13 features` — Pico Enxuto Campeão)**: adiciona `LBP(2,6)`, `Har_Contraste`, `ChainDiff_7`, `Hu(1,4,5)` → **`92,08 ± 3,29% F1`** (**`45 erros`** em 569 imagens).
    - **Degraus 14–15**: saturação (`92,08%`) seguida de queda (`91,73%`) → prova experimental de parada!
- **Figura obrigatória**: [16_escadinha_selecao_enxuta.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/16_escadinha_selecao_enxuta.png).
- **Guia de Fala**:
  - *"Esse gráfico é o coração da minha escolha de modelo. Com 1 única feature (Solidez) já saímos em 81,7%. Ao somar apenas 1 textura (Correlação GLCM), saltamos +3 pp. Com 6 features atingimos o menor desvio padrão (`±1,80%`), e com 13 features chegamos ao pico de 92,08% — depois disso, adicionar mais atributos satura e começa a piorar."*

---

## Slide 10 — Experimentos Exploratórios de Teto (HOG & Gabor) & Curvas de Aprendizado
- **Tempo sugerido**: `1 min`
- **Layout**: Esquerda: tabela curta comparando Enxuto (`13d`) vs. Teto (`64d`); Direita: **Figura 12** (Curvas de Aprendizado).
- **Conteúdo do Slide**:
  - **Testes exploratórios de teto**: adicionamos **Filtros de Gabor** (textura multi-orientação/frequência) e **HOG + PCA** (gradientes locais) apenas para medir o teto de desempenho:
    | Modelo | Dim | F1-Macro | Extração | Papel no Projeto |
    | :--- | :---: | :---: | :---: | :--- |
    | **Enxuto Clássico (Escolhido)** | **`13d`** | **`92,08%`** | **`~8–9 ms`** | **100% interpretável e defensável** |
    | Campeão 2 (`+ Gabor`) | `31d` | `93,34%` | `18,6 ms` | Teste exploratório |
    | Campeão 1 (`+ Gabor + HOG PCA16`) | `64d` | `94,39%` | `21,6 ms` | Teto máximo (menor interpretabilidade) |
  - **Trade-off consciente**: perdemos apenas `~2,3 pp` frente ao teto, mas reduzimos **5× as dimensões**, cortamos o custo pela metade e mantemos domínio total de cada atributo.
  - **Curvas de Aprendizado**: o modelo clássico estabiliza rápido e com menor gap treino/validação (*baixo overfitting*).
- **Figura sugerida**: [12_curvas_aprendizado_campeoes.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/12_curvas_aprendizado_campeoes.png).
- **Guia de Fala**:
  - Seja 100% transparente (a banca respeita muito isso!): *"Também testei HOG e Gabor como experimento exploratório para saber qual seria o teto do dataset, chegando a 94,4%. Porém, eles multiplicam a dimensionalidade, exigem PCA e têm uma matemática bem mais densa que foge do meu domínio trivial hoje — por isso ficaram como referência de teto e trabalho futuro, enquanto o modelo final adotado é o enxuto de 13 features."*

---

## Slide 11 — Sistema Embarcado (ESP32) & Demonstração Ao Vivo
- **Tempo sugerido**: `2 min 30 s` (30 s de arquitetura + 2 min de demo ao vivo ou vídeo backup)
- **Layout**: Foto do hardware montado (ESP32 + LCD 16×2 + LEDs + Buzzer) + mini diagrama `PC (apresentacao.py / demo_esteira.py) --[Wi-Fi AP 192.168.4.1 | Fallback Serial]--> ESP32`.
- **Conteúdo do Slide**:
  - **Aplicação de Esteira**: `src/apresentacao.py` (interface limpa em tempo real) + `src/demo_esteira.py` (versão ultra-leve em OpenCV puro).
  - **Estabilidade Temporal**: filtro de consenso entre frames evita acionamentos falsos enquanto o objeto entra na câmera.
  - **Firmware Dual ESP32**:
    - **Wi-Fi Access Point próprio** (`EsteiraPDI` / `192.168.4.1`, envio assíncrono não-bloqueante) — zero dependência do Wi-Fi da sala.
    - **Fallback automático para Serial USB** (`115200 baud`) rodando em paralelo.
    - **Feedback físico**: LCD 16×2 (classe + confiança), LEDs de estado, trava de `2,0 s` e **melodias distintas** no buzzer (`Banana` vs. `Garrafa`).
- **Ação no Slide**: **Rodar a demonstração ao vivo** (passar 1 garrafa e 1 banana na webcam mostrando o LCD/LEDs/Buzzer reagindo — com o vídeo gravado pronto na aba ao lado caso ocorra qualquer imprevisto de luz/cabo).

---

## Slide 12 — Conclusões, Limitações & Trabalhos Futuros
- **Tempo sugerido**: `45 s`
- **Layout**: 3 colunas limpas (`Conquistas`, `Limitações Conhecidas`, `Próximos Passos`).
- **Conteúdo do Slide**:
  - **Conquistas**:
    - Pipeline PDI clássico validado (`IoU = 0,830`, **`92,08% F1`** com apenas **13 features**).
    - Protótipo físico embarcado funcionando em tempo real com **ESP32 (Wi-Fi AP + Serial)**.
  - **Limitações honestas (Auditoria do Dataset)**:
    - Casos extremos de geometria (ex.: **banana perfeitamente reta** ou **garrafa dobrada em "V"**) e garrafas muito escuras em fundo preto.
  - **Trabalhos Futuros**:
    - Aprofundar HOG/Gabor, expandir para novas classes de resíduos (latas, papelão) e embarcar atuador físico (servo/esteira motorizada) em caixa dedicada.
- **Figura opcional (pequena no canto)**: [13_auditoria_imagens_melhores_piores.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/13_auditoria_imagens_melhores_piores.png) ilustrando os casos-limite reais!

---

## Slides de Apêndice / Backup (Mostrar só se a Banca Perguntar!)

- **Apêndice A — Invariância à Escala no Chain Code & Redundância da Excentricidade**:
  - Figuras: [didatico_05b_chain_escala.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/didatico_05b_chain_escala.png) e [didatico_04_excentricidade.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/didatico_04_excentricidade.png).
- **Apêndice B — Auditoria Completa de Imagens (Erros Recorrentes vs. Protótipos)**:
  - Figura: [13_auditoria_imagens_melhores_piores.png](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/resultados/graficos/13_auditoria_imagens_melhores_piores.png).

---

## Banco Rápido de Defesa — Perguntas Prováveis da Banca

1. **"Por que usar `Stratified 5-Fold CV` e `StandardScaler` dentro do fold?"**
   - Mantém a proporção das classes em todos os folds, avalia 100% do dataset fora do treino e evita *data leakage* (a média/desvio do conjunto de teste nunca vaza para o treino do SVM).
2. **"Como a área é calculada na Compacidade e por que $P^2/A$ em vez de $P/A$?"**
   - A área é calculada via **Teorema de Green** (integral de linha discreta / fórmula do cadarço em `cv2.contourArea`). Elevar $P$ ao quadrado torna o descritor adimensional e invariante à escala ($P \propto s$, $A \propto s^2 \Rightarrow P^2/A$ cancela $s^2$).
3. **"Por que o LBP entrou junto com o GLCM em vez de usar só GLCM?"**
   - O LBP compara apenas se vizinhos são `≥` ou `<` que o centro, sendo **invariante a mudanças monotônicas de iluminação**. No GLCM, `Contraste` e `Homogeneidade` são fortemente correlacionados entre si, enquanto `Correlação` é normalizada por $\sigma_x\sigma_y$ e complementa diretamente o LBP.
4. **"Como o Otsu sabe se o objeto é mais claro ou mais escuro que o fundo?"**
   - Pela heurística **`Auto (Bordas)`**: inspecionamos a moldura externa da ROI (que tem 10% de *padding*); se > 50% da borda sair branca, assumimos inversão e aplicamos `bitwise_not`. *(Limitação conhecida: falha se o objeto encostar em mais da metade da moldura.)*
5. **"Por que o `Region Filling` não fecha buracos abertos na borda?"**
   - Porque ele preenche apenas componentes conexos de fundo **totalmente cercados** pela fronteira externa (`RETR_EXTERNAL` + `FILLED`). Pequenas falhas abertas na silhueta externa são tratadas antes pelo `Fechamento 11×11`.
6. **"Se você tiver que explicar HOG e Gabor em 2 frases?"**
   - **HOG**: divide a imagem em células e contabiliza as orientações locais dos gradientes de borda (ótimo para detalhes finos, mas gera centenas de dimensões e exige PCA). **Gabor**: banco de filtros senoidais em múltiplas orientações e frequências que mede em qual direção e escala a textura oscila.
