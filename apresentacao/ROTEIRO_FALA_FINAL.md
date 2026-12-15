# Roteiro de Fala — Apresentação Final `Bananas X Garrafas` (PDI / UFMA)

> **Tempo estimado:** ~15 a 18 minutos (ritmo natural de conversa, sem leitura de slide).  
> **Par real conectado em toda a parte técnica:** Garrafa PET **`002133.jpg`** vs. Banana **`002110.jpg`** (Slides 20, 21, 22, 23, 26 e 27).

---

## Mini-Glossário de Bolso (Métricas Usadas nos Slides)

- **Acurácia (`92,97%`):** de todas as 569 imagens testadas, quantas o modelo acertou no total (`529 / 569`).
- **Precisão (`93,02%`):** quando o modelo diz que é "Garrafa PET" ou "Banana", qual a chance dele estar certo naquele chute.
- **Recall PET (`94,11%`) / Recall Banana (`91,82%`):** de todas as garrafas reais (`288`), ele pegou `271`; de todas as bananas reais (`281`), ele pegou `258`. *(Mostra se o sistema está "deixando passar" alguma classe).*
- **Erros (`7,03%`):** apenas `40` erros em `569` fotos (`17` garrafas viraram banana e `23` bananas viraram garrafa).
- **IoU (*Intersection over Union* — `0,8155`):** mede o quanto a máscara segmentada pelo nosso algoritmo sobrepõe a máscara ideal desenhada à mão (*Ground Truth*), de `0` a `1`.
- **Matriz de Confusão:** tabela `2×2` mostrando acertos na diagonal principal (`271` PET, `258` Bananas) e os erros cruzados fora dela (`17` e `23`).

---

## Roteiro Slide a Slide (`1 / 31` até `31 / 31` + Anexos)

### Slide 1 — Capa
- **Fala:** "Bom dia/boa tarde, professor. Meu nome é Lucas e hoje vou apresentar o projeto **Bananas X Garrafas**, um separador inteligente de resíduos entre orgânico e reciclável aplicado em tempo real para a disciplina de Processamento Digital de Imagens."

### Slide 2 — Jornada do Projeto
- **Fala (rápido, ~20s):** "Antes de mostrar o pipeline final, um resumo rápido da evolução: comecei de forma exploratória usando o canal S do HSV e dezenas de descritores misturados sem máscara. Quando estruturei o projeto cientificamente — trocando para o Canal V, isolando a máscara com Otsu e organizando a validação — o sistema ganhou consistência. Depois veio o refinamento até chegarmos ao modelo enxuto de 13 atributos rodando no ESP32."

### Slide 3 — Dataset Rotulado (`n = 569`)
- **Fala:** "Montei uma base própria balanceada com **569 imagens** e suas máscaras *Ground Truth* feitas à mão: **288 garrafas PET (50,6%)** e **281 bananas (49,4%)**, misturando imagens da internet, fundo controlado e fotos tiradas por mim na bancada para variar bastante ângulo, sombra e fundo."

### Slide 4 — Recorte de ROI (Região de Interesse)
- **Fala:** "Na entrada, uso o YOLO **apenas para recortar a caixa do objeto**, ele nunca classifica nada. Na webcam aberta, isso descarta de 85% a 90% de fundo que só atrapalharia o limiar de Otsu. Mesmo no dataset já mais enquadrado, usar o recorte de ROI subiu a acurácia de **92,45% para 92,97%**."
- *(Se o professor perguntar e se o YOLO falhar na webcam?)* $\to$ "Implementei um fallback 100% clássico de PDI baseado na cor mediana das bordas — posso mostrar no Anexo A ao final."

### Slide 5 — Pré-processamento I: Resize Proporcional (`512 px`)
- **Fala:** "Antes de segmentar, redimensiono a ROI mantendo a proporção com o maior lado em **512 pixels**. Como nosso dataset mistura resoluções diferentes, isso garante que um kernel `5×5` e o passo de 1 pixel do LBP tenham sempre o mesmo tamanho físico em todas as fotos, levando só ~19 ms."

### Slide 6 — Pré-processamento II: Por que HSV (Canal `V`) e não Gray?
- **Fala:** "Aqui está o porquê de eu ter abandonado tons de cinza e o canal S. O canal S apaga partes neutras ou brancas/transparentes da garrafa. Já o **Gray** faz média ponderada RGB e comprime tons coloridos escuros para a esquerda, perto do fundo: olha nessa banana `002085.jpg`, o Otsu no Gray deu só **IoU 0,34** e perdeu metade da casca. O **Canal V** pega o máximo entre R, G e B, preservando o brilho e subindo o IoU para **0,78**."

### Slide 7 — Pré-processamento III: Suavização (`Mediana 5×5` vs. Alternativas)
- **Fala:** "Testei três filtros `5×5` medindo tanto a qualidade quanto o tempo real em `512 px`. O Gaussiano é super rápido (`0,05 ms`), mas borra as bordas finas. O Bilateral consegue `+0,53 pp` a mais (`93,50%`), custando `1,98 ms`. Também testei a ideia de treinar com Bilateral e rodar Mediana na inferência, e caiu para `92,62%` por *mismatch* entre treino e teste. Por isso mantive a **Mediana `5×5`** dos dois lados: preserva bordas rígidas da garrafa em apenas `1 ms` e entrega **92,97%**."

### Slide 8 — Pré-processamento IV: Expansão Gama (`γ = 2,0`)
- **Fala:** "Mesmo no Canal V, algumas garrafas transparentes ficam com brilho muito baixo, colado no fundo escuro do histograma (`IoU 0,656` no exemplo). Aplicando a expansão Gama com `γ = 2,0` ($s = 255 \cdot (r/255)^{0{,}5}$), a curva puxa os tons baixos do objeto para a direita, abre um vale bimodal limpo e o mesmo limiar de Otsu sobe o IoU de **0,656 para 0,986**."

### Slide 9 — Segmentação: Comparativo dos 4 Métodos Testados
- **Fala:** "Para segmentar, o Otsu funcionou bem no início, mas quando entraram fotos mais difíceis testei outras três técnicas clássicas: Binarização Adaptativa, Watershed e GrabCut. Como dá para ver nessa garrafa limpa (`000610.jpg`), a Adaptativa fragmenta só nas bordas (`IoU 0,26`), o Watershed vaza por reflexos (`IoU 0,64`), e o GrabCut tem ótimo recorte (`0,96`), mas leva **~185 ms** — inviável na esteira. Voltei para o **Otsu** porque entrega `0,92` de IoU em menos de `1 ms`."

### Slide 10 — Refinamento da Máscara I: Morfologia & Region Filling
- **Fala:** "O problema do Otsu em garrafas transparentes são os pequenos buracos internos causados por reflexos especulares. Testei diferentes tamanhos de kernel de **Fechamento + Region Filling** (sem augmentation para comparar puro): acima de `5×5`, o IoU até sobe um pouco, mas o fechamento grosso arredonda a ponta da banana e o gargalo da garrafa, aumentando a variância e derrubando a acurácia. O **Fechamento `5×5` + Region Filling** deu o melhor equilíbrio: **92,97%** de acurácia com apenas **7,03%** de erro."

### Slide 11 — Refinamento da Máscara II: Resultado Visual
- **Fala:** "Na prática (`000608.jpg`): um fechamento gigante `21×21` 'engorda' o contorno externo da garrafa, enquanto o **`5×5` + Region Filling** fecha apenas as pequenas brechas na borda e preenche o interior inteiro mantendo a silhueta fiel."

### Slide 12 — Bifurcação I: Arquitetura Forma vs. Textura
- **Fala:** "Aqui eu justifico por que dividi o pipeline em dois ramos após a segmentação: um para **Forma** (usando só a máscara binária) e outro para **Textura** (usando a imagem cinza mascarada). Usando só textura com máscara, a acurácia cai para **72,76%**. Usando só forma, chega a **89,11%**. Quando juntamos os dois ramos, o classificador salta para **92,97%** — reduzindo os erros para menos de um quarto do que textura sozinha cometia."

### Slide 13 — Bifurcação II: O que Entra em Cada Ramo
- **Fala:** "Visualmente é isso que cada ramo enxerga: a mesma entrada entra na esquerda; no meio sai a silhueta branca pura para geometria; e na direita sai a textura interna livre de qualquer fundo para Haralick e LBP."

### Slide 14 — Panorama dos Extratores Utilizados
- **Fala:** "Esse é o mapa dos 6 descritores que compõem o nosso modelo final: 4 de Forma (Solidez, Compacidade, Chain Code Diferencial e Momentos de Hu) e 2 de Textura (GLCM e LBP Uniforme). Vamos ver cada um com exemplo."

### Slide 15 — Descritor de Forma 1: Solidez
- **Fala:** "A **Solidez** divide a área do objeto pela área do seu casco convexo — imagine esticar um elástico ao redor da forma. Na garrafa PET o elástico cola no corpo, então a Solidez fica perto de **0,93**. Na banana curva, o elástico cria aquela 'barriga' vazia na concavidade, derrubando a mediana para **0,64**."

### Slide 16 — Descritor de Forma 2: Compacidade
- **Fala:** "E quando a banana é bem reta? Aí a Solidez não pega sozinha porque ela preenche o elástico. Entra a **Compacidade** ($P^2/A$), que cresce conforme o objeto fica fino e alongado. Enquanto um círculo perfeito vale ~14 e a silhueta da garrafa vale **20,3** (`P=443 px`), o retângulo que simula uma banana reta sobe para **28,4** (`P=530 px`), e a banana curva sobe para **53,3**."

### Slide 17 — Descritor de Forma 3: Chain Code Diferencial
- **Fala:** "Para medir a curvatura local do contorno independente da rotação da foto, uso o **Chain Code Diferencial** — como uma formiguinha caminhando pela borda e anotando o quanto ela *virou* de um passo para o outro (`0°`, `+45°`, `-45°`, `+90°`). Nessa comparação real, a garrafa reta passa **81,6%** dos passos em linha reta (`0°`), enquanto a banana curva tem menos passos retos (**43,2%**) e muito mais desvios suaves de `+45°` e `-45°` (~**27%** cada)."

### Slide 18 — Descritor de Forma 4: Momentos de Hu (Conceito e Poda)
- **Fala:** "Os **Momentos de Hu** são 7 números extraídos da distribuição de massa da silhueta que permanecem constantes mesmo se o objeto mudar de **posição (translação), tamanho (escala) ou rotação**.
- **Explicação simples dos 3 escolhidos:** o **`Hu_1`** (2ª ordem) mede o quão espalhada a silhueta é em torno do centro; o **`Hu_4` e o `Hu_5`** (3ª ordem) medem a **assimetria** da forma — ou seja, quanto a silhueta entorta para um lado só, como uma banana em arco. Descartei os outros 4 porque `Hu_2`, `Hu_3` e `Hu_6` eram redundantes e o `Hu_7` variava demais com qualquer serrilhado do Otsu."

### Slide 19 — Momentos de Hu na Prática
- **Fala:** "Aqui na prática no dataset: no `Hu_1` garrafas e bananas até se encostam um pouco, mas nos momentos de assimetria (`Hu_4` e `Hu_5`) as distribuições já se separam claramente pela curvatura assimétrica da banana."

### Slide 20 — Textura 1A: GLCM — Matriz Real PET vs. Banana
- **Fala:** "Partindo para textura, o primeiro descritor é o **GLCM (Haralick)**, usando exatamente o mesmo par real (`002133.jpg` PET e `002110.jpg` Banana). A matriz conta quantas vezes um pixel de tom `i` aparece vizinho de um pixel de tom `j` dentro da máscara. Olhem a diferença visual: na garrafa PET, **96,2%** dos pares caem bem na **diagonal principal** (vizinhos de mesmo tom, superfície uniforme). Na banana cheia de pintas escuras, **16,3%** dos pares escapam para **fora da diagonal**, indicando saltos de intensidade."

### Slide 21 — Textura 1B: GLCM — Análise das 4 Features no Mesmo Par
- **Fala:** "Dessa matriz real extraímos 4 medidas, das quais 2 entraram no modelo final:
  - **Contraste** (mede saltos fora da diagonal): na banana dá **1,401** contra **0,594** no PET, justamente pelas pintas da casca.
  - **Correlação** (mede continuidade linear de tons ao longo da superfície): **0,938** na banana vs. **0,773** no PET.
  - Homogeneidade (`0,883` vs. `0,695`) e Energia (`0,671` vs. `0,162`) resumem a concentração na diagonal."

### Slide 22 — Textura 2A: LBP Uniforme — Passo a Passo Real (LEITURA DETALHADA)
- **Fala:** "Para complementar o GLCM sem depender da iluminação da sala, usamos o **LBP Uniforme (*Local Binary Patterns*)**, olhando janelas minúsculas `3×3` no **mesmo par real**.
  1. **Passo 1 (Comparação):** pegamos um pixel real — na garrafa PET o centro vale `113`, na banana `144`. Todo vizinho `>= C` vira bit **`1`**, e menor vira **`0`**. Lendo em sentido horário sai o código binário `00111100` na garrafa e `10001111` na banana.
  2. **Passo 2 (Código decimal):** multiplicamos cada bit `1` pelos pesos das potências de 2 (`1, 2, 4, 8, 16, 32, 64, 128`) e somamos: `4+8+16+32 = 60` na garrafa e `241` na banana.
  3. **Por que é *Uniforme* e gera 10 bins?** Olhando o anel de 8 bits em círculo, quase todas as microbordas reais têm **no máximo 2 trocas** entre `0` e `1` (como um bloco só de `1`s seguido de `0`s). No LBP uniforme invariante à rotação (`P=8`), agrupamos esses padrões limpos pelo número de bits `1` (de `0` a `8`) — são **9 bins uniformes** — mais **1 bin final (Bin 9)** que junta todo o resto considerado ruído não-uniforme (`> 2` transições). Total: **10 bins** estáveis e imunes a variações globais de brilho."

### Slide 23 — Textura 2B: LBP na Prática (Mapas e Histograma Real)
- **Fala:** "Aqui está a saída real desse processo no mesmo par `002133.jpg` e `002110.jpg`: à esquerda o mapa de microtextura pintado só dentro da máscara, e à direita a distribuição nos **10 bins** (`Bin 0` a `Bin 9`). A busca automática selecionou exatamente o **`Bin 2`** e o **`Bin 6`**, onde há contraste consistente entre a microtextura da casca e a da garrafa no dataset inteiro."

### Slide 24 — Nem Tudo Ajuda: Atributos Testados e Descartados
- **Fala:** "Antes da seleção final, testei também **Excentricidade** e **Aspect Ratio**. Como dá para ver no gráfico, eles têm correlação de `-0,73` e repetem a informação que Compacidade e Solidez já trazem. Incluir Excentricidade piora para `92,80%`, incluir os bins zerados `3–5` do Chain Code não ajuda nada (`92,97%`), e Aspect Ratio muda em apenas 1 imagem no dataset todo — então podei os redundantes para manter o modelo enxuto."

### Slide 25 — Seleção Enxuta: A "Escadinha" em Acurácia (`%`)
- **Fala:** "Essa escadinha resume a busca gulosa (*Sequential Forward Selection*) dentro dos atributos candidatos: começando com Solidez (`81,7%`), cada novo atributo trazido pelos ramos de Forma e Textura vai empurrando a acurácia em *5-Fold CV* para cima até atingir o pico enxuto com **13 features (`92,97%`)**, onde o degrau 14 (`Har_Homog`) já estagna."

### Slide 26 — Na Prática: Exemplo Numérico das 13 Features Extraídas
- **Fala:** "Para não ficar abstrato, aqui está o **vetor numérico real de 13 posições** que entra no classificador para o nosso mesmo par `002133.jpg` vs. `002110.jpg`:
  - **Solidez:** PET `0,914` vs. Banana `0,577`.
  - **Compacidade:** PET `26,39` vs. Banana `41,30`.
  - **Momento `Hu_5`:** reparem que na garrafa deu **`+21,92`** e na banana **`-19,28`** — sinais opostos refletindo a curvatura assimétrica.
  - **GLCM Contraste:** PET `0,594` vs. Banana `1,401` pelas pintas da casca.
  São esses 13 números normalizados que o classificador recebe."

### Slide 27 — Como o SVM (Kernel RBF) Separa as Duas Classes
- **Fala:** "Mas como o SVM separa esses 13 números? Para visualizar as **569 imagens**, projetei as 13 features nas 2 direções principais (PCA 2D) e marquei com estrela onde caem exatamente os dois exemplos do slide anterior. Se usássemos uma reta simples, muitas garrafas amassadas e bananas retas ficariam do lado errado. O **Kernel RBF (*Radial Basis Function*)** mede proximidade no espaço 13D e desenha uma **fronteira curva e flexível**, abraçando cada nuvem de pontos e separando os dois grupos com **92,97%** no espaço completo."

### Slide 28 — Classificadores & Validação Cruzada
- **Fala:** "Para validar honestamente sem vazamento de dados, usei **5-Fold Cross-Validation estratificado** (`80%` treino / `20%` validação por fold) e apliquei *Data Augmentation* fotométrico (variações de brilho/contraste) **apenas no treino**. Comparamos o **Random Forest** (200 árvores, chegou a `90,51%`) contra o **SVM RBF** (`92,97%`). O augmentation reduziu a variância (`±2,88 → ±2,77`) e subiu o Recall de Bananas em `+2,50 pp`, equilibrando as duas classes."

### Slide 29 — Hardware Embarcado (ESP32) & Demonstração Ao Vivo
- **Fala:** "Na ponta final, o sistema roda ao vivo em webcam no PC e envia o resultado por **Wi-Fi** (com fallback via Serial USB) para o **ESP32** aqui montado na protoboard — exibindo a classe e confiança no LCD `16×2` (`ESTEIRA PRONTA`), acendendo os LEDs indicativos e acionando o buzzer."

### Slide 30 — Resultados Consolidados (SVM — 13 Features)
- **Fala:** "Em resumo, o modelo final com apenas 13 descritores clássicos alcançou **92,97% de acurácia**, **93,02% de precisão**, **94,11% de Recall em garrafas PET** (`271/288`) e **91,82% de Recall em bananas** (`258/281`) — errando apenas **7,03%** (`40` de `569` fotos)."

### Slide 31 — Obrigado!
- **Fala:** "Obrigado pela atenção! Agora estou à disposição para perguntas e para a demonstração ao vivo no ESP32."

---

## Respostas Rápidas para Perguntas Prováveis (Anexos A, B, C e Perguntas Técnicas)

- **"E se o YOLO falhar na webcam?" $\to$ Ir para Anexo A:**
  - "No modo híbrido, quando o YOLO não detecta em cenários atípicos, aciona um fallback 100% clássico que estima a cor mediana das bordas, segmenta por diferença de cor + Otsu e recorta o maior contorno. Sozinho ele ainda atinge **92,09%** de acurácia."
- **"Por que o degrau 10 (`ChainDiff_7`) ficou se a escadinha parecia reta ali?" $\to$ Ir para Anexo B:**
  - "Porque na ablação (`13d` vs. `12d` sem `ChainDiff_7`), removê-lo faz a acurácia cair nos dois regimes: de **92,97% para 92,62%** sem augmentation e para **92,80%** com augmentation — ele atua em sinergia com os outros giros."
- **"Quais casos o modelo ainda erra?" $\to$ Ir para Anexo C:**
  - "Aqui na auditoria das 569 imagens: os casos de acerto com 100% de confiança são silhuetas bem separadas; os poucos erros difíceis acontecem quando garrafas muito amassadas ou escuras perdem parte do contorno no Otsu ou imitam o formato curvo."
- **"Por que você usou `Mediana 5×5` se `Bilateral 5×5` deu `93,50%`?"**
  - "O Bilateral deu `+0,53 pp` (apenas 3 imagens a mais em 569) custando o dobro do tempo de filtragem (`1,98 ms` vs `1,02 ms`), enquanto a Mediana já entrega `92,97%` com menor variância (`±2,88` vs `±2,96`). E como o teste cruzado provou que não podemos misturar filtros entre treino e inferência, mantivemos a Mediana ponta a ponta."
- **"Por que `Fechamento 5×5` se `15×15` tinha IoU maior (`0,8369` vs. `0,8155`)?"**
  - "Porque `IoU` mede sobreposição de área bruta: kernels muito grandes tampam falhas grandes, mas arredondam e engrossam as pontas, destruindo detalhes de Chain Code e Compacidade e derrubando a acurácia com alta variância (`±4,43%`). Já o `5×5` limpa ruído fino e preserva a geometria para o classificador."
