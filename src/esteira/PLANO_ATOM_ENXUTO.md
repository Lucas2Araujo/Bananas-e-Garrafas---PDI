# Plano de Implementação — Plano B (Intel Atom 2 GB / Esteira Enxuta)

> **Objetivo**: Atualizar o motor da esteira em `src/esteira/` (`src/demo_esteira.py` / build `tools/build_atom.py`) para incluir os **2 novos modelos enxutos 100% clássicos** (`Enxuto 13d` e `Estável 6d`) ao lado do **Teto (`Campeão 1 — HOG + Gabor`)**, calibrando o resize e o kernel morfológico para manter alto FPS em hardware limitado (Intel Atom 2 GB RAM).

---

## 1. Tabela de Kernels Morfológicos Calibrados por Resolução (`+ Region Filling`)

Resultados empíricos medidos no dataset limpo (`n = 150` amostra balanceada; `512 px` validado também no dataset completo `n = 569`):

| Resolução (`antes_seg`) | Kernel Recomendado (`+ Fill`) | IoU Global | IoU Garrafa | IoU Banana | Uso Recomendado |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`256 px`** | **`Fechamento 7×7`** *(ou `9×9`)* | `0,8245` / `0,8307` | `0,8319` / `0,8434` | `0,8172` / `0,8180` | Modo ultra-leve (Atom se `384 px` cair abaixo de 12 FPS) |
| **`384 px`** | **`Fechamento 9×9`** *(ou `11×11`)* | `0,8295` / `0,8343` | `0,8412` / `0,8497` | `0,8178` / `0,8189` | **Recomendado para `--modo-atom`** (equilíbrio RAM/FPS/IoU) |
| **`512 px`** | **`Fechamento 11×11`** | **`0,8301`** *(n=569)* | `0,8308` | `0,8294` | **Padrão PC Principal** (`19,4 ms/img`, ~50 FPS) |

> **Nota**: em `256 px`, acima de `9×9` a banana começa a perder IoU (`11×11` cai de `0,8180` para `0,8176`). Por isso a regra proporcional é: `256 px → 7×7 ou 9×9`, `384 px → 9×9`, `512 px → 11×11` (sempre com `region_filling=True`).

---

## 2. Os 3 Modelos-Alvo para o Plano B (`src/esteira/presets.py`)

Todos no padrão **Canal V (HSV) + Mediana 5×5 + Gama (`γ=2,0`, ou `γ=1,5` no Teto) + Otsu (`Auto-Bordas`) + Fechamento + Region Filling**:

| Chave do Preset | Papel | Features Exatas | F1 (5-Fold CV, `n=569`) | Custo |
| :--- | :--- | :--- | :---: | :---: |
| **`enxuto_13d_svm`** *(novo padrão)* | **Pico Enxuto 100% Clássico** | `Solidez`, `Har_Correl`, `ChainDiff_0,1,2,7`, `Compacidade`, `LBP_2,6`, `Hu_1,4,5`, `Har_Contraste` (**13 features**) | **`92,08 ± 3,29%`** (`45 err`) | Muito leve (~8 ms) |
| **`estavel_6d_svm`** *(novo ultra-leve)* | **Estabilidade Máxima / Ultra-Rápido** | `Solidez`, `Har_Correl`, `ChainDiff_0,1,2`, `Compacidade` (**6 features**) | **`88,89 ± 1,80%`** (`63 err`) | Mínimo (~5 ms) |
| **`campeao_completo_svm`** *(mantido)* | **Referência de Teto** | `haralick + gabor + lbp_roi + solidez + compacidade + aspect_ratio + chain_inv + hu + hog(PCA16)` (**64d**) | **`94,39 ± 1,29%`** (`32 err`) | Pesado (~21 ms) |

---

## 3. Passos de Implementação (Arquivos a Alterar)

### Passo 1 — Suporte a Filtro de Colunas por Nome (`src/esteira/presets.py`)
1. Atualizar `_cfg_canal_v(filtro="Mediana", gamma=2.0, resize_max_lado=512, morf_ksize=11)` para aceitar `resize_max_lado` e `morf_ksize`.
2. Adicionar suporte à chave opcional `"features_selecionadas": list[str] | None` em `PRESETS_DEMO`:
   - Quando definida, `_construir_preprocessador(extratores, hog_pca_n, features_selecionadas)` usa `ColumnTransformer([("sel", StandardScaler(), idxs_selecionados)], remainder="drop")`, onde `idxs_selecionados = [nomes_features(extratores).index(f) for f in features_selecionadas]`.
   - **Vantagem**: não precisa mudar nada na assinatura de `extrair_vetor_caracteristicas` nem quebrar compatibilidade com `estabilidade.py` ou `apresentacao.py` — o próprio `Pipeline` do `scikit-learn` já fatia as 13 ou 6 colunas exatas internamente!
3. Registrar os 2 novos presets em `PRESETS_DEMO`:
   - `enxuto_13d_svm`: `extratores = ("solidez", "compacidade", "chain_inv", "haralick", "lbp_roi", "hu")` + `features_selecionadas` com as 13 features acima (`512 px`, `morf_ksize=11`).
   - `estavel_6d_svm`: `extratores = ("solidez", "compacidade", "chain_inv", "haralick")` + `features_selecionadas` com as 6 features acima (`512 px`, `morf_ksize=11`).
   - Manter `campeao_completo_svm` (Teto HOG+Gabor) intacto.
4. Definir `enxuto_13d_svm` como o modelo salvo também em `dataset/modelo_pdi.pkl` ao rodar `--treinar-presets` (ou manter opção de escolha).

### Passo 2 — Ajuste Automático de Resolução no `--modo-atom` (`src/esteira/cli.py`)
1. Adicionar flag opcional `--resize {256,384,512}` (padrão: usa o `resize_max_lado` salvo no `.pkl`).
2. Quando `--modo-atom` estiver ativo e `--resize` não for passado explicitamente:
   - Usar `384 px` com `morf_ksize = 9` (ou permitir `--resize 256` com `morf_ksize = 7`) para manter RAM baixa e FPS fluido no Atom 2 GB.
   - *(Atenção: se quiser consistência máxima de distribuição de features em 384 px / 256 px, vale treinar o `estavel_6d_svm` em `384 px` + `morf_ksize=9` especificamente para o Atom!)*

### Passo 3 — Re-treino, Teste Local e Rebuild do Executável Atom
1. Treinar os presets atualizados:
   ```bash
   .venv/bin/python src/demo_esteira.py --treinar-presets
   ```
2. Testar offline em 1 garrafa e 1 banana:
   ```bash
   .venv/bin/python src/demo_esteira.py --preset enxuto_13d_svm --teste-imagem dataset/reciclavel/002153.jpg
   .venv/bin/python src/demo_esteira.py --preset estavel_6d_svm --teste-imagem dataset/organico/000324.jpg
   ```
3. Testar ao vivo na caixa com fundo preto escuro (camisa preta) + **ESP32 via Wi-Fi (`--modo-esp auto`)**:
   ```bash
   .venv/bin/python src/demo_esteira.py --preset enxuto_13d_svm --modo-atom --modo-esp auto
   ```
4. Recompilar o binário para o Intel Atom:
   ```bash
   .venv/bin/python tools/build_atom.py
   ```
   *(Verificar em `esteira_atom.spec` que `dataset/modelos_demo/enxuto_13d_svm.pkl`, `estavel_6d_svm.pkl` e `campeao_completo_svm.pkl` estão incluídos no bundle).*

---

## 4. Critério de Aceite (Quando considerar pronto)
- [ ] `enxuto_13d_svm.pkl`, `estavel_6d_svm.pkl` e `campeao_completo_svm.pkl` treinados sobre o dataset limpo (`n = 569`).
- [ ] `--teste-imagem` classifica corretamente garrafas e bananas nos 3 presets com latência `< 25 ms/frame` no PC.
- [ ] Teste real na webcam sobre fundo preto (camisa preta) com ESP32 respondendo via Wi-Fi (`192.168.4.1`) e fallback Serial.
- [ ] Build `dist/esteira_atom/esteira_atom` gerado e testado no Atom 2 GB com uso estável de RAM.
