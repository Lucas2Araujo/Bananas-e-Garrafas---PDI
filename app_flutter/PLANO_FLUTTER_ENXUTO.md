# Plano de Implementação — Plano C (App Flutter Android: Enxuto 13d + Estável 6d + Teto)

> **Objetivo**: Atualizar o aplicativo Flutter (`app_flutter/`) e o exportador (`src/exportar_mobile.py`) para suportar **os 3 modos selecionáveis no celular**:
> 1. **`Enxuto 13d (92,08% F1)`** — caminho completo (requer portar `LBP uniforme 10 bins` para Dart + filtro de índices no JSON);
> 2. **`Estável 6d (88,89% F1)`** — ultra-rápido para câmera ao vivo (zero dependência de LBP, funciona imediatamente com o pipeline Dart atual);
> 3. **`Teto (Gabor 31d)`** — mantido como referência de alta acurácia para validação/foto.

---

## 1. Kernels Morfológicos Calibrados por Resolução (`+ Region Filling`)

Se o app Flutter precisar reduzir resolução em celulares mais fracos, manter o emparelhamento validado no dataset (`n = 150` / `569`):

| Resolução (`resize_max_lado`) | Kernel Fechamento (`+ Region Filling`) | IoU Global | Recomendação no Mobile |
| :---: | :---: | :---: | :--- |
| **`256 px`** | **`7×7`** *(ou `9×9`)* | `0,8245` / `0,8307` | Modo ultra-leve (celulares antigos) |
| **`384 px`** | **`9×9`** *(ou `11×11`)* | `0,8295` / `0,8343` | **Ótimo equilíbrio para Ao Vivo (30 FPS)** |
| **`512 px`** | **`11×11`** | **`0,8301`** *(n=569)* | **Padrão para Foto/Validação e celulares modernos** |

---

## 2. Especificação dos 3 Modelos no `app_flutter/assets/`

| Arquivo JSON | Modo no App | Extratores Base | Features Exatas (na ordem do SVM) |
| :--- | :--- | :--- | :--- |
| **`modelo_svm_enxuto13.json`** *(novo padrão)* | **Enxuto 13d** (`92,08%`) | `solidez`, `compacidade`, `chain_inv`, `haralick`, `lbp_roi`, `hu` | `Solidez`, `Har_Correl`, `ChainDiff_0`, `ChainDiff_1`, `ChainDiff_2`, `ChainDiff_7`, `Compacidade`, `LBP_2`, `LBP_6`, `Hu_1`, `Hu_4`, `Hu_5`, `Har_Contraste` |
| **`modelo_svm_estavel6.json`** *(novo rápido)* | **Estável 6d** (`88,89%`) | `solidez`, `compacidade`, `chain_inv`, `haralick` | `Solidez`, `Har_Correl`, `ChainDiff_0`, `ChainDiff_1`, `ChainDiff_2`, `Compacidade` |
| **`modelo_svm_teto.json`** *(atual `enxuto`)* | **Teto c/ Gabor** (`93,34%`) | `solidez`, `compacidade`, `aspect_ratio`, `chain_inv`, `haralick`, `gabor` | Todas as 31 features (mantido como referência) |

---

## 3. Passos de Implementação

### Fase A — Exportador Python (`src/exportar_mobile.py`)
1. Adicionar `"lbp_roi": [f"LBP {i}" for i in range(10)]` em `_EXTRATOR_LABELS` e `_CANONICAL_ORDER` (respeitando exatamente a ordem de `src/core/caracteristicas.py:extrair_vetor_caracteristicas`: `chain_inv` → `compacidade` → `solidez` → `aspect_ratio` → `lbp_roi` → `hu` → `haralick` → `gabor`).
2. Suportar modelos cujo `Pipeline` usa `ColumnTransformer` com filtro de índices (`features_selecionadas`):
   - Exportar no JSON um novo campo opcional:
     ```json
     "feature_indices": [0, 1, 2, 7, 8, 9, ...],
     "feature_names": ["Solidez", "Har_Correl", ...]
     ```
   - Salvar também `"resize_max_lado"` (`512` ou `384`) e `"morf_ksize"` (`11` ou `9`) dentro de `"pipeline_cfg"` no JSON para o Dart usar exatamente a mesma geometria do treino!
3. Exportar os 3 JSONs em `mobile_assets/` e copiar para `app_flutter/assets/`:
   - `modelo_svm_enxuto13.json` (e alias `modelo_svm.json`)
   - `modelo_svm_estavel6.json`
   - `modelo_svm_teto.json`

### Fase B — Port do `LBP Uniforme 10 bins` em Dart (`app_flutter/lib/pdi/pdi_pipeline.dart`)
Para rodar o **`Enxuto 13d`** no Flutter, portar exatamente `_lbp_uniforme_10bins(img_gray, mask_binaria)` de `src/core/caracteristicas.py` ([L282-L309](file:///home/loko/Documentos/ufMA/Bananas%20e%20Garrafas%20-%20PDI/src/core/caracteristicas.py#L282-L309)):
1. Entrada: imagem em escala de cinza (`roi_bgr_feat` convertida para `GRAY`, **sem** `bitwise_and` prévio) + máscara binária `mask_feat`.
2. Para cada pixel interno `(y, x)` (`1 <= y < h-1`, `1 <= x < w-1`) onde `mask[y, x] > 0`:
   - Comparar os 8 vizinhos no sentido horário (`(y-1,x-1), (y-1,x), (y-1,x+1), (y,x+1), (y+1,x+1), (y+1,x), (y+1,x-1), (y,x-1)`) com `centro = gray[y, x]`: bit `b_k = (vizinho >= centro) ? 1 : 0`.
   - Contar transições circulares `0→1` ou `1→0` entre os 8 bits adjacentes (`transicoes`).
   - Se `transicoes <= 2` → padrão uniforme → `bin = soma dos bits` (`0..8`, 9 bins).
   - Se `transicoes > 2` → padrão não-uniforme → `bin = 9` (10º bin).
3. Normalizar o histograma de 10 bins dividindo pela soma total (`soma = 1.0`).
4. **Atenção à ordem dos vizinhos**: conferir linha a linha com `_lbp_uniforme_10bins` em `src/core/caracteristicas.py` para garantir paridade numérica `< 1e-4`!

### Fase C — Filtro de Índices & Config Dinâmica em Dart (`svm_classifier.dart` e `pdi_worker.dart`)
1. Em `app_flutter/lib/pdi/svm_classifier.dart`:
   - Ler `feature_indices` do JSON (se presente).
   - Antes de aplicar `StandardScaler` (`(x - mean) / scale`) e o kernel RBF do SVM, filtrar o vetor bruto:
     ```dart
     final vetorFinal = featureIndices != null
         ? [for (final idx in featureIndices!) vetorBruto[idx]]
         : vetorBruto;
     ```
2. Em `app_flutter/lib/pdi/pdi_pipeline.dart` / `pdi_worker.dart`:
   - Ler `resize_max_lado` e `morf_ksize` de `pipeline_cfg` do JSON carregado (permitindo `512 px / 11×11` ou `384 px / 9×9` sem recompilar o app).
   - Registrar `"lbp_roi"` no montador de vetor na mesma ordem canônica do Python.
   - **Nota sobre `Estável 6d`**: como ele usa apenas `chain_inv`, `compacidade`, `solidez` e `haralick`, pode ser testado **imediatamente** antes mesmo de portar o LBP!

### Fase D — Seletor de Modelo na UI & Compatibilidade ESP32 Wi-Fi
1. Na UI do Flutter (`lib/main.dart`), oferecer seletor com os 3 modelos:
   - `⚡ Estável 6d (Ultra-Rápido — 88,9%)`
   - `🏆 Enxuto 13d (Padrão — 92,1%)`
   - `🔬 Teto Gabor 31d (Foto — 93,3%)`
2. Confirmar que o serviço de rede do app (`app_flutter/lib/services/`) aponta para o novo firmware Dual do ESP32 (`hardware/esp_esteira_wifi/esp_esteira_wifi.ino`):
   - SSID: **`EsteiraPDI`** | Senha: **`12345678`** | IP: **`192.168.4.1`**
   - Endpoints: `GET http://192.168.4.1/status` (retorna `ESP_ESTEIRA_OK`) e `GET http://192.168.4.1/cmd?c=B:95|G:92|WAIT`.

---

## 4. Validação Obrigatória de Paridade Python ↔ Dart

Antes de gerar o APK final, rodar o verificador de paridade existente:
1. Atualizar `tools/parity_runner.dart` e `tools/verificar_paridade_dart.py` para incluir `lbp_roi` e os novos JSONs (`modelo_svm_enxuto13.json` e `modelo_svm_estavel6.json`).
2. Executar:
   ```bash
   .venv/bin/python tools/verificar_paridade_dart.py
   ```
3. **Critério de aceite**:
   - [ ] Diferença máxima absoluta entre vetor Python e vetor Dart `< 1e-3` para `LBP_0..9` e `< 1e-4` para probabilidades do SVM em `Estável 6d` e `Enxuto 13d`.
   - [ ] `flutter analyze` e `flutter test` passando sem erros.
   - [ ] Teste real no celular apontando para garrafas/bananas sobre fundo preto escuro (camisa preta), acionando o ESP32 via Wi-Fi (`EsteiraPDI` / `192.168.4.1`).
