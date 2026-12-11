# Guia de Hardware (ESP + LCD + LEDs) & Plano B (Intel Atom 2 GB RAM)

## 1. Ligações Elétricas (Pinout)

> Use um resistor de **220 Ω a 330 Ω** em série com cada LED (perna longa = positivo / pino GPIO; perna curta = GND).

| Componente | ESP32 | ESP8266 (NodeMCU) | Função na Esteira |
|---|---|---|---|
| **LED Azul** (`LED_GARRAFA`) | `GPIO 25` | `D5` (GPIO 14) | Acende quando classifica **Garrafa (Reciclável)** |
| **LED Amarelo** (`LED_BANANA`) | `GPIO 26` | `D6` (GPIO 12) | Acende quando classifica **Banana (Orgânico)** |
| **LED Verde** (`LED_PROXIMA`) | `GPIO 27` | `D7` (GPIO 13) | Pisca aguardando item; fica fixo em `PRÓXIMA -> [OK]` |
| **LCD 16×2 I2C — `SDA`** | `GPIO 21` | `D2` (GPIO 4) | Dados I2C do display |
| **LCD 16×2 I2C — `SCL`** | `GPIO 22` | `D1` (GPIO 5) | Clock I2C do display |
| **LCD 16×2 I2C — `VCC`** | `VIN / 5V` | `VIN / VU (5V)` | Alimentação do LCD (se for OLED SSD1306, use `3V3`) |
| **LCD 16×2 I2C — `GND`** | `GND` | `GND` | Terra comum (ESP + LCD + LEDs) |

### Se o LCD não acender texto
1. Gire o potenciômetro azul atrás do módulo I2C para ajustar o contraste.
2. Se ainda não aparecer texto, troque o endereço `0x27` por `0x3F` na linha `LiquidCrystal_I2C lcd(0x27, 16, 2);` em [esp_esteira.ino](esp_esteira/esp_esteira.ino).

---

## 2. Protocolo Serial USB (`115200 baud`)

Você pode testar a ESP **antes mesmo de abrir o Python**, direto no **Serial Monitor** da Arduino IDE (`115200 baud`, fim de linha `Newline`):
- Digite `B:96` → LED Amarelo + Verde acendem; LCD mostra `BANANA (ORG) 96%` / `PROXIMA -> [OK]`.
- Digite `G:94` → LED Azul + Verde acendem; LCD mostra `GARRAFA(REC) 94%` / `PROXIMA -> [OK]`.
- Digite `WAIT` → Apaga LEDs de classe, pisca LED Verde; LCD mostra `ESTEIRA PRONTA` / `AGUARDANDO ITEM`.

---

## 3. Como rodar a Esteira em Tempo Real

### No Notebook Principal (com ESP plugada no USB)
```bash
# Linux (descubra a porta com: ls /dev/ttyUSB* /dev/ttyACM*)
python3 src/demo_esteira.py --porta /dev/ttyUSB0 --roi pdi

# Windows (descubra a porta no Gerenciador de Dispositivos, ex.: COM3)
python src/demo_esteira.py --porta COM3 --roi pdi
```
*(Sem `--porta`, o script roda normalmente em **modo Simulador**, imprimindo `B:96` / `G:94` / `WAIT` no terminal).*

Atalhos durante a demo:
- `R`: alterna o modo de ROI ao vivo (`pdi` → `caixa_fixa` → `sem_roi`)
- `W`: envia `WAIT` manualmente (reseta LEDs e Display)
- `Q` ou `ESC`: encerra e envia `WAIT` para apagar os LEDs

---

## 4. Plano B — Notebook Secundário (Intel Atom Cherry Trail, 2 GB RAM)

O `demo_esteira.py` foi feito para **não importar PyTorch, YOLO nem PySide6** quando rodado com `--roi pdi` ou `--roi caixa_fixa` (~120 MB de RAM totais):

1. Copie para o pendrive/notebook secundário **apenas**:
   - `src/demo_esteira.py`
   - `src/segmentacao.py`
   - `src/caracteristicas.py`
   - `dataset/modelo_pdi.pkl` (o modelo campeão já treinado!)
   - `requirements_lite.txt`
2. Instale somente as dependências leves:
   ```bash
   pip install -r requirements_lite.txt
   ```
3. Rode com `--roi caixa_fixa` (mais leve ainda para o Atom, ~10–15 ms/frame) ou `--roi pdi`:
   ```bash
   python3 src/demo_esteira.py --roi caixa_fixa --porta /dev/ttyUSB0
   ```
