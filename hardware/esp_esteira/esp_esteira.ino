/*
 * Esteira PDI — Firmware ESP32 / ESP8266 (Serial USB 115200 baud)
 * Controla 3 LEDs + Display LCD 16x2 I2C (com opção comentada para OLED SSD1306).
 *
 * Protocolo recebido via Serial USB (terminado com '\n'):
 *   B:<conf>  -> Banana (Orgânico), ex.: "B:96"
 *   G:<conf>  -> Garrafa (Reciclável), ex.: "G:94"
 *   WAIT      -> Esteira vazia / aguardando próximo item
 *
 * Bibliotecas necessárias na Arduino IDE:
 *   - LiquidCrystal I2C (por Frank de Brabander)
 *   - Wire (já vem instalada)
 */

#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// =========================================================================
// 1. PINAGEM AUTOMÁTICA (ESP32 vs ESP8266)
// =========================================================================
#if defined(ESP32)
  // I2C padrão ESP32: SDA = GPIO 21, SCL = GPIO 22
  const int PIN_LED_GARRAFA = 25;   // LED Azul (Reciclável)
  const int PIN_LED_BANANA  = 26;   // LED Amarelo (Orgânico)
  const int PIN_LED_PROXIMA = 27;   // LED Verde (Pronto / Próxima)
#else
  // ESP8266 (NodeMCU / Wemos D1): SDA = D2 (GPIO4), SCL = D1 (GPIO5)
  const int PIN_LED_GARRAFA = D5;   // GPIO 14 — LED Azul
  const int PIN_LED_BANANA  = D6;   // GPIO 12 — LED Amarelo
  const int PIN_LED_PROXIMA = D7;   // GPIO 13 — LED Verde
#endif

// Endereço I2C mais comum do LCD 16x2: 0x27 (alguns módulos usam 0x3F)
LiquidCrystal_I2C lcd(0x27, 16, 2);

/*
 * --- SE O SEU DISPLAY FOR OLED I2C (SSD1306 128x64) ---
 * Comente a linha LiquidCrystal_I2C acima, instale "Adafruit SSD1306" + "Adafruit GFX",
 * e descomente o bloco abaixo (trocando as chamadas mostrarLCD por display.println):
 *
 * #include <Adafruit_GFX.h>
 * #include <Adafruit_SSD1306.h>
 * Adafruit_SSD1306 display(128, 64, &Wire, -1);
 */

String bufferSerial = "";
unsigned long ultimoPiscaMs = 0;
bool estadoPisca = false;
bool aguardando = true;

void mostrarLCD(const String &linha1, const String &linha2) {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(linha1.substring(0, 16));
  lcd.setCursor(0, 1);
  lcd.print(linha2.substring(0, 16));
}

void definirAguardando() {
  aguardando = true;
  digitalWrite(PIN_LED_GARRAFA, LOW);
  digitalWrite(PIN_LED_BANANA, LOW);
  digitalWrite(PIN_LED_PROXIMA, HIGH);
  mostrarLCD("ESTEIRA PRONTA", "AGUARDANDO ITEM");
}

void sinalizarClasse(char tipo, int confianca) {
  aguardando = false;
  if (tipo == 'B') {
    digitalWrite(PIN_LED_GARRAFA, LOW);
    digitalWrite(PIN_LED_BANANA, HIGH);
    digitalWrite(PIN_LED_PROXIMA, HIGH);
    mostrarLCD("BANANA (ORG) " + String(confianca) + "%", "PROXIMA -> [OK]");
  } else if (tipo == 'G') {
    digitalWrite(PIN_LED_BANANA, LOW);
    digitalWrite(PIN_LED_GARRAFA, HIGH);
    digitalWrite(PIN_LED_PROXIMA, HIGH);
    mostrarLCD("GARRAFA(REC) " + String(confianca) + "%", "PROXIMA -> [OK]");
  }
}

void processarComando(String cmd) {
  cmd.trim();
  cmd.toUpperCase();
  if (cmd.length() == 0) return;

  if (cmd == "WAIT") {
    definirAguardando();
    return;
  }

  int sep = cmd.indexOf(':');
  if (sep == 1 && (cmd[0] == 'B' || cmd[0] == 'G')) {
    int conf = cmd.substring(sep + 1).toInt();
    conf = constrain(conf, 0, 100);
    sinalizarClasse(cmd[0], conf);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_GARRAFA, OUTPUT);
  pinMode(PIN_LED_BANANA, OUTPUT);
  pinMode(PIN_LED_PROXIMA, OUTPUT);

  Wire.begin();
  lcd.init();
  lcd.backlight();

  // Teste rápido dos 3 LEDs na inicialização
  digitalWrite(PIN_LED_GARRAFA, HIGH); delay(200); digitalWrite(PIN_LED_GARRAFA, LOW);
  digitalWrite(PIN_LED_BANANA, HIGH);  delay(200); digitalWrite(PIN_LED_BANANA, LOW);
  digitalWrite(PIN_LED_PROXIMA, HIGH); delay(200);

  definirAguardando();
  Serial.println("ESP_ESTEIRA_OK");
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (bufferSerial.length() > 0) {
        processarComando(bufferSerial);
        bufferSerial = "";
      }
    } else if (bufferSerial.length() < 32) {
      bufferSerial += c;
    }
  }

  // Enquanto aguarda item, pisca suavemente o LED Verde ("Pronta / Próxima")
  if (aguardando && (millis() - ultimoPiscaMs >= 600)) {
    ultimoPiscaMs = millis();
    estadoPisca = !estadoPisca;
    digitalWrite(PIN_LED_PROXIMA, estadoPisca ? HIGH : LOW);
  }
}
