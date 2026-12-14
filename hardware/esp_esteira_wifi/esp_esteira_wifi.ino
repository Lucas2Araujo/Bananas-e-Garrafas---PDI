/*
 * Firmware Dual (Wi-Fi HTTP + Serial USB OTG) para ESP32 — Esteira PDI
 *
 * Modos simultâneos:
 *   1. Wi-Fi Access Point (padrão): SSID "EsteiraPDI", Senha "12345678", IP 192.168.4.1
 *      - GET http://192.168.4.1/status       -> 200 "OK"
 *      - GET http://192.168.4.1/cmd?c=B:96   -> LED Amarelo + Verde, LCD "BANANA (ORG) 96%"
 *      - GET http://192.168.4.1/cmd?c=G:94   -> LED Azul + Verde, LCD "GARRAFA(REC) 94%"
 *      - GET http://192.168.4.1/cmd?c=WAIT   -> Aguardando item
 *   2. Serial USB OTG (115200 baud, fallback imediato via cabo OTG):
 *      - Aceita exatamente os mesmos comandos terminados por '\n'.
 *
 * Pinout idêntico ao hardware/README_HARDWARE.md:
 *   LED_GARRAFA = GPIO 25 | LED_BANANA = GPIO 26 | LED_PROXIMA = GPIO 27
 *   LCD 16x2 I2C: SDA = GPIO 21 | SCL = GPIO 22 (endereço 0x27)
 */

#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

const char* AP_SSID = "EsteiraPDI";
const char* AP_PASS = "12345678";

const int LED_GARRAFA = 25;
const int LED_BANANA  = 26;
const int LED_PROXIMA = 27;

LiquidCrystal_I2C lcd(0x27, 16, 2);
WebServer server(80);

String estadoAtual = "WAIT";
unsigned long ultimoBlink = 0;
bool ledVerdeEstado = false;

void aplicarComando(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd.startsWith("B:")) {
    String pct = cmd.substring(2);
    estadoAtual = "BANANA";
    digitalWrite(LED_BANANA, HIGH);
    digitalWrite(LED_GARRAFA, LOW);
    digitalWrite(LED_PROXIMA, HIGH);
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("BANANA (ORG) " + pct + "%");
    lcd.setCursor(0, 1);
    lcd.print("PROXIMA -> [OK]");
  } else if (cmd.startsWith("G:")) {
    String pct = cmd.substring(2);
    estadoAtual = "GARRAFA";
    digitalWrite(LED_BANANA, LOW);
    digitalWrite(LED_GARRAFA, HIGH);
    digitalWrite(LED_PROXIMA, HIGH);
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("GARRAFA(REC) " + pct + "%");
    lcd.setCursor(0, 1);
    lcd.print("PROXIMA -> [OK]");
  } else if (cmd == "WAIT") {
    estadoAtual = "WAIT";
    digitalWrite(LED_BANANA, LOW);
    digitalWrite(LED_GARRAFA, LOW);
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("ESTEIRA PRONTA");
    lcd.setCursor(0, 1);
    lcd.print("AGUARDANDO ITEM");
  }
}

void handleStatus() {
  server.send(200, "text/plain", "OK:" + estadoAtual);
}

void handleCmd() {
  if (!server.hasArg("c")) {
    server.send(400, "text/plain", "MISSING_CMD");
    return;
  }
  String cmd = server.arg("c");
  aplicarComando(cmd);
  server.send(200, "text/plain", "OK:" + cmd);
}

void setup() {
  Serial.begin(115200);

  pinMode(LED_GARRAFA, OUTPUT);
  pinMode(LED_BANANA, OUTPUT);
  pinMode(LED_PROXIMA, OUTPUT);

  Wire.begin(21, 22);
  lcd.init();
  lcd.backlight();

  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  IPAddress ip = WiFi.softAPIP();

  server.on("/status", HTTP_GET, handleStatus);
  server.on("/cmd", HTTP_GET, handleCmd);
  server.begin();

  Serial.print("ESP32 Wi-Fi AP ativo em: ");
  Serial.println(ip);
  aplicarComando("WAIT");
}

void loop() {
  server.handleClient();

  // Fallback simultâneo via Serial USB OTG (115200 baud)
  if (Serial.available()) {
    String linha = Serial.readStringUntil('\n');
    aplicarComando(linha);
  }

  // Pisca LED verde quando em WAIT
  if (estadoAtual == "WAIT") {
    unsigned long agora = millis();
    if (agora - ultimoBlink >= 500) {
      ultimoBlink = agora;
      ledVerdeEstado = !ledVerdeEstado;
      digitalWrite(LED_PROXIMA, ledVerdeEstado ? HIGH : LOW);
    }
  }
}
