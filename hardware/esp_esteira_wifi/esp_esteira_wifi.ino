/*
 * Esteira PDI — Firmware Dual (Wi-Fi AP + Fallback Serial USB) para ESP32 DevKit V1
 * Interface animada no LCD 16x2 + Modo Reconexão com Letreiro + Player Chiptune (Mario)
 *
 * Hardware (Pinout Real):
 *   - LCD 16x2 I2C (SDA=GPIO 21, SCL=GPIO 22 — endereço 0x27/0x3F autodetectado)
 *   - LED Verde   (D12) — Pronto / Pode passar (pisca em modo aguardando)
 *   - LED Amarelo (D14) — Item classificado (aceso durante trava de 2,0s)
 *   - Buzzer      (D26) — Buzzer passivo: Boot curto, Mario Cogumelo ('B'), Mario 1-Up ('G')
 *   - (Opcional) LED Extra: defina PIN_LED_EXTRA (ex.: 27)
 *
 * Modos simultâneos:
 *   1. Wi-Fi Access Point próprio (não depende de roteador/internet):
 *        SSID: EsteiraPDI | Senha: 12345678 | IP fixo: 192.168.4.1
 *        - GET http://192.168.4.1/status       -> 200 "ESP_ESTEIRA_OK"
 *        - GET http://192.168.4.1/cmd?c=B:95   -> Banana (Cogumelo do Mario)
 *        - GET http://192.168.4.1/cmd?c=G:92   -> Garrafa (1-Up do Mario)
 *        - GET http://192.168.4.1/cmd?c=WAIT   -> Libera para o próximo item
 *        - GET http://192.168.4.1/cmd?c=BEEP   -> Teste rápido do buzzer
 *   2. Serial USB (115200 baud) — fallback automático sempre ativo em paralelo:
 *        - Aceita exatamente os mesmos comandos terminados por '\n' (incluindo PING/STATUS/BEEP).
 */

#include <WiFi.h>
#include <WebServer.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// Tipos no topo para compatibilidade com o gerador automático de protótipos da Arduino IDE
struct Nota {
  uint16_t freq;     // 0 = pausa
  uint16_t duracao;  // duração em ms
};

const uint8_t TELA_BOOT               = 0;
const uint8_t TELA_AGUARDANDO_CONEXAO = 1;
const uint8_t TELA_CONECTADO          = 2;
const uint8_t TELA_AGUARDANDO         = 3;
const uint8_t TELA_RESULTADO          = 4;
const uint8_t TELA_DESCANSO           = 5;

const uint8_t CANAL_NENHUM            = 0;
const uint8_t CANAL_USB               = 1;
const uint8_t CANAL_WIFI              = 2;

void tocarMelodia(const Nota* melodia, int tamanho);
void notificarAtividade(uint8_t origem, bool viaHandshake);
void processarComando(String cmd, uint8_t origem);

// ===== Configuração do Access Point Wi-Fi =====
const char* AP_SSID = "EsteiraPDI";
const char* AP_PASS = "12345678"; // mínimo 8 caracteres

// ===== Pinout Real do Hardware =====
const int PIN_LED_VERDE   = 12; // D12 — Pronto / Pode passar
const int PIN_LED_AMARELO = 14; // D14 — Item classificado
const int PIN_BUZZER      = 26; // D26 — Buzzer passivo (melodias chiptune)
const int PIN_LED_EXTRA   = -1; // Opcional: defina um GPIO (ex.: 27)

// ===== Tempos (ms) =====
const unsigned long TEMPO_TRAVA_MS         = 2000;
const unsigned long TEMPO_BOOT_MS          = 1500;
const unsigned long TEMPO_CONECTADO_MS     = 1200;
const unsigned long TIMEOUT_CONEXAO_MS     = 12000; // 12s sem atividade -> modo reconexão
const unsigned long TEMPO_DESCANSO_MS      = 30000; // 30s sem passar item -> tela padrão de boas-vindas
const unsigned long INTERVALO_SCANNER_MS   = 160;
const unsigned long INTERVALO_LETREIRO_MS  = 250;
const unsigned long INTERVALO_PISCA_MS     = 500;

LiquidCrystal_I2C* lcd = nullptr;
WebServer server(80);
String ipApStr = "192.168.4.1";
String textoLetreiro = "   Wi-Fi: EsteiraPDI (192.168.4.1)  |  ou USB 115200   ";
String textoDescanso = "   Bananas vs Garrafas  |  Esteira PDI   ";

// ===== Ícones Customizados 5x8 no LCD (slots 1..6; evita slot 0) =====
const uint8_t CHAR_BANANA  = 1;
const uint8_t CHAR_GARRAFA = 2;
const uint8_t CHAR_WIFI    = 3;
const uint8_t CHAR_USB     = 4;
const uint8_t CHAR_CHECK   = 5;
const uint8_t CHAR_BLOCO   = 6;

byte glyphBanana[8] = {
  0b00010,
  0b00110,
  0b01100,
  0b01100,
  0b01110,
  0b00111,
  0b00010,
  0b00000
};

byte glyphGarrafa[8] = {
  0b00100,
  0b01110,
  0b00100,
  0b01110,
  0b11111,
  0b11011,
  0b11111,
  0b01110
};

byte glyphWifi[8] = {
  0b00000,
  0b01110,
  0b10001,
  0b00100,
  0b01010,
  0b00000,
  0b00100,
  0b00000
};

byte glyphUsb[8] = {
  0b00100,
  0b01110,
  0b00100,
  0b00101,
  0b10110,
  0b01100,
  0b00100,
  0b01110
};

byte glyphCheck[8] = {
  0b00000,
  0b00001,
  0b00011,
  0b10110,
  0b11100,
  0b01000,
  0b00000,
  0b00000
};

byte glyphBloco[8] = {
  0b11111,
  0b11111,
  0b11111,
  0b11111,
  0b11111,
  0b11111,
  0b11111,
  0b11111
};

// ===== Player de Som Chiptune Não-Bloqueante =====
// Bip curto de boas-vindas (boot)
const Nota SOM_BOOT[] = {
  {523, 70}, {0, 20}, {659, 70}, {0, 20}, {784, 120}
};

// Pip sutil ao conectar app (USB ou Wi-Fi)
const Nota SOM_CONECTADO[] = {
  {880, 55}, {0, 20}, {1175, 85}
};

// Pip descendente sutil ao perder conexão
const Nota SOM_DESCONECTADO[] = {
  {587, 70}, {0, 20}, {392, 110}
};

// BANANA ('B'): Super Mario Bros. Power-Up (Cogumelo) — arpejo clássico em 3 blocos
const Nota SOM_MARIO_COGUMELO[] = {
  {392, 42}, {494, 42}, {587, 42}, {784, 42}, {988, 52}, {0, 15},
  {415, 42}, {523, 42}, {622, 42}, {831, 42}, {1047, 52}, {0, 15},
  {466, 42}, {587, 42}, {698, 42}, {932, 42}, {1175, 52}, {1397, 90}
};

// GARRAFA ('G'): Super Mario Bros. 1-Up (Vida Extra)
const Nota SOM_MARIO_1UP[] = {
  {1319, 95}, {0, 15},
  {1568, 95}, {0, 15},
  {2637, 95}, {0, 15},
  {2093, 95}, {0, 15},
  {2349, 95}, {0, 15},
  {3136, 150}
};

const Nota* melodiaAtual = nullptr;
int melodiaTam = 0;
int melodiaIdx = 0;
unsigned long inicioNotaMs = 0;

void pararSom() {
  melodiaAtual = nullptr;
  melodiaTam = 0;
  melodiaIdx = 0;
  noTone(PIN_BUZZER);
}

void tocarMelodia(const Nota* melodia, int tamanho) {
  pararSom();
  if (melodia == nullptr || tamanho <= 0) return;
  melodiaAtual = melodia;
  melodiaTam = tamanho;
  melodiaIdx = 0;
  inicioNotaMs = millis();

  if (melodiaAtual[0].freq > 0) {
    tone(PIN_BUZZER, melodiaAtual[0].freq);
  } else {
    noTone(PIN_BUZZER);
  }
}

void atualizarSom(unsigned long agora) {
  if (melodiaAtual == nullptr) return;

  if (agora - inicioNotaMs >= melodiaAtual[melodiaIdx].duracao) {
    melodiaIdx++;
    if (melodiaIdx >= melodiaTam) {
      pararSom();
      return;
    }
    inicioNotaMs = agora;
    if (melodiaAtual[melodiaIdx].freq > 0) {
      tone(PIN_BUZZER, melodiaAtual[melodiaIdx].freq);
    } else {
      noTone(PIN_BUZZER);
    }
  }
}

// ===== Estados da Interface LCD =====
uint8_t telaAtual = TELA_BOOT;
uint8_t canalAtivo = CANAL_NENHUM;
bool appConectado = false;
bool jaConectouAntes = false;

String bufferSerial = "";
unsigned long inicioTelaMs = 0;
unsigned long ultimaAtividadeMs = 0;
unsigned long ultimoItemMs = 0;
unsigned long ultimoPiscaMs = 0;
unsigned long ultimaAnimMs = 0;
unsigned long inicioTravaMs = 0;

bool estadoPisca = false;
bool travado = false;
char ultimaClasseTravada = 'W'; // Evita re-apitar se o mesmo objeto continuar parado após 2s
char classeAtual = 'W';
int confAtual = 0;

// Animações da linha 1
int posScanner = 0;
int dirScanner = 1;
int posLetreiro = 0;
int ultimoNivelBarra = -1;

// ===== Utilitários I2C e LCD =====
byte buscarEnderecoI2C() {
  const byte comuns[] = {0x27, 0x3F};
  for (byte i = 0; i < 2; i++) {
    Wire.beginTransmission(comuns[i]);
    if (Wire.endTransmission() == 0) return comuns[i];
  }
  for (byte endereco = 1; endereco < 127; endereco++) {
    Wire.beginTransmission(endereco);
    if (Wire.endTransmission() == 0) return endereco;
  }
  return 0x27;
}

void registrarCaracteresCustomizados() {
  lcd->createChar(CHAR_BANANA, glyphBanana);
  lcd->createChar(CHAR_GARRAFA, glyphGarrafa);
  lcd->createChar(CHAR_WIFI, glyphWifi);
  lcd->createChar(CHAR_USB, glyphUsb);
  lcd->createChar(CHAR_CHECK, glyphCheck);
  lcd->createChar(CHAR_BLOCO, glyphBloco);
  lcd->home(); // Volta o ponteiro do HD44780 de CGRAM para DDRAM
}

void escreverLinhaFixa(int linha, const String& texto) {
  String s = texto;
  while (s.length() < 16) s += " ";
  lcd->setCursor(0, linha);
  lcd->print(s.substring(0, 16));
}

void desenharIconeCanal(int col, int linha) {
  lcd->setCursor(col, linha);
  if (canalAtivo == CANAL_WIFI) {
    lcd->write(CHAR_WIFI);
  } else if (canalAtivo == CANAL_USB) {
    lcd->write(CHAR_USB);
  } else {
    lcd->print(estadoPisca ? "." : " ");
  }
}

// ===== Telas da Interface =====
void mostrarTelaBoot() {
  telaAtual = TELA_BOOT;
  inicioTelaMs = millis();
  ultimoNivelBarra = -1;
  escreverLinhaFixa(0, " > ESTEIRA PDI <");
  escreverLinhaFixa(1, "[              ]");
}

void desenharLetreiro(const String& texto) {
  int n = texto.length();
  if (n <= 16) {
    escreverLinhaFixa(1, texto);
    return;
  }
  String janela = "";
  janela.reserve(16);
  for (int i = 0; i < 16; i++) {
    janela += texto[(posLetreiro + i) % n];
  }
  lcd->setCursor(0, 1);
  lcd->print(janela);
  posLetreiro = (posLetreiro + 1) % n;
}

void entrarModoDescanso() {
  travado = false;
  telaAtual = TELA_DESCANSO;
  inicioTelaMs = millis();
  posLetreiro = 0;

  digitalWrite(PIN_LED_AMARELO, LOW);
  digitalWrite(PIN_LED_VERDE, HIGH);
  if (PIN_LED_EXTRA >= 0) digitalWrite(PIN_LED_EXTRA, LOW);

  lcd->home();
  lcd->setCursor(0, 0);
  lcd->write(CHAR_BANANA);
  lcd->print("  BEM-VINDO!  ");
  lcd->write(CHAR_GARRAFA);
  desenharLetreiro(textoDescanso);
  ultimaAnimMs = millis();
}

void entrarModoAguardandoConexao(bool caiuConexao) {
  travado = false;
  appConectado = false;
  canalAtivo = CANAL_NENHUM;
  ultimaClasseTravada = 'W';
  telaAtual = TELA_AGUARDANDO_CONEXAO;
  inicioTelaMs = millis();
  ultimoItemMs = inicioTelaMs;
  posLetreiro = 0;

  digitalWrite(PIN_LED_AMARELO, LOW);
  digitalWrite(PIN_LED_VERDE, LOW);
  if (PIN_LED_EXTRA >= 0) digitalWrite(PIN_LED_EXTRA, LOW);

  // Re-sincroniza ponteiro do LCD em transições de reconexão (previne caracteres corrompidos)
  lcd->home();
  if (caiuConexao) {
    escreverLinhaFixa(0, "RECONECTANDO... ");
    tocarMelodia(SOM_DESCONECTADO, sizeof(SOM_DESCONECTADO) / sizeof(Nota));
  } else {
    escreverLinhaFixa(0, "AGUARD. CONEXAO ");
  }
  desenharLetreiro(textoLetreiro);
  ultimaAnimMs = millis();
}

void notificarAtividade(uint8_t origem, bool viaHandshake) {
  unsigned long agora = millis();
  bool estavaDesconectado = !appConectado;
  bool mudouCanal = (canalAtivo != origem);

  appConectado = true;
  jaConectouAntes = true;
  canalAtivo = origem;
  ultimaAtividadeMs = agora;

  // Mostra banner "APP CONECTADO" quando conecta pela 1ª vez, reconecta ou muda de canal
  if ((estavaDesconectado || mudouCanal) && !travado && (viaHandshake || telaAtual == TELA_AGUARDANDO_CONEXAO || telaAtual == TELA_BOOT || telaAtual == TELA_DESCANSO)) {
    telaAtual = TELA_CONECTADO;
    inicioTelaMs = agora;
    ultimoItemMs = agora;
    lcd->home();
    lcd->setCursor(0, 0);
    lcd->write(CHAR_CHECK);
    lcd->print(" APP CONECTADO ");
    lcd->setCursor(0, 1);
    if (origem == CANAL_WIFI) {
      lcd->write(CHAR_WIFI);
      lcd->print(" Modo Wi-Fi AP ");
    } else {
      lcd->write(CHAR_USB);
      lcd->print(" Modo SerialUSB");
    }
    tocarMelodia(SOM_CONECTADO, sizeof(SOM_CONECTADO) / sizeof(Nota));
  } else if (telaAtual == TELA_AGUARDANDO) {
    desenharIconeCanal(15, 0);
  }
}

void desenharScannerAguardando() {
  const int larguraInterna = 14; // colunas 1..14
  const int tamCursor = 3;
  lcd->setCursor(0, 1);
  lcd->print("[");
  for (int i = 0; i < larguraInterna; i++) {
    if (i >= posScanner && i < posScanner + tamCursor) {
      lcd->write(CHAR_BLOCO);
    } else {
      lcd->print(" ");
    }
  }
  lcd->print("]");

  posScanner += dirScanner;
  if (posScanner >= larguraInterna - tamCursor) {
    posScanner = larguraInterna - tamCursor;
    dirScanner = -1;
  } else if (posScanner <= 0) {
    posScanner = 0;
    dirScanner = 1;
  }
}

void entrarModoAguardando(bool resetarHistorico) {
  travado = false;
  telaAtual = TELA_AGUARDANDO;
  if (resetarHistorico) {
    ultimaClasseTravada = 'W';
  }
  digitalWrite(PIN_LED_AMARELO, LOW);
  digitalWrite(PIN_LED_VERDE, HIGH);
  if (PIN_LED_EXTRA >= 0) digitalWrite(PIN_LED_EXTRA, LOW);

  escreverLinhaFixa(0, "ESTEIRA PRONTA ");
  desenharIconeCanal(15, 0);
  posScanner = 0;
  dirScanner = 1;
  desenharScannerAguardando();
  ultimaAnimMs = millis();
}

void desenharBarraTrava(unsigned long decorridoMs) {
  const int totalBlocos = 10;
  long restante = (long)TEMPO_TRAVA_MS - (long)decorridoMs;
  if (restante < 0) restante = 0;
  int cheios = (int)((restante * totalBlocos + TEMPO_TRAVA_MS - 1) / TEMPO_TRAVA_MS);
  if (cheios == ultimoNivelBarra) return;
  ultimoNivelBarra = cheios;

  lcd->setCursor(0, 1);
  lcd->print((classeAtual == 'B') ? "ORG [" : "REC [");
  for (int i = 0; i < totalBlocos; i++) {
    if (i < cheios) {
      lcd->write(CHAR_BLOCO);
    } else {
      lcd->print(" ");
    }
  }
  lcd->print("]");
}

void travarResultado(char tipo, int confianca) {
  travado = true;
  telaAtual = TELA_RESULTADO;
  classeAtual = tipo;
  confAtual = confianca;
  inicioTravaMs = millis();
  ultimoItemMs = inicioTravaMs;
  ultimoNivelBarra = -1;

  digitalWrite(PIN_LED_AMARELO, HIGH);
  digitalWrite(PIN_LED_VERDE, HIGH);
  if (PIN_LED_EXTRA >= 0) {
    digitalWrite(PIN_LED_EXTRA, (tipo == 'G') ? HIGH : LOW);
  }

  // Só toca o som se a esteira passou por WAIT ou se mudou de classe
  if (ultimaClasseTravada != tipo) {
    if (tipo == 'B') {
      tocarMelodia(SOM_MARIO_COGUMELO, sizeof(SOM_MARIO_COGUMELO) / sizeof(Nota));
    } else if (tipo == 'G') {
      tocarMelodia(SOM_MARIO_1UP, sizeof(SOM_MARIO_1UP) / sizeof(Nota));
    }
    ultimaClasseTravada = tipo;
  }

  String pct = String(confianca) + "%";
  String nome = (tipo == 'B') ? " BANANA" : " GARRAFA";
  while (nome.length() + pct.length() < 15) nome += " ";

  lcd->setCursor(0, 0);
  lcd->write((tipo == 'B') ? CHAR_BANANA : CHAR_GARRAFA);
  lcd->print((nome + pct).substring(0, 15));

  desenharBarraTrava(0);
}

// ===== Processamento de Comandos (Serial e Wi-Fi) =====
void processarComando(String cmd, uint8_t origem) {
  cmd.trim();
  cmd.toUpperCase();
  if (cmd.length() == 0) return;

  // Handshake / Keepalive Serial: sempre responde mesmo durante trava
  if (cmd == "PING" || cmd == "STATUS") {
    Serial.println("ESP_ESTEIRA_OK");
    notificarAtividade(origem, true);
    return;
  }

  // Teste rápido do buzzer (ignora trava)
  if (cmd == "BEEP") {
    notificarAtividade(origem, false);
    tocarMelodia(SOM_BOOT, sizeof(SOM_BOOT) / sizeof(Nota));
    return;
  }

  notificarAtividade(origem, false);

  if (travado) return;

  if (cmd == "WAIT") {
    // Se já está na tela de descanso (30s ocioso), mantém o descanso e apenas libera o histórico
    if (telaAtual == TELA_DESCANSO) {
      ultimaClasseTravada = 'W';
      return;
    }
    if (telaAtual != TELA_AGUARDANDO || ultimaClasseTravada != 'W') {
      entrarModoAguardando(true);
    }
    return;
  }

  int sep = cmd.indexOf(':');
  if (sep == 1 && (cmd[0] == 'B' || cmd[0] == 'G')) {
    int conf = constrain(cmd.substring(sep + 1).toInt(), 0, 100);
    travarResultado(cmd[0], conf);
  }
}

// ===== Handlers HTTP (Wi-Fi AP) =====
void handleStatus() {
  notificarAtividade(CANAL_WIFI, true);
  server.send(200, "text/plain", "ESP_ESTEIRA_OK");
}

void handleCmd() {
  if (!server.hasArg("c")) {
    server.send(400, "text/plain", "MISSING_ARG_C");
    return;
  }
  String cmd = server.arg("c");
  processarComando(cmd, CANAL_WIFI);
  server.send(200, "text/plain", "OK");
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_VERDE, OUTPUT);
  pinMode(PIN_LED_AMARELO, OUTPUT);
  if (PIN_LED_EXTRA >= 0) {
    pinMode(PIN_LED_EXTRA, OUTPUT);
    digitalWrite(PIN_LED_EXTRA, LOW);
  }

  // 1) Sobe o Wi-Fi AP ANTES do LCD (evita que o pico de RF/corrente do Wi-Fi
  //    dessincronize o barramento I2C 4-bit e gere caracteres japoneses no HD44780!)
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  IPAddress ip = WiFi.softAPIP();
  ipApStr = ip.toString();
  textoLetreiro = "   Wi-Fi: EsteiraPDI (" + ipApStr + ")  |  ou USB 115200   ";

  server.on("/status", HTTP_GET, handleStatus);
  server.on("/cmd", HTTP_GET, handleCmd);
  server.begin();

  delay(80); // Estabiliza alimentação após ligar rádio Wi-Fi

  // 2) Inicializa I2C a 50 kHz (muito mais imune a ruído EMI do Wi-Fi/buzzer)
  Wire.begin(21, 22);
  Wire.setClock(50000);
  Wire.setTimeOut(50);
  byte addr = buscarEnderecoI2C();
  lcd = new LiquidCrystal_I2C(addr, 16, 2);
  lcd->init();
  lcd->backlight();
  lcd->clear();
  registrarCaracteresCustomizados();

  // 3) Inicia tela de boas-vindas animada + bip curto (não-bloqueantes)
  ultimoItemMs = millis();
  mostrarTelaBoot();
  tocarMelodia(SOM_BOOT, sizeof(SOM_BOOT) / sizeof(Nota));

  Serial.println("ESP_ESTEIRA_OK");
  Serial.print("WIFI_AP_IP:");
  Serial.println(ipApStr);
}

void loop() {
  // 1) Atende requisições Wi-Fi HTTP (não bloqueante)
  server.handleClient();

  // 2) Fallback Serial USB sempre ativo em paralelo
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (bufferSerial.length() > 0) {
        processarComando(bufferSerial, CANAL_USB);
        bufferSerial = "";
      }
    } else if (bufferSerial.length() < 32) {
      bufferSerial += c;
    }
  }

  unsigned long agora = millis();

  // 3) Atualiza melodia do buzzer (não bloqueante)
  atualizarSom(agora);

  // 4) Detecta queda de conexão (12s sem comando nem keepalive PING /status)
  if (appConectado && !travado && (agora - ultimaAtividadeMs >= TIMEOUT_CONEXAO_MS)) {
    entrarModoAguardandoConexao(true);
  }

  // 5) Máquina de estados da interface LCD
  switch (telaAtual) {
    case TELA_BOOT: {
      unsigned long dt = agora - inicioTelaMs;
      if (dt >= TEMPO_BOOT_MS) {
        if (appConectado) {
          entrarModoAguardando(true);
        } else {
          entrarModoAguardandoConexao(false);
        }
      } else {
        int blocos = (int)((dt * 14) / TEMPO_BOOT_MS);
        if (blocos != ultimoNivelBarra) {
          ultimoNivelBarra = blocos;
          lcd->setCursor(1, 1);
          for (int i = 0; i < 14; i++) {
            if (i <= blocos) {
              lcd->write(CHAR_BLOCO);
            } else {
              lcd->print(" ");
            }
          }
        }
      }
      break;
    }

    case TELA_AGUARDANDO_CONEXAO:
      if (agora - ultimoItemMs >= TEMPO_DESCANSO_MS) {
        entrarModoDescanso();
        break;
      }
      if (agora - ultimaAnimMs >= INTERVALO_LETREIRO_MS) {
        ultimaAnimMs = agora;
        desenharLetreiro(textoLetreiro);
      }
      if (agora - ultimoPiscaMs >= INTERVALO_PISCA_MS) {
        ultimoPiscaMs = agora;
        estadoPisca = !estadoPisca;
        digitalWrite(PIN_LED_VERDE, estadoPisca ? HIGH : LOW);
        lcd->setCursor(15, 0);
        lcd->write(estadoPisca ? CHAR_WIFI : CHAR_USB);
      }
      break;

    case TELA_DESCANSO:
      if (agora - ultimaAnimMs >= INTERVALO_LETREIRO_MS) {
        ultimaAnimMs = agora;
        desenharLetreiro(textoDescanso);
      }
      if (agora - ultimoPiscaMs >= 1000) {
        ultimoPiscaMs = agora;
        estadoPisca = !estadoPisca;
        digitalWrite(PIN_LED_VERDE, estadoPisca ? HIGH : LOW);
      }
      break;

    case TELA_CONECTADO:
      if (agora - inicioTelaMs >= TEMPO_CONECTADO_MS) {
        entrarModoAguardando(false);
      }
      break;

    case TELA_RESULTADO: {
      unsigned long dt = agora - inicioTravaMs;
      if (dt >= TEMPO_TRAVA_MS) {
        entrarModoAguardando(false);
      } else {
        desenharBarraTrava(dt);
      }
      break;
    }

    case TELA_AGUARDANDO:
      if (agora - ultimoItemMs >= TEMPO_DESCANSO_MS) {
        entrarModoDescanso();
        break;
      }
      if (agora - ultimaAnimMs >= INTERVALO_SCANNER_MS) {
        ultimaAnimMs = agora;
        desenharScannerAguardando();
      }
      if (agora - ultimoPiscaMs >= INTERVALO_PISCA_MS) {
        ultimoPiscaMs = agora;
        estadoPisca = !estadoPisca;
        digitalWrite(PIN_LED_VERDE, estadoPisca ? HIGH : LOW);
      }
      break;
  }
}
