/*
 * Esteira PDI — Firmware Dual (Wi-Fi AP + Fallback Serial USB) para ESP32 DevKit V1
 * Interface animada no LCD 16x2 + Modo Reconexão com Letreiro + Player Chiptune (Mario)
 *
 * Hardware (Pinout Real):
 *   - LCD 16x2 I2C (SDA=GPIO 21, SCL=GPIO 22 — endereço 0x27/0x3F autodetectado)
 *   - LED Amarelo  (D14) — Esquerda: Banana (Orgânico) — pisca rápido e trava fixo
 *   - LED Verde    (D12) — Meio: Garrafa PET (Reciclável) — pisca c/ Vermelho em espera; fixo em Garrafa
 *   - LED Vermelho (D16) — Direita: Status / Espera — efeito vai-e-vem na conexão; pisca c/ Verde em espera
 *   - Buzzer       (D26) — Buzzer passivo: Boot curto, Mario Cogumelo ('B'), Mario 1-Up ('G')
 *
 * Dinâmica Visual dos LEDs:
 *   - Boot / Aguardando conexão / Descanso: vai-e-vem Amarelo -> Verde -> Vermelho -> Verde -> Amarelo
 *   - App conectado (pronto/aguardando): Verde + Vermelho piscando juntos
 *   - Banana ('B', 2s): piscada dupla rápida no Amarelo e trava fixo no Amarelo
 *   - Garrafa ('G', 2s): trava fixo no Verde
 *
 * Modos simultâneos:
 *   1. Wi-Fi Access Point próprio (não depende de roteador/internet):
 *        SSID: EsteiraPDI | Senha: 12345678 | IP fixo: 192.168.4.1
 *        - GET http://192.168.4.1/status       -> 200 "ESP_ESTEIRA_OK"
 *        - GET http://192.168.4.1/cmd?c=B:95   -> Banana (Cogumelo do Mario)
 *        - GET http://192.168.4.1/cmd?c=G:92   -> Garrafa (1-Up do Mario)
 *        - GET http://192.168.4.1/cmd?c=WAIT   -> Libera para o próximo item
 *        - GET http://192.168.4.1/cmd?c=BEEP   -> Teste rápido do buzzer
 *        - GET http://192.168.4.1/cmd?c=RESYNC -> Ressincroniza barramento LCD I2C
 *   2. Serial USB (115200 baud) — fallback automático sempre ativo em paralelo:
 *        - Aceita exatamente os mesmos comandos terminados por '\n' (incluindo PING/STATUS/BEEP/RESYNC).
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
void definirLeds(bool amarelo, bool verde, bool vermelho);
void atualizarLedVaiEVem(unsigned long agora, unsigned long intervaloMs);
void ressincronizarLCD(bool limpar);
void ressincronizarLCDSeNecessario();
void redesenharTelaAtual();

// ===== Configuração do Access Point Wi-Fi =====
const char* AP_SSID = "EsteiraPDI";
const char* AP_PASS = "12345678"; // mínimo 8 caracteres

// ===== Pinout Real do Hardware =====
const int PIN_LED_AMARELO  = 14; // D14 — Esquerda: Banana (Orgânico)
const int PIN_LED_VERDE    = 12; // D12 — Meio: Garrafa PET (Reciclável)
const int PIN_LED_VERMELHO = 16; // D16 — Direita: Status / Espera
const int PIN_BUZZER       = 26; // D26 — Buzzer passivo (melodias chiptune)

// ===== Tempos (ms) =====
const unsigned long TEMPO_TRAVA_MS            = 2000;
const unsigned long TEMPO_BOOT_MS             = 1500;
const unsigned long TEMPO_CONECTADO_MS        = 1200;
const unsigned long TIMEOUT_CONEXAO_MS        = 12000; // 12s sem atividade -> modo reconexão
const unsigned long TEMPO_DESCANSO_MS         = 30000; // 30s sem passar item -> tela padrão de boas-vindas
const unsigned long INTERVALO_SCANNER_MS      = 300;
const unsigned long INTERVALO_LETREIRO_MS     = 380;
const unsigned long INTERVALO_PISCA_MS        = 500;
const unsigned long INTERVALO_VAI_VEM_BOOT_MS = 220;
const unsigned long INTERVALO_VAI_VEM_CONN_MS = 240;
const unsigned long INTERVALO_VAI_VEM_DESC_MS = 340;
const unsigned long INTERVALO_RESYNC_LCD_MS   = 45000; // Auto-ressincroniza LCD ocioso a cada 45s
const unsigned long TEMPO_WAIT_LIMPAR_MS      = 1500;  // 1,5s sem objeto para liberar repetição da mesma classe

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
    tone(PIN_BUZZER, melodiaAtual[0].freq, melodiaAtual[0].duracao + 25);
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
      tone(PIN_BUZZER, melodiaAtual[melodiaIdx].freq, melodiaAtual[melodiaIdx].duracao + 25);
    } else {
      noTone(PIN_BUZZER);
    }
  }
}

// ===== Estados da Interface LCD e LEDs =====
uint8_t telaAtual = TELA_BOOT;
uint8_t canalAtivo = CANAL_NENHUM;
bool appConectado = false;
bool jaConectouAntes = false;
bool emReconexao = false;

String bufferSerial = "";
unsigned long inicioTelaMs = 0;
unsigned long ultimaAtividadeMs = 0;
unsigned long ultimoItemMs = 0;
unsigned long ultimoPiscaMs = 0;
unsigned long ultimaAnimMs = 0;
unsigned long inicioTravaMs = 0;
unsigned long ultimoVaiEVemMs = 0;
unsigned long ultimoResyncLcdMs = 0;
unsigned long inicioWaitMs = 0;

bool estadoPisca = false;
bool travado = false;
char ultimaClasseTravada = 'W'; // Evita re-apitar se o mesmo objeto continuar parado após 2s
char classeAtual = 'W';
int confAtual = 0;
uint8_t passoVaiEVem = 0;

// Animações da linha 1
int posScanner = 0;
int dirScanner = 1;
int posLetreiro = 0;
int ultimoNivelBarra = -1;

// Cache 2x16 do LCD (reduz drasticamente o tráfego I2C)
byte enderecoLcd = 0x27;
uint8_t cacheLinha[2][16];
bool cacheValido[2] = {false, false};

// ===== Controle dos 3 LEDs =====
void definirLeds(bool amarelo, bool verde, bool vermelho) {
  digitalWrite(PIN_LED_AMARELO,  amarelo  ? HIGH : LOW);
  digitalWrite(PIN_LED_VERDE,    verde    ? HIGH : LOW);
  digitalWrite(PIN_LED_VERMELHO, vermelho ? HIGH : LOW);
}

void atualizarLedVaiEVem(unsigned long agora, unsigned long intervaloMs) {
  if (agora - ultimoVaiEVemMs < intervaloMs) return;
  ultimoVaiEVemMs = agora;
  passoVaiEVem = (passoVaiEVem + 1) % 4;
  switch (passoVaiEVem) {
    case 0: definirLeds(true,  false, false); break; // Amarelo
    case 1: definirLeds(false, true,  false); break; // Verde
    case 2: definirLeds(false, false, true ); break; // Vermelho
    case 3: definirLeds(false, true,  false); break; // Verde (volta)
  }
}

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

void ressincronizarLCD(bool limpar) {
  if (lcd == nullptr) return;
  pararSom(); // Garante que o buzzer nunca fique preso durante reinicialização I2C
  lcd->init();
  // Aplicado APÓS lcd->init(), pois a biblioteca chama Wire.begin() e reseta para 100 kHz
  Wire.setClock(50000);
  Wire.setTimeOut(15);
  lcd->backlight();
  registrarCaracteresCustomizados();
  if (limpar) {
    lcd->clear();
  }
  cacheValido[0] = false;
  cacheValido[1] = false;
  ultimoResyncLcdMs = millis();
}

void ressincronizarLCDSeNecessario() {
  if (millis() - ultimoResyncLcdMs >= 10000) {
    ressincronizarLCD(false);
  }
}

void escreverLinhaRaw(int linha, const uint8_t buf[16]) {
  if (lcd == nullptr || linha < 0 || linha > 1) return;
  int cursorAtual = -1;
  for (int col = 0; col < 16; col++) {
    if (!cacheValido[linha] || cacheLinha[linha][col] != buf[col]) {
      if (cursorAtual != col) {
        lcd->setCursor(col, linha);
      }
      lcd->write(buf[col]);
      cacheLinha[linha][col] = buf[col];
      cursorAtual = col + 1;
    }
  }
  cacheValido[linha] = true;
}

void escreverCelula(int col, int linha, uint8_t val) {
  if (lcd == nullptr || col < 0 || col > 15 || linha < 0 || linha > 1) return;
  if (cacheValido[linha] && cacheLinha[linha][col] == val) return;
  lcd->setCursor(col, linha);
  lcd->write(val);
  cacheLinha[linha][col] = val;
}

void escreverLinhaFixa(int linha, const String& texto) {
  uint8_t buf[16];
  int n = texto.length();
  for (int i = 0; i < 16; i++) {
    buf[i] = (i < n) ? (uint8_t)texto[i] : (uint8_t)' ';
  }
  escreverLinhaRaw(linha, buf);
}

void desenharIconeCanal(int col, int linha) {
  uint8_t icone = (uint8_t)' ';
  if (canalAtivo == CANAL_WIFI) {
    icone = CHAR_WIFI;
  } else if (canalAtivo == CANAL_USB) {
    icone = CHAR_USB;
  }
  escreverCelula(col, linha, icone);
}

// ===== Telas da Interface =====
void mostrarTelaBoot() {
  telaAtual = TELA_BOOT;
  inicioTelaMs = millis();
  ultimoNivelBarra = -1;
  passoVaiEVem = 0;
  ultimoVaiEVemMs = inicioTelaMs;
  definirLeds(true, false, false);
  escreverLinhaFixa(0, " > ESTEIRA PDI <");
  escreverLinhaFixa(1, "[              ]");
}

void desenharLetreiro(const String& texto, bool avancar) {
  int n = texto.length();
  if (n <= 16) {
    escreverLinhaFixa(1, texto);
    return;
  }
  uint8_t buf[16];
  for (int i = 0; i < 16; i++) {
    buf[i] = (uint8_t)texto[(posLetreiro + i) % n];
  }
  escreverLinhaRaw(1, buf);
  if (avancar) {
    posLetreiro = (posLetreiro + 1) % n;
  }
}

void entrarModoDescanso() {
  travado = false;
  inicioWaitMs = 0;
  ultimaClasseTravada = 'W';
  telaAtual = TELA_DESCANSO;
  inicioTelaMs = millis();
  posLetreiro = 0;

  passoVaiEVem = 0;
  ultimoVaiEVemMs = inicioTelaMs;
  definirLeds(true, false, false);

  ressincronizarLCDSeNecessario();
  uint8_t buf0[16];
  const char* txt = "  BEM-VINDO!  ";
  buf0[0] = CHAR_BANANA;
  for (int i = 0; i < 14; i++) buf0[1 + i] = (uint8_t)txt[i];
  buf0[15] = CHAR_GARRAFA;
  escreverLinhaRaw(0, buf0);
  desenharLetreiro(textoDescanso, true);
  ultimaAnimMs = millis();
}

void entrarModoAguardandoConexao(bool caiuConexao) {
  travado = false;
  appConectado = false;
  canalAtivo = CANAL_NENHUM;
  inicioWaitMs = 0;
  ultimaClasseTravada = 'W';
  emReconexao = caiuConexao;
  telaAtual = TELA_AGUARDANDO_CONEXAO;
  inicioTelaMs = millis();
  ultimoItemMs = inicioTelaMs;
  posLetreiro = 0;

  passoVaiEVem = 0;
  ultimoVaiEVemMs = inicioTelaMs;
  definirLeds(true, false, false);

  ressincronizarLCDSeNecessario();
  if (caiuConexao) {
    escreverLinhaFixa(0, "RECONECTANDO... ");
    tocarMelodia(SOM_DESCONECTADO, sizeof(SOM_DESCONECTADO) / sizeof(Nota));
  } else {
    escreverLinhaFixa(0, "AGUARD. CONEXAO ");
  }
  desenharLetreiro(textoLetreiro, true);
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
    definirLeds(false, true, true); // Verde + Vermelho acesos durante confirmação

    ressincronizarLCDSeNecessario();
    uint8_t buf0[16], buf1[16];
    const char* l0 = " APP CONECTADO ";
    buf0[0] = CHAR_CHECK;
    for (int i = 0; i < 15; i++) buf0[1 + i] = (uint8_t)l0[i];
    const char* l1 = (origem == CANAL_WIFI) ? " Modo Wi-Fi AP " : " Modo SerialUSB";
    buf1[0] = (origem == CANAL_WIFI) ? CHAR_WIFI : CHAR_USB;
    for (int i = 0; i < 15; i++) buf1[1 + i] = (uint8_t)l1[i];
    escreverLinhaRaw(0, buf0);
    escreverLinhaRaw(1, buf1);

    tocarMelodia(SOM_CONECTADO, sizeof(SOM_CONECTADO) / sizeof(Nota));
  } else if (telaAtual == TELA_AGUARDANDO && mudouCanal) {
    desenharIconeCanal(15, 0);
  }
}

void desenharScannerAguardando() {
  const int larguraInterna = 14; // colunas 1..14
  const int tamCursor = 3;
  uint8_t buf[16];
  buf[0] = (uint8_t)'[';
  for (int i = 0; i < larguraInterna; i++) {
    buf[1 + i] = (i >= posScanner && i < posScanner + tamCursor) ? CHAR_BLOCO : (uint8_t)' ';
  }
  buf[15] = (uint8_t)']';
  escreverLinhaRaw(1, buf);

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
  estadoPisca = true;
  ultimoPiscaMs = millis();
  definirLeds(false, true, true); // Verde + Vermelho piscando juntos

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

  uint8_t buf[16];
  const char* prefix = (classeAtual == 'B') ? "ORG [" : "REC [";
  for (int i = 0; i < 5; i++) buf[i] = (uint8_t)prefix[i];
  for (int i = 0; i < totalBlocos; i++) {
    buf[5 + i] = (i < cheios) ? CHAR_BLOCO : (uint8_t)' ';
  }
  buf[15] = (uint8_t)']';
  escreverLinhaRaw(1, buf);
}

void travarResultado(char tipo, int confianca) {
  travado = true;
  inicioWaitMs = 0;
  telaAtual = TELA_RESULTADO;
  classeAtual = tipo;
  confAtual = confianca;
  inicioTravaMs = millis();
  ultimoItemMs = inicioTravaMs;
  ultimoNivelBarra = -1;

  // Banana: começa piscando Amarelo rápido; Garrafa: Verde fixo
  if (tipo == 'B') {
    definirLeds(true, false, false);
  } else {
    definirLeds(false, true, false);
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
  String linha = (nome + pct).substring(0, 15);

  uint8_t buf0[16];
  buf0[0] = (tipo == 'B') ? CHAR_BANANA : CHAR_GARRAFA;
  for (int i = 0; i < 15; i++) {
    buf0[1 + i] = (i < (int)linha.length()) ? (uint8_t)linha[i] : (uint8_t)' ';
  }
  escreverLinhaRaw(0, buf0);

  desenharBarraTrava(0);
}

void redesenharTelaAtual() {
  switch (telaAtual) {
    case TELA_AGUARDANDO_CONEXAO:
      escreverLinhaFixa(0, emReconexao ? "RECONECTANDO... " : "AGUARD. CONEXAO ");
      escreverCelula(15, 0, estadoPisca ? CHAR_WIFI : CHAR_USB);
      desenharLetreiro(textoLetreiro, false);
      break;
    case TELA_DESCANSO: {
      uint8_t buf0[16];
      const char* txt = "  BEM-VINDO!  ";
      buf0[0] = CHAR_BANANA;
      for (int i = 0; i < 14; i++) buf0[1 + i] = (uint8_t)txt[i];
      buf0[15] = CHAR_GARRAFA;
      escreverLinhaRaw(0, buf0);
      desenharLetreiro(textoDescanso, false);
      break;
    }
    case TELA_AGUARDANDO:
      escreverLinhaFixa(0, "ESTEIRA PRONTA ");
      desenharIconeCanal(15, 0);
      desenharScannerAguardando();
      break;
  }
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

  // Ressincronização manual do LCD via Serial/Wi-Fi
  if (cmd == "RESYNC") {
    notificarAtividade(origem, false);
    if (!travado) {
      ressincronizarLCD(false);
      redesenharTelaAtual();
    }
    return;
  }

  notificarAtividade(origem, false);

  if (travado) return;

  if (cmd == "WAIT") {
    if (inicioWaitMs == 0) {
      inicioWaitMs = millis();
    }
    bool tempoLimparAtingido = (millis() - inicioWaitMs >= TEMPO_WAIT_LIMPAR_MS);

    // Se já está na tela de descanso (30s ocioso), mantém o descanso e libera o histórico após debounce
    if (telaAtual == TELA_DESCANSO) {
      if (tempoLimparAtingido) {
        ultimaClasseTravada = 'W';
      }
      return;
    }
    if (telaAtual != TELA_AGUARDANDO) {
      entrarModoAguardando(tempoLimparAtingido);
    } else if (tempoLimparAtingido && ultimaClasseTravada != 'W') {
      ultimaClasseTravada = 'W';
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
  pinMode(PIN_LED_AMARELO,  OUTPUT);
  pinMode(PIN_LED_VERDE,    OUTPUT);
  pinMode(PIN_LED_VERMELHO, OUTPUT);
  definirLeds(false, false, false);

  // Teste rápido inicial do LED vermelho (2 piscadas fortes antes de tudo)
  definirLeds(false, false, true);
  delay(450);
  definirLeds(false, false, false);
  delay(150);
  definirLeds(false, false, true);
  delay(450);
  definirLeds(false, false, false);

  // 1) Sobe o Wi-Fi AP ANTES do LCD e com potência reduzida de bancada (evita picos de RF/corrente)
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  WiFi.setTxPower(WIFI_POWER_11dBm);
  IPAddress ip = WiFi.softAPIP();
  ipApStr = ip.toString();
  textoLetreiro = "   Wi-Fi: EsteiraPDI (" + ipApStr + ")  |  ou USB 115200   ";

  server.on("/status", HTTP_GET, handleStatus);
  server.on("/cmd", HTTP_GET, handleCmd);
  server.begin();

  delay(80); // Estabiliza alimentação após ligar rádio Wi-Fi

  // 2) Inicializa I2C a 50 kHz (Wire.setClock aplicado APÓS lcd->init() via ressincronizarLCD)
  Wire.begin(21, 22);
  enderecoLcd = buscarEnderecoI2C();
  lcd = new LiquidCrystal_I2C(enderecoLcd, 16, 2);
  ressincronizarLCD(true);

  // 3) Inicia tela de boas-vindas animada (silenciosa no boot; som só no comando BEEP ou detecções)
  ultimoItemMs = millis();
  mostrarTelaBoot();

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

  // 5) Máquina de estados da interface LCD + LEDs
  switch (telaAtual) {
    case TELA_BOOT: {
      atualizarLedVaiEVem(agora, INTERVALO_VAI_VEM_BOOT_MS);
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
          uint8_t buf[16];
          buf[0] = (uint8_t)'[';
          for (int i = 0; i < 14; i++) {
            buf[1 + i] = (i <= blocos) ? CHAR_BLOCO : (uint8_t)' ';
          }
          buf[15] = (uint8_t)']';
          escreverLinhaRaw(1, buf);
        }
      }
      break;
    }

    case TELA_AGUARDANDO_CONEXAO:
      if (agora - ultimoItemMs >= TEMPO_DESCANSO_MS) {
        entrarModoDescanso();
        break;
      }
      atualizarLedVaiEVem(agora, INTERVALO_VAI_VEM_CONN_MS);
      if (melodiaAtual == nullptr && (agora - ultimoResyncLcdMs >= INTERVALO_RESYNC_LCD_MS)) {
        ressincronizarLCD(false);
        redesenharTelaAtual();
      }
      if (agora - ultimaAnimMs >= INTERVALO_LETREIRO_MS) {
        ultimaAnimMs = agora;
        desenharLetreiro(textoLetreiro, true);
      }
      if (agora - ultimoPiscaMs >= INTERVALO_PISCA_MS) {
        ultimoPiscaMs = agora;
        estadoPisca = !estadoPisca;
        escreverCelula(15, 0, estadoPisca ? CHAR_WIFI : CHAR_USB);
      }
      break;

    case TELA_DESCANSO:
      atualizarLedVaiEVem(agora, INTERVALO_VAI_VEM_DESC_MS);
      if (ultimaClasseTravada != 'W' && inicioWaitMs > 0 && (agora - inicioWaitMs >= TEMPO_WAIT_LIMPAR_MS)) {
        ultimaClasseTravada = 'W';
      }
      if (melodiaAtual == nullptr && (agora - ultimoResyncLcdMs >= INTERVALO_RESYNC_LCD_MS)) {
        ressincronizarLCD(false);
        redesenharTelaAtual();
      }
      if (agora - ultimaAnimMs >= INTERVALO_LETREIRO_MS) {
        ultimaAnimMs = agora;
        desenharLetreiro(textoDescanso, true);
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
        if (classeAtual == 'B') {
          // Piscada dupla rápida nos primeiros 360 ms, depois Amarelo fixo
          if (dt < 360) {
            bool aceso = ((dt / 90) % 2) == 0;
            definirLeds(aceso, false, false);
          } else {
            definirLeds(true, false, false);
          }
        } else {
          // Garrafa: somente Verde fixo
          definirLeds(false, true, false);
        }
        desenharBarraTrava(dt);
      }
      break;
    }

    case TELA_AGUARDANDO:
      if (agora - ultimoItemMs >= TEMPO_DESCANSO_MS) {
        entrarModoDescanso();
        break;
      }
      if (ultimaClasseTravada != 'W' && inicioWaitMs > 0 && (agora - inicioWaitMs >= TEMPO_WAIT_LIMPAR_MS)) {
        ultimaClasseTravada = 'W';
      }
      if (melodiaAtual == nullptr && (agora - ultimoResyncLcdMs >= INTERVALO_RESYNC_LCD_MS)) {
        ressincronizarLCD(false);
        redesenharTelaAtual();
      }
      if (agora - ultimaAnimMs >= INTERVALO_SCANNER_MS) {
        ultimaAnimMs = agora;
        desenharScannerAguardando();
      }
      if (agora - ultimoPiscaMs >= INTERVALO_PISCA_MS) {
        ultimoPiscaMs = agora;
        estadoPisca = !estadoPisca;
        definirLeds(false, estadoPisca, estadoPisca); // Verde + Vermelho piscando juntos
      }
      break;
  }
}
