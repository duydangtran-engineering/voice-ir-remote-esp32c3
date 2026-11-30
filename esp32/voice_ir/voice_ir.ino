// Voice_ir trên ESP32-C3: nghe micro INMP441 -> định vị từ -> trích
// 294 đặc trưng -> Random Forest -> phát mã IR + buzzer kêu 1 tiếng.
// Logic quyết định giống src/live_demo.py; trích đặc trưng giống
// src/features.py (đã kiểm chứng bằng host_test/ trên PC).
//
// Arduino IDE (core esp32 3.x):
//   Board: "ESP32C3 Dev Module"
//   USB CDC On Boot: Disabled   <- board này ra USB qua chip CH340 (UART0),
//                                  Enabled thì Serial không in ra COM được
//   Partition Scheme: "Huge APP (3MB No OTA/1MB SPIFFS)"   (model ~1.2 MB)
//
// Bật nguồn -> đo tiếng nền 1 giây (giữ im lặng) -> buzzer kêu 2 tiếng ngắn
// = sẵn sàng nghe. Mỗi lệnh nhận ra -> phát IR -> buzzer kêu 1 tiếng.
// Cần thư viện IRremoteESP8266 2.9.0 (Tools > Manage Libraries).
// Chạy được cả khi không cắm máy tính. Xem debug: Serial Monitor 921600 baud
// (chọn "New Line") hoặc src/esp32_monitor.py; gõ "h" để xem danh sách lệnh.
#define SERIAL_BAUD 921600   // 115200 không đủ nhanh cho lệnh "rec" (thu âm 16 kHz)
#include <ESP_I2S.h>

#include "voice_detect.h"
#include "voice_feature_tables.h"
#include "voice_features.h"
#include "voice_model.h"
#include "voice_test_vectors.h"

// ---- nối dây -----------------------------------------------------------
// INMP441: VDD -> 3V3, GND -> GND, L/R -> GND (kênh trái),
//          SCK -> GPIO5, WS -> GPIO6, SD -> GPIO7
#define PIN_I2S_BCLK 5
#define PIN_I2S_WS 6
#define PIN_I2S_DIN 7
// LED IR 3mm qua transistor 2N2222 (NPN, mức CAO = LED sáng):
//   GPIO1 -> điện trở 1k -> chân B;  chân E -> GND
//   5V -> điện trở 68-100 ohm -> chân dài (+) LED IR -> chân ngắn (-) -> chân C
#define PIN_IR 1
#define PIN_BUZZER 4
// Mắt thu IR (VS1838B...) để học mã remote bằng lệnh "hoc", không bắt buộc:
//   OUT -> GPIO3, VCC -> 3V3, GND -> GND
#define PIN_IR_RX 3
#define PIN_LED 8           // LED trên board Supermini, sáng khi kéo xuống LOW
// INMP441 trả 24 bit trong khung 32 bit. >>16 ra int16 nhưng nhỏ tiếng;
// >>14 = khuếch đại x4. PHẢI giống lúc thu dữ liệu train bằng lệnh "rec".
#define MIC_SHIFT 14

// ---- điều khiển (mã IR của từng hãng: ir_remote.cpp) --------------------
// Mặc định điều khiển ĐIỀU HÒA:  bật / tắt / "tăng" = lạnh hơn 1 độ /
//                                "giảm" = bớt lạnh 1 độ
// "mode" chuyển qua lại TIVI:     bật / tắt / tăng / giảm âm lượng
// Chỉ lệnh "mode" mới đổi thiết bị ("tắt" không còn tự quay về điều hòa).
// Gõ "ir 1".."ir 5" trong Serial để thử như khi nói bật/tắt/tăng/giảm/mode.
#include "ir_remote.h"
static ir_target_t g_target = TARGET_AC;

// Chế độ + nhiệt độ được chép vào RTC RAM sau mỗi lần đổi. Vùng này giữ nguyên
// khi chip tự reset (crash, sụt áp, watchdog) nhưng mất khi cắm nguồn lại, nên:
// cắm nguồn -> luôn về điều hòa; reset ngoài ý muốn -> giữ chế độ đang dùng.
#define RTC_MAGIC 0x56495231u
RTC_NOINIT_ATTR static uint32_t s_rtc_magic;
RTC_NOINIT_ATTR static uint32_t s_rtc_target;
RTC_NOINIT_ATTR static int32_t s_rtc_temp;

static void save_state() {
    s_rtc_target = g_target;
    s_rtc_temp = ir_ac_temp();
    s_rtc_magic = RTC_MAGIC;
}

static const char *reset_reason_name(esp_reset_reason_t r) {
    switch (r) {
        case ESP_RST_POWERON:   return "cap nguon / nut RESET / mo cong COM (DTR-RTS)";
        case ESP_RST_SW:        return "phan mem goi restart";
        case ESP_RST_PANIC:     return "CRASH (loi chuong trinh)";
        case ESP_RST_INT_WDT:   return "watchdog ngat";
        case ESP_RST_TASK_WDT:  return "watchdog task";
        case ESP_RST_WDT:       return "watchdog khac";
        case ESP_RST_BROWNOUT:  return "SUT AP NGUON (brownout)";
        case ESP_RST_DEEPSLEEP: return "thuc day tu deep sleep";
        default:                return "khong ro";
    }
}

// Gọi đầu setup(): in lý do khởi động, khôi phục chế độ nếu chip tự reset.
static void restore_state() {
    esp_reset_reason_t r = esp_reset_reason();
    bool unexpected = r != ESP_RST_POWERON;
    Serial.printf("%sLy do khoi dong: %s%s\r\n", unexpected ? C_RED : C_DIM, reset_reason_name(r), C_RST);
    if (unexpected && s_rtc_magic == RTC_MAGIC) {
        g_target = s_rtc_target == TARGET_TV ? TARGET_TV : TARGET_AC;
        ir_ac_set_temp(s_rtc_temp);
        Serial.printf("%sKhoi phuc che do truoc khi reset: %s, %d do C%s\r\n", C_MAGENTA,
                      g_target == TARGET_TV ? "TIVI" : "DIEU HOA", ir_ac_temp(), C_RST);
    }
    save_state();
}

// ---- quyết định (giống live_demo.py); chỉnh lúc chạy bằng lệnh Serial --
static float g_threshold = 0.40f;   // xác suất tối thiểu của lớp thắng ("th 0.5")
static float g_margin = 0.0f;       // hơn á quân tối thiểu ("mg 0.15")
#define NOISE_MULTIPLE 3.0f         // giọng nói = to hơn tiếng nền chừng này lần
#define GATE_FLOOR 0.003f
#define BLOCK_MS 20
#define SILENCE_MS 150
#define PRE_ROLL_MS 120
#define REFRACTORY_MS 600
#define CALIBRATE_MS 1000

#define BLOCK (VF_SAMPLE_RATE * BLOCK_MS / 1000)          // 320 mẫu
#define PRE_ROLL_BLOCKS (PRE_ROLL_MS / BLOCK_MS)           // 6
#define SILENCE_BLOCKS (SILENCE_MS / BLOCK_MS)             // 7
#define MAX_BLOCKS ((VD_MAX_WORD_MS + PRE_ROLL_MS) / BLOCK_MS + 1)

static I2SClass i2s;
static int32_t s_raw[BLOCK];
static int16_t s_capture[MAX_BLOCKS * BLOCK];   // đoạn đang bắt (kèm pre-roll)
static float s_clip[VF_CLIP_SAMPLES];
static float s_feat[VOICE_N_FEATURES];
static float s_proba[VOICE_N_CLASSES];
static float g_gate;
static bool g_verbose = true;   // "d": in cả âm thanh bị bỏ qua
static bool g_meter = false;    // "m": in mức âm lượng liên tục

static const char *ACTION_NAMES[] = {"IGNORE", "POWER_ON", "POWER_OFF",
                                     "VOLUME_UP", "VOLUME_DOWN", "MODE_SWITCH"};

// ---- màu log: xanh lá = đã phát lệnh, vàng = bị bỏ qua, đỏ = lỗi, xám = trạng thái.
// Serial Monitor của Arduino IDE không hiểu mã màu (hiện ký tự lạ): gõ "mau" để tắt.
bool g_color = true;
const char *ansi(const char *code) { return g_color ? code : ""; }

// ---- buzzer / LED -------------------------------------------------------
static void beep(int times, int ms) {
    for (int i = 0; i < times; i++) {
        tone(PIN_BUZZER, 2000, ms);   // buzzer thụ động cần tần số; chủ động vẫn kêu
        digitalWrite(PIN_LED, LOW);
        delay(ms);
        noTone(PIN_BUZZER);
        digitalWrite(PIN_BUZZER, LOW);
        digitalWrite(PIN_LED, HIGH);
        if (i + 1 < times) delay(ms);
    }
}

static void do_action(voice_action_t action) {
    if (action == ACT_IGNORE) return;
    bool ac = g_target == TARGET_AC;
    Serial.printf("  %slenh %s%s, dang dieu khien %s%s%s\r\n", C_GREEN, ACTION_NAMES[action], C_RST,
                  C_CYAN, ac ? "DIEU HOA" : "TIVI", C_RST);
    switch (action) {
        case ACT_POWER_ON:
            if (ac) ir_ac_power(true); else ir_tv_power(true);
            break;
        case ACT_POWER_OFF:
            if (ac) ir_ac_power(false); else ir_tv_power(false);
            // Đã tắt tính năng "tắt tivi xong quay về điều hòa": giờ chỉ lệnh
            // "mode" mới đổi thiết bị. Muốn bật lại thì bỏ comment 4 dòng dưới.
            // if (!ac) {
            //     g_target = TARGET_AC;
            //     Serial.printf("  %s-> ve dieu khien DIEU HOA (vi vua tat tivi)%s\r\n", C_MAGENTA, C_RST);
            // }
            break;
        case ACT_VOLUME_UP:         // "tăng": điều hòa lạnh hơn / tivi to hơn
            if (ac) ir_ac_change_temp(-1); else ir_tv_volume(true);
            break;
        case ACT_VOLUME_DOWN:       // "giảm": điều hòa bớt lạnh / tivi nhỏ hơn
            if (ac) ir_ac_change_temp(+1); else ir_tv_volume(false);
            break;
        case ACT_MODE_SWITCH:       // không phát IR, chỉ đổi thiết bị
            g_target = ac ? TARGET_TV : TARGET_AC;
            save_state();
            Serial.printf("  %s-> chuyen sang dieu khien %s (lenh mode)%s\r\n", C_MAGENTA,
                          ac ? "TIVI" : "DIEU HOA", C_RST);
            beep(ac ? 2 : 1, ac ? 80 : 250);   // 2 tiếng ngắn = tivi, 1 tiếng dài = điều hòa
            return;
        default:
            return;
    }
    save_state();
    beep(1, 120);
}

// ---- micro --------------------------------------------------------------
// Đọc 1 block 20 ms, lọc thông cao, đổi sang int16, trả về RMS (thang [0, 1]).
// INMP441 có độ lệch DC + trôi chậm (đo được: 92% năng lượng < 100 Hz lúc
// phòng yên lặng, mới bật còn lớn hơn) làm ngưỡng âm lượng vọt lên ~1.1 và
// không lệnh nào lọt qua. Bộ chặn DC y = x - x[-1] + 0.98*y[-1] (cắt ~50 Hz)
// bỏ phần đó, giống điện thoại đã làm với dữ liệu train.
static float read_block(int16_t *out) {
    static float hp_x = 0.0f, hp_y = 0.0f;
    size_t got = i2s.readBytes((char *)s_raw, sizeof(s_raw)) / sizeof(int32_t);
    float acc = 0.0f;
    for (int i = 0; i < BLOCK; i++) {
        float x = i < (int)got ? (float)(s_raw[i] >> MIC_SHIFT) : hp_x;
        hp_y = x - hp_x + 0.98f * hp_y;
        hp_x = x;
        int32_t v = (int32_t)lrintf(hp_y);
        v = v > 32767 ? 32767 : (v < -32768 ? -32768 : v);
        out[i] = (int16_t)v;
        float f = v / 32768.0f;
        acc += f * f;
    }
    return sqrtf(acc / BLOCK);
}

static int cmp_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static void calibrate() {
    Serial.printf("%sDang do tieng nen phong, giu im lang 1 giay...%s\r\n", C_DIM, C_RST);
    const int n = CALIBRATE_MS / BLOCK_MS;
    float levels[n];
    for (int i = 0; i < n; i++) levels[i] = read_block(s_capture);
    qsort(levels, n, sizeof(float), cmp_float);
    float room = levels[n / 2];
    g_gate = max(room * NOISE_MULTIPLE, GATE_FLOOR);
    Serial.printf("Muc nen phong %.4f -> nguong giong noi %.4f\r\n", room, g_gate);
    if (levels[n - 1] == 0.0f)
        Serial.printf("%s!! Micro tra ve toan so 0: kiem tra day SCK/WS/SD, VDD 3V3, L/R noi GND%s\r\n", C_RED, C_RST);
    else if (room < 0.0005f)
        Serial.printf("%s!! Micro rat nho: thu tang MIC_SHIFT (13 hoac 12)%s\r\n", C_RED, C_RST);
}

// ---- phân loại ------------------------------------------------------------
// Trả về chỉ số lớp thắng, hoặc -1 nếu phải im lặng (in lý do nếu verbose).
static int classify(float *clip) {
    uint32_t t0 = millis();
    voice_extract_features(clip, s_feat);
    voice_model_predict_proba(s_feat, VOICE_N_FEATURES, s_proba, VOICE_N_CLASSES);
    uint32_t ms = millis() - t0;

    int order[VOICE_N_CLASSES];
    for (int c = 0; c < VOICE_N_CLASSES; c++) order[c] = c;
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < VOICE_N_CLASSES; j++)
            if (s_proba[order[j]] > s_proba[order[i]]) {
                int t = order[i]; order[i] = order[j]; order[j] = t;
            }
    int best = order[0];
    float top = s_proba[best], runner = s_proba[order[1]];
    Serial.printf("  top3: %s%s %.2f%s | %s %.2f | %s %.2f  %s(%lu ms)%s\r\n",
                  C_BLUE, VOICE_LABELS[order[0]], top, C_RST, VOICE_LABELS[order[1]], runner,
                  VOICE_LABELS[order[2]], s_proba[order[2]], C_DIM, ms, C_RST);

    const char *reason = NULL;
    char buf[64];
    if (VOICE_ACTIONS[best] == ACT_IGNORE) {
        reason = "la noise/silence";
    } else if (top < g_threshold) {
        snprintf(buf, sizeof(buf), "%.2f < nguong %.2f", top, g_threshold);
        reason = buf;
    } else if (top - runner < g_margin) {
        snprintf(buf, sizeof(buf), "hon a quan %.2f < margin %.2f", top - runner, g_margin);
        reason = buf;
    }
    if (reason) {
        Serial.printf("  %s-> bo qua (%s)%s\r\n", C_YELLOW, reason, C_RST);
        return -1;
    }
    return best;
}

static void self_test() {
    Serial.println("\r\n== Self-test: 7 clip mau ==");
    int failed = 0;
    for (int i = 0; i < VT_N_CLIPS; i++) {
        uint32_t t0 = millis();
        voice_to_fixed_length(VT_PCM[i], VF_CLIP_SAMPLES, s_clip);
        voice_extract_features(s_clip, s_feat);
        uint32_t t1 = millis();
        int got = voice_model_predict(s_feat, VOICE_N_FEATURES);
        uint32_t t2 = millis();

        float worst = 0.0f;
        for (int j = 0; j < VOICE_N_FEATURES; j++) {
            float err = fabsf(s_feat[j] - VT_FEATURES[i][j]);
            if (err > worst) worst = err;
        }
        bool ok = worst < 0.05f && got == VT_EXPECTED_CLASS[i];
        failed += !ok;
        Serial.printf("%s%-3s%s %-30s sai so %.4f  %-8s  dac trung %lu ms, model %lu ms\r\n",
                      ok ? C_GREEN : C_RED, ok ? "OK" : "LOI", C_RST, VT_NAMES[i], worst,
                      VOICE_LABELS[got], t1 - t0, t2 - t1);
    }
    Serial.printf("%s%s%s\r\n", failed ? C_RED : C_GREEN,
                  failed ? "!! Self-test LOI: dung tin ket qua micro" : "Tat ca khop", C_RST);
    Serial.printf("Heap con trong: %u byte\r\n\r\n", ESP.getFreeHeap());
}

// ---- thu âm gửi về máy tính (src/record_esp32.py dùng lệnh này) ----------
// Gửi "#REC <số mẫu>\n", rồi PCM int16 little-endian, rồi "#END\n".
static void record_to_pc(int seconds) {
    int blocks = seconds * 1000 / BLOCK_MS;
    Serial.printf("#REC %d\r\n", blocks * BLOCK);
    for (int b = 0; b < blocks; b++) {
        read_block(s_capture);
        Serial.write((const uint8_t *)s_capture, BLOCK * sizeof(int16_t));
    }
    Serial.print("#END\r\n");
    Serial.flush();
}

// ---- lệnh gõ từ Serial Monitor -----------------------------------------
static void print_help() {
    Serial.println("Lenh (go roi Enter):");
    Serial.println("  h          hien danh sach lenh");
    Serial.println("  d          bat/tat in ca am thanh bi bo qua");
    Serial.println("  m          bat/tat dong ho muc am luong (de chinh nguong)");
    Serial.println("  c          do lai tieng nen phong");
    Serial.println("  t          chay self-test 7 clip mau");
    Serial.println("  th <so>    doi nguong tin cay, vd: th 0.5");
    Serial.println("  mg <so>    doi margin, vd: mg 0.15");
    Serial.println("  gate <so>  dat tay nguong am luong, vd: gate 0.02");
    Serial.println("  ir <1-5>   thu nhu khi noi: 1 bat, 2 tat, 3 tang, 4 giam, 5 mode");
    Serial.println("  hang       danh sach giao thuc dieu hoa de do hang chua biet");
    Serial.println("  thu <so>   bat dieu hoa bang DUNG 1 giao thuc; thutat <so> de tat");
    Serial.println("  hoc        doc ma tu remote that trong 15 giay (can mat thu IR o GPIO3)");
    Serial.println("  rec <giay> thu am gui ve may tinh (dung qua record_esp32.py)");
    Serial.println("  mau        bat/tat mau chu (tat neu dung Serial Monitor cua Arduino IDE)");
    Serial.println("  reset      khoi dong lai (thu giu che do qua reset)");
    Serial.printf("Hien tai: th %.2f, mg %.2f, gate %.4f, debug %s, dieu khien %s%s%s (%d do C)\r\n\r\n",
                  g_threshold, g_margin, g_gate, g_verbose ? "bat" : "tat",
                  C_CYAN, g_target == TARGET_AC ? "DIEU HOA" : "TIVI", C_RST, ir_ac_temp());
}

static void handle_command(char *line) {
    char cmd[8] = {0};
    float arg = 0.0f;
    int n = sscanf(line, "%7s %f", cmd, &arg);
    if (n < 1) return;
    if (!strcmp(cmd, "h")) print_help();
    else if (!strcmp(cmd, "d")) { g_verbose = !g_verbose; Serial.printf("debug %s\r\n", g_verbose ? "bat" : "tat"); }
    else if (!strcmp(cmd, "m")) { g_meter = !g_meter; Serial.printf("meter %s\r\n", g_meter ? "bat" : "tat"); }
    else if (!strcmp(cmd, "c")) calibrate();
    else if (!strcmp(cmd, "t")) self_test();
    else if (!strcmp(cmd, "th") && n == 2) { g_threshold = arg; Serial.printf("nguong = %.2f\r\n", arg); }
    else if (!strcmp(cmd, "mg") && n == 2) { g_margin = arg; Serial.printf("margin = %.2f\r\n", arg); }
    else if (!strcmp(cmd, "gate") && n == 2) { g_gate = arg; Serial.printf("gate = %.4f\r\n", arg); }
    else if (!strcmp(cmd, "ir") && n == 2 && arg >= 1 && arg <= 5) do_action((voice_action_t)(int)arg);
    else if (!strcmp(cmd, "rec") && n == 2 && arg > 0) record_to_pc((int)arg);
    else if (!strcmp(cmd, "hang")) ir_ac_probe_list();
    else if (!strcmp(cmd, "hoc")) ir_learn(PIN_IR_RX, 15);
    else if (!strcmp(cmd, "thu") && n == 2) ir_ac_probe((int)arg, true);
    else if (!strcmp(cmd, "thutat") && n == 2) ir_ac_probe((int)arg, false);
    else if (!strcmp(cmd, "raw")) {     // chẩn đoán micro: dữ liệu I2S thô, chưa lọc
        size_t got = i2s.readBytes((char *)s_raw, sizeof(s_raw)) / sizeof(int32_t);
        int32_t lo = INT32_MAX, hi = INT32_MIN;
        for (size_t i = 0; i < got; i++) { lo = min(lo, s_raw[i]); hi = max(hi, s_raw[i]); }
        Serial.printf("I2S kenh trai: %u/%d mau, min %ld, max %ld\r\n", (unsigned)got, BLOCK, (long)lo, (long)hi);
        // thử kênh phải: có dữ liệu ở đây nghĩa là chân L/R của INMP441 không nối GND
        i2s.end();
        i2s.begin(I2S_MODE_STD, VF_SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_RIGHT);
        for (int k = 0; k < 5; k++) got = i2s.readBytes((char *)s_raw, sizeof(s_raw)) / sizeof(int32_t);
        lo = INT32_MAX; hi = INT32_MIN;
        for (size_t i = 0; i < got; i++) { lo = min(lo, s_raw[i]); hi = max(hi, s_raw[i]); }
        Serial.printf("I2S kenh phai: %u/%d mau, min %ld, max %ld\r\n", (unsigned)got, BLOCK, (long)lo, (long)hi);
        i2s.end();
        i2s.begin(I2S_MODE_STD, VF_SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT);
    }
    else if (!strcmp(cmd, "reset")) { Serial.println("Khoi dong lai..."); Serial.flush(); ESP.restart(); }
    else if (!strcmp(cmd, "mau")) { g_color = !g_color; Serial.printf("\033[0mmau chu %s\r\n", g_color ? "bat" : "tat"); }
    else Serial.printf("%sLenh khong hop le, go h de xem%s\r\n", C_RED, C_RST);
}

// trả về true nếu vừa chạy 1 lệnh (để bỏ đoạn âm thanh đang bắt dở)
static bool poll_serial() {
    static char line[32];
    static int len = 0;
    bool ran = false;
    while (Serial.available()) {
        char ch = Serial.read();
        if (ch == '\r') continue;
        if (ch == '\n') {
            line[len] = 0;
            if (len) { handle_command(line); ran = true; }
            len = 0;
        } else if (len < (int)sizeof(line) - 1) {
            line[len++] = ch;
        }
    }
    return ran;
}

void setup() {
    Serial.setTxBufferSize(4096);
    Serial.begin(SERIAL_BAUD);
    Serial.printf("\r\n%s=== Voice_ir khoi dong ===%s\r\n", C_CYAN, C_RST);
    restore_state();
    pinMode(PIN_LED, OUTPUT);
    digitalWrite(PIN_LED, HIGH);
    pinMode(PIN_BUZZER, OUTPUT);
    digitalWrite(PIN_BUZZER, LOW);

    ir_begin(PIN_IR);

    i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, -1, PIN_I2S_DIN);
    if (!i2s.begin(I2S_MODE_STD, VF_SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT,
                   I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
        Serial.printf("%sKhong mo duoc I2S - kiem tra day micro%s\r\n", C_RED, C_RST);
        while (true) beep(3, 300), delay(2000);   // 3 tiếng dài lặp lại = lỗi micro
    }
    delay(300);   // bỏ qua tiếng "bụp" lúc micro vừa khởi động
    for (int i = 0; i < 10; i++) read_block(s_capture);

    calibrate();
    Serial.printf("\r\n%s=== Voice_ir san sang - noi 1 lenh: tang / giam / bat / tat / mode ===%s\r\n",
                  C_CYAN, C_RST);
    print_help();
    beep(3, 80);   // 3 tiếng ngắn = khởi động xong (2 tiếng = vừa chuyển sang tivi)
}

void loop() {
    static int n_blocks = 0;      // số block đang có trong s_capture
    static bool in_word = false;
    static int quiet_for = 0;
    static uint32_t last_fired = 0;
    static float meter_peak = 0.0f;
    static int meter_count = 0;

    if (poll_serial()) {          // lệnh có thể đã chiếm micro: bắt đầu lại
        in_word = false;
        n_blocks = 0;
        return;
    }

    if (!in_word && n_blocks == PRE_ROLL_BLOCKS + 1) {
        // giữ pre-roll = PRE_ROLL_BLOCKS block ngay trước block sắp đọc
        memmove(s_capture, s_capture + BLOCK, PRE_ROLL_BLOCKS * BLOCK * sizeof(int16_t));
        n_blocks--;
    }
    float level = read_block(s_capture + n_blocks * BLOCK);
    bool loud = level > g_gate;
    n_blocks++;

    // dòng trạng thái mỗi 5 giây: biết mạch còn chạy và micro nghe to cỡ nào
    static uint32_t status_at = 0;
    static float status_peak = 0.0f;
    status_peak = max(status_peak, level);
    if (g_verbose && millis() - status_at >= 5000) {
        Serial.printf("%s(dang nghe) 5s qua: to nhat %.4f, nguong %.4f%s%s\r\n", C_DIM, status_peak,
                      g_gate, status_peak > g_gate ? "" : "  <- chua lan nao vuot nguong", C_RST);
        status_at = millis();
        status_peak = 0.0f;
    }

    if (g_meter) {                // in đỉnh mỗi 200 ms
        meter_peak = max(meter_peak, level);
        if (++meter_count == 10) {
            int bar = min(40, (int)(meter_peak / max(g_gate, 1e-6f) * 10));
            char bars[41];
            memset(bars, '#', bar);
            bars[bar] = 0;
            bool over = meter_peak > g_gate;
            Serial.printf("  %.4f [%s%-40s%s] %s%s%s\r\n", meter_peak, over ? C_GREEN : C_DIM, bars,
                          C_RST, C_GREEN, over ? "<== vuot nguong" : "", C_RST);
            meter_peak = 0.0f;
            meter_count = 0;
        }
    }

    if (!in_word) {
        if (loud && millis() - last_fired > REFRACTORY_MS) {
            in_word = true;
            quiet_for = 0;
        }
        return;
    }

    quiet_for = loud ? 0 : quiet_for + 1;
    bool too_long = n_blocks >= MAX_BLOCKS;
    if (quiet_for < SILENCE_BLOCKS && !too_long) return;

    // kết thúc 1 đoạn: xử lý rồi bắt đầu lại
    int n = n_blocks * BLOCK, voiced_ms = (n_blocks - quiet_for) * BLOCK_MS;
    in_word = false;
    n_blocks = 0;
    if (voiced_ms < VD_MIN_WORD_MS) {
        if (g_verbose)
            Serial.printf("%s[%lu ms] (bo qua: chi %d ms co tieng, can >= %d)%s\r\n",
                          C_DIM, millis(), voiced_ms, VD_MIN_WORD_MS, C_RST);
        return;
    }

    int start, end;
    if (!voice_locate_word(s_capture, n, &start, &end)) {
        if (g_verbose) Serial.printf("%s[%lu ms] (bo qua: khong dinh vi duoc tu)%s\r\n", C_DIM, millis(), C_RST);
        return;
    }
    int peak = 0;
    for (int i = start; i < end; i++) peak = max(peak, abs((int)s_capture[i]));
    Serial.printf("[%lu ms] bat duoc %d ms, tu dai %d ms, dinh %.2f%s%s%s\r\n", millis(),
                  n * 1000 / VF_SAMPLE_RATE, (end - start) * 1000 / VF_SAMPLE_RATE,
                  peak / 32768.0f, C_RED, peak >= 32767 ? " (VO TIENG - giam MIC_SHIFT)" : "", C_RST);

    voice_to_fixed_length(s_capture + start, end - start, s_clip);
    int best = classify(s_clip);
    if (best < 0) return;
    do_action(VOICE_ACTIONS[best]);
    last_fired = millis();
}
