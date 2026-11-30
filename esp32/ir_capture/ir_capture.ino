// Thu mã IR từ remote thật bằng mắt thu (VS1838B / module IR receiver) để
// điền vào bảng mã của dự án chính (esp32/voice_ir/ir_remote.cpp).
//
// Nối dây mắt thu:  OUT -> GPIO10,  VCC -> 3V3,  GND -> GND
//
// Arduino IDE (core esp32 3.x), thư viện IRremoteESP8266 2.9.0 (giống dự án chính):
//   Board: "ESP32C3 Dev Module"
//   USB CDC On Boot: Disabled với DevKitM-1 (USB qua CP2102)
//                    Enabled  với Super Mini (USB nối thẳng vào chip)
//   Serial Monitor: 115200 baud, chọn "New Line"
//
// Cách dùng: gõ "ten tv_power" rồi bấm nút nguồn trên remote -> mã được lưu
// với tên đó. Lặp lại cho từng nút. Gõ "l" để in toàn bộ mã đã lưu thành
// đoạn code C dán thẳng vào ir_remote.cpp. Gõ "h" để xem danh sách lệnh.
// Mã chỉ nằm trong RAM: rút điện là mất, nhớ "l" rồi copy ra trước.
#include <Arduino.h>
#include <IRac.h>
#include <IRrecv.h>
#include <IRutils.h>

#define PIN_IR_RX 10
#define SERIAL_BAUD 115200
// Remote điều hòa gửi khung dài (~200-300 xung): bộ đệm 1024 và timeout 50 ms
// để không bị cắt cụt hay tách 1 khung thành 2.
#define CAPTURE_BUFFER 1024
#define TIMEOUT_MS 50
#define MIN_UNKNOWN_PULSES 12   // ngắn hơn = nhiễu (đèn huỳnh quang, nắng), bỏ qua
#define MAX_SAVED 40
#define NAME_LEN 24

struct saved_code_t {
    char name[NAME_LEN];
    decode_type_t type;
    uint16_t bits;
    bool has_state;               // điều hòa: cả khung trạng thái nhiều byte
    uint64_t value;               // tivi, quạt...: 1 số
    uint8_t state[kStateSizeMax];
};

// Tạo 1 lần, KHÔNG bao giờ huỷ (lỗi disableIRIn() của 2.9.0 trên core 3.x,
// xem ir_learn() trong ir_remote.cpp).
static IRrecv rx(PIN_IR_RX, CAPTURE_BUFFER, TIMEOUT_MS, true);
static decode_results res;
static saved_code_t s_saved[MAX_SAVED];
static int s_count = 0;
static char g_name[NAME_LEN] = "";   // tên gán cho mã nhận được tiếp theo
static bool g_raw = false;           // "raw": in cả mảng xung thô cho mọi mã

static void print_help() {
    Serial.println("Lenh (go roi Enter):");
    Serial.println("  ten <ten>  dat ten cho ma tiep theo, vd: ten tv_power");
    Serial.println("  l          in tat ca ma da luu thanh code C");
    Serial.println("  xoa        xoa ma vua luu gan nhat");
    Serial.println("  xoahet     xoa tat ca ma da luu");
    Serial.println("  raw        bat/tat in mang xung tho (rawData)");
    Serial.println("  h          hien danh sach lenh");
    Serial.printf("Da luu %d/%d ma. Ten cho ma tiep theo: %s\n\n", s_count, MAX_SAVED,
                  g_name[0] ? g_name : "(chua dat - se tu dat ma_<so>)");
}

static void print_state(const uint8_t *state, uint16_t nbytes) {
    for (uint16_t i = 0; i < nbytes; i++)
        Serial.printf("0x%02X%s", state[i], i + 1 < nbytes ? ", " : "");
}

// In 1 mã thành câu lệnh phát lại bằng IRsend (s_tv trong ir_remote.cpp).
static void print_code_c(const saved_code_t &c) {
    String proto = typeToString(c.type);
    if (c.has_state) {
        uint16_t nbytes = c.bits / 8;
        Serial.printf("static const uint8_t %s[%u] = {", c.name, nbytes);
        print_state(c.state, nbytes);
        Serial.println("};");
        Serial.printf("//   phat: s_tv->send(decode_type_t::%s, %s, %u);\n",
                      proto.c_str(), c.name, nbytes);
    } else {
        Serial.printf("// %-16s s_tv->send(decode_type_t::%s, 0x%llX, %u);\n", c.name,
                      proto.c_str(), (unsigned long long)c.value, c.bits);
    }
}

static void print_all() {
    if (!s_count) {
        Serial.println("Chua luu ma nao.");
        return;
    }
    Serial.println("\n// ---- ma IR doc tu remote that (ir_capture.ino) ----");
    for (int i = 0; i < s_count; i++) print_code_c(s_saved[i]);
    Serial.println("// ---- het ----\n");
}

static void handle_code(const decode_results &r) {
    if (r.repeat) {
        Serial.println("  (ma lap lai khi giu nut - bo qua, chi can bam nhanh 1 lan)");
        return;
    }
    if (r.overflow)
        Serial.println("  !! Tran bo dem: khung qua dai, tang CAPTURE_BUFFER");

    const char *label = g_name[0] ? g_name : "(chua dat ten)";
    String proto = typeToString(r.decode_type);
    bool has_state = hasACState(r.decode_type);
    Serial.printf("\n[%s] giao thuc %s, %u bit, ", label, proto.c_str(), r.bits);
    if (has_state) {
        Serial.print("trang thai {");
        print_state(r.state, r.bits / 8);
        Serial.println("}");
    } else {
        Serial.printf("ma 0x%llX\n", (unsigned long long)r.value);
    }
    String ac = IRAcUtils::resultAcToString(&r);   // giải nghĩa mã điều hòa nếu biết
    if (ac.length()) Serial.println("  dieu hoa: " + ac);

    if (r.decode_type == decode_type_t::UNKNOWN) {
        Serial.println("  Khong nhan ra giao thuc. Bam lai vai lan, ket qua van UNKNOWN");
        Serial.println("  thi dung mang xung tho duoi day (phat bang sendRaw, 38 kHz):");
        Serial.println(resultToSourceCode(&r));
        return;   // không lưu: mảng thô quá lớn để giữ trong RAM
    }
    if (g_raw) Serial.println(resultToSourceCode(&r));

    if (s_count >= MAX_SAVED) {
        Serial.println("  !! Da day bo nho, go \"l\" de in roi \"xoahet\"");
        return;
    }
    saved_code_t &c = s_saved[s_count];
    if (g_name[0]) strlcpy(c.name, g_name, NAME_LEN);
    else snprintf(c.name, NAME_LEN, "ma_%d", s_count + 1);
    c.type = r.decode_type;
    c.bits = r.bits;
    c.has_state = has_state;
    c.value = r.value;
    if (has_state) memcpy(c.state, r.state, r.bits / 8);
    s_count++;
    Serial.printf("  -> da luu thanh \"%s\" (%d/%d). Go \"ten <ten>\" cho nut tiep theo.\n",
                  c.name, s_count, MAX_SAVED);
    g_name[0] = '\0';
}

static void handle_command(char *line) {
    if (!strncmp(line, "ten ", 4)) {
        char *name = line + 4;
        while (*name == ' ') name++;
        // tên dùng làm tên biến C: chỉ giữ chữ, số, "_"
        int n = 0;
        for (char *p = name; *p && n < NAME_LEN - 1; p++)
            if (isalnum((unsigned char)*p) || *p == '_') g_name[n++] = *p;
        g_name[n] = '\0';
        if (n) Serial.printf("Bam nut tren remote de luu thanh \"%s\"\n", g_name);
        else Serial.println("Ten chi gom chu, so va dau _ , vd: ten ac_on");
    } else if (!strcmp(line, "l")) {
        print_all();
    } else if (!strcmp(line, "xoa")) {
        if (s_count) Serial.printf("Da xoa \"%s\"\n", s_saved[--s_count].name);
        else Serial.println("Chua luu ma nao.");
    } else if (!strcmp(line, "xoahet")) {
        s_count = 0;
        Serial.println("Da xoa tat ca.");
    } else if (!strcmp(line, "raw")) {
        g_raw = !g_raw;
        Serial.printf("In mang xung tho: %s\n", g_raw ? "bat" : "tat");
    } else if (!strcmp(line, "h")) {
        print_help();
    } else {
        Serial.printf("Khong hieu lenh \"%s\", go h de xem\n", line);
    }
}

static void poll_serial() {
    static char line[48];
    static int len = 0;
    while (Serial.available()) {
        char ch = Serial.read();
        if (ch == '\n' || ch == '\r') {
            line[len] = '\0';
            if (len) handle_command(line);
            len = 0;
        } else if (len < (int)sizeof(line) - 1) {
            line[len++] = ch;
        }
    }
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(1500);   // Super Mini (USB CDC): chờ máy tính mở cổng để không mất dòng đầu
    Serial.println("\n=== IR capture - mat thu o GPIO10 ===");
    rx.setUnknownThreshold(MIN_UNKNOWN_PULSES);
    rx.enableIRIn();
    print_help();
}

void loop() {
    poll_serial();
    if (rx.decode(&res)) {
        handle_code(res);
        rx.resume();
    }
}
