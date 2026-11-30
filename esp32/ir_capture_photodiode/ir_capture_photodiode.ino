// Thu mã IR từ remote thật bằng PHOTODIODE HỒNG NGOẠI 2 CHÂN (không có mạch
// khuếch đại / lọc 38 kHz như mắt thu VS1838B). Bản dùng mắt thu 3 chân:
// esp32/ir_capture/. Kết quả in ra giống hệt bản đó để dán vào ir_remote.cpp.
//
// Nối dây (không cần điện trở, dùng điện trở kéo lên ~45k trong chip):
//   chân NGẮN (cathode, -) -> GPIO10
//   chân DÀI  (anode, +)   -> GND
// Nối ngược thì diode dẫn thuận, chân luôn ở mức thấp: sketch sẽ báo "dao chan".
// Muốn nhạy hơn: thêm điện trở 100k từ GPIO10 lên 3V3 và đặt USE_INTERNAL_PULLUP 0.
//
// Giới hạn: photodiode trần cho tín hiệu rất yếu nên phải đưa remote SÁT mắt
// thu (1-3 cm), chĩa thẳng; tránh nắng và đèn chiếu thẳng vào.
//
// Arduino IDE (core esp32 3.x), thư viện IRremoteESP8266 2.9.0:
//   Board: "ESP32C3 Dev Module"
//   USB CDC On Boot: Disabled với DevKitM-1, Enabled với Super Mini
//   Serial Monitor: 115200 baud, chọn "New Line". Gõ "h" để xem lệnh.
//
// Cách hoạt động: mắt thu VS1838B tự bỏ sóng mang 38 kHz, còn ở đây chân
// GPIO nhận từng chớp 38 kHz. Ngắt GPIO gom các chớp gần nhau (< GAP_US) thành
// 1 xung "mark", khoảng tối giữa 2 mark là "space". Hết khung (tối lâu hơn
// FRAME_GAP_MS) thì nạp chuỗi mark/space vào bộ giải mã của IRremoteESP8266
// để nhận ra giao thức, như khi dùng mắt thu thật.
#include <Arduino.h>
#include <IRac.h>
#include <IRrecv.h>
#include <IRutils.h>

#define PIN_IR_RX 10
#define USE_INTERNAL_PULLUP 1
#define SERIAL_BAUD 115200
#define CAPTURE_BUFFER 1024     // remote điều hòa: ~200-300 mark/space mỗi khung
#define GAP_US 120              // sóng mang 38 kHz chớp mỗi 26 us; tối lâu hơn = hết mark
#define MIN_MARK_US 150         // mark ngắn hơn = chớp nhiễu của đèn LED/huỳnh quang
#define MAX_MARK_US 15000       // sáng liên tục lâu hơn = nắng/đèn chiếu thẳng, không phải remote
#define SHORT_US 1100           // mark/space ngắn hơn = phần "ngắn" của bit, dùng để ước lượng lệch
#define FRAME_GAP_MS 40         // tối lâu hơn = hết 1 lần bấm nút
#define MIN_ENTRIES 12          // khung ít mark/space hơn = nhiễu, bỏ qua
#define MAX_SAVED 40
#define NAME_LEN 24

// Bộ đệm nội bộ của IRrecv (biến toàn cục trong IRrecv.cpp). Ta tự đo xung rồi
// ghi vào đây thay cho ngắt của thư viện, nên KHÔNG gọi enableIRIn()/resume():
// 2 hàm đó dùng timer phần cứng mà ta không bật.
namespace _IRrecv {
extern atomic_irparams_t params;
}

struct saved_code_t {
    char name[NAME_LEN];
    decode_type_t type;
    uint16_t bits;
    bool has_state;               // điều hòa: cả khung trạng thái nhiều byte
    uint64_t value;               // tivi, quạt...: 1 số
    uint8_t state[kStateSizeMax];
};

static IRrecv rx(PIN_IR_RX, CAPTURE_BUFFER, FRAME_GAP_MS, false);
static decode_results res;
static saved_code_t s_saved[MAX_SAVED];
static int s_count = 0;
static char g_name[NAME_LEN] = "";
static bool g_raw = false;

// ---- đo xung trong ngắt ----------------------------------------------------
// s_buf: mark, space, mark, ... (us). Chỉ ngắt ghi khi đang có khung; loop()
// đọc khi khung đã kết thúc, cả 2 phía giữ s_mux khi đụng tới biến chung.
static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static volatile uint16_t s_buf[CAPTURE_BUFFER];
static volatile uint16_t s_n = 0;
static volatile bool s_overflow = false;
static volatile bool s_in_mark = false;
static volatile bool s_low = false;          // photodiode đang thấy sáng
static volatile uint32_t s_mark_start = 0;
static volatile uint32_t s_last_rise = 0;    // lần cuối hết sáng
static volatile uint32_t s_prev_end = 0;     // cuối mark đã ghi gần nhất
static volatile bool s_too_bright = false;
static int32_t g_skew = 0;                   // độ lệch đã bù của khung vừa giải mã

static void IRAM_ATTR push(uint32_t us) {
    if (s_n >= CAPTURE_BUFFER - 2) { s_overflow = true; return; }
    s_buf[s_n++] = us > 65535 ? 65535 : us;
}

// Ghi 1 mark [start, end] kèm space trước nó. Mark quá ngắn = nhiễu, bỏ qua
// và để khoảng tối của nó tính chung vào space kế tiếp.
static void IRAM_ATTR finish_mark(uint32_t start, uint32_t end) {
    if (end - start < MIN_MARK_US) return;
    if (s_n) push(start - s_prev_end);
    push(end - start);
    s_prev_end = end;
}

static void IRAM_ATTR on_edge() {
    uint32_t now = micros();
    portENTER_CRITICAL_ISR(&s_mux);
    if (digitalRead(PIN_IR_RX) == LOW) {           // có sáng
        if (!(s_in_mark && now - s_last_rise <= GAP_US)) {
            if (s_in_mark) finish_mark(s_mark_start, s_last_rise);
            s_in_mark = true;
            s_mark_start = now;
        }
        s_low = true;
    } else {                                       // hết sáng
        s_last_rise = now;
        s_low = false;
    }
    portEXIT_CRITICAL_ISR(&s_mux);
}

// Photodiode trần hồi phục chậm sau mỗi chớp nên mark đo được dài ra và space
// ngắn lại cùng 1 lượng (đo với remote điều hòa: mark 780 / space 294 thay vì
// ~560 / 560, bộ giải mã chỉ chịu lệch 25% nên ra UNKNOWN). Đa số giao thức có
// bit với mark ngắn ≈ space ngắn, nên lấy nửa hiệu 2 trung bình làm độ lệch.
static int32_t estimate_skew(const volatile uint16_t *buf, uint16_t n) {
    uint32_t sum_mark = 0, sum_space = 0;
    uint16_t n_mark = 0, n_space = 0;
    for (uint16_t i = 0; i < n; i++) {
        if (buf[i] >= SHORT_US) continue;
        if (i % 2 == 0) sum_mark += buf[i], n_mark++;
        else sum_space += buf[i], n_space++;
    }
    if (n_mark < 4 || n_space < 4) return 0;
    return ((int32_t)(sum_mark / n_mark) - (int32_t)(sum_space / n_space)) / 2;
}

// Gọi trong loop(): đóng mark đã tối đủ lâu; trả về true khi có 1 khung đủ dài
// đã nằm trong bộ đệm của IRrecv, sẵn sàng giải mã.
static bool frame_ready() {
    bool ready = false;
    portENTER_CRITICAL(&s_mux);
    // Đọc giờ SAU khi chặn ngắt: đọc trước thì 1 cạnh đến xen giữa làm
    // s_last_rise > now, phép trừ tràn thành số rất lớn và khung bị cắt đôi
    // giữa chừng (hay gặp nhất ở mark đầu khung dài 4.5 ms -> mất header).
    uint32_t now = micros();
    if (s_in_mark && s_low && now - s_mark_start > MAX_MARK_US) {
        s_in_mark = false;                          // sáng liên tục: bỏ cả khung
        s_n = 0;
        s_too_bright = true;
    } else if (s_in_mark && !s_low && now - s_last_rise > GAP_US) {
        finish_mark(s_mark_start, s_last_rise);
        s_in_mark = false;
    }
    if (!s_in_mark && s_n && now - s_prev_end > FRAME_GAP_MS * 1000UL) {
        if (s_n >= MIN_ENTRIES) {
            // rawbuf[0] = khoảng lặng trước khung, rồi mark/space theo đơn vị 2 us
            g_skew = estimate_skew(s_buf, s_n);
            _IRrecv::params.rawbuf[0] = 0;
            for (uint16_t i = 0; i < s_n; i++) {
                int32_t us = (int32_t)s_buf[i] + (i % 2 == 0 ? -g_skew : g_skew);
                _IRrecv::params.rawbuf[i + 1] = constrain(us, kRawTick, 65535) / kRawTick;
            }
            _IRrecv::params.rawlen = s_n + 1;
            _IRrecv::params.overflow = s_overflow;
            _IRrecv::params.rcvstate = kStopState;
            ready = true;
        }
        s_n = 0;
        s_overflow = false;
    }
    portEXIT_CRITICAL(&s_mux);
    return ready;
}

static void release_frame() {
    _IRrecv::params.rawlen = 0;
    _IRrecv::params.rcvstate = kIdleState;
}

// ---- lưu và in mã (giống esp32/ir_capture) -----------------------------------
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
    Serial.println("\n// ---- ma IR doc tu remote that (ir_capture_photodiode.ino) ----");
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
    Serial.printf("\n[%s] giao thuc %s, %u bit, %u xung, bu lech %ld us, ", label,
                  proto.c_str(), r.bits, r.rawlen - 1, (long)g_skew);
    if (has_state) {
        Serial.print("trang thai {");
        print_state(r.state, r.bits / 8);
        Serial.println("}");
    } else {
        Serial.printf("ma 0x%llX\n", (unsigned long long)r.value);
    }
    String ac = IRAcUtils::resultAcToString(&r);
    if (ac.length()) Serial.println("  dieu hoa: " + ac);

    if (r.decode_type == decode_type_t::UNKNOWN) {
        Serial.println("  Khong nhan ra giao thuc. Dua remote sat hon (1-3 cm), chia thang,");
        Serial.println("  bam lai vai lan. Van UNKNOWN thi dung mang xung tho duoi day");
        Serial.println("  (phat bang sendRaw, 38 kHz) - nen bam 2-3 lan, chon ban giong nhau:");
        Serial.println(resultToSourceCode(&r));
        return;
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
        int n = 0;   // tên dùng làm tên biến C: chỉ giữ chữ, số, "_"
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

// Chân nằm ở mức thấp gần như liên tục = nối ngược chân hoặc bị chiếu sáng mạnh.
static void check_stuck_low() {
    static uint32_t t0 = millis();
    static uint32_t low_ms = 0, last_ms = millis();
    uint32_t now = millis();
    if (now != last_ms) {
        if (digitalRead(PIN_IR_RX) == LOW) low_ms += now - last_ms;
        last_ms = now;
    }
    if (now - t0 >= 3000) {
        if (low_ms > 2700)
            Serial.println("!! GPIO10 luon o muc thap: dao 2 chan photodiode (chan ngan -> GPIO10,"
                           " chan dai -> GND) hoac che bot anh sang chieu vao");
        t0 = now;
        low_ms = 0;
    }
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    delay(1500);   // Super Mini (USB CDC): chờ máy tính mở cổng để không mất dòng đầu
    Serial.println("\n=== IR capture (photodiode 2 chan) - GPIO10 ===");
    Serial.println("Dua remote SAT photodiode (1-3 cm), chia thang roi bam nut.");
    rx.setUnknownThreshold(MIN_ENTRIES);
    rx.setTolerance(30);   // photodiode đo kém chính xác hơn mắt thu (mặc định 25%)
    pinMode(PIN_IR_RX, USE_INTERNAL_PULLUP ? INPUT_PULLUP : INPUT);
    attachInterrupt(digitalPinToInterrupt(PIN_IR_RX), on_edge, CHANGE);
    print_help();
}

void loop() {
    poll_serial();
    check_stuck_low();
    if (s_too_bright) {
        s_too_bright = false;
        Serial.println("  (sang lien tuc > 15 ms - nang/den chieu vao, khong phai remote)");
    }
    if (frame_ready()) {
        if (rx.decode(&res)) handle_code(res);
        release_frame();
    }
}
