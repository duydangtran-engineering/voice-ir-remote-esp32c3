// Cần thư viện IRremoteESP8266 (Arduino Library Manager, bản 2.9.0).
#include "ir_remote.h"

#include <Arduino.h>
#include <IRac.h>
#include <IRrecv.h>
#include <IRsend.h>
#include <IRutils.h>

// ---- điều hòa ------------------------------------------------------------
// Danh sách phát cho MỖI lệnh. Thêm hãng: lấy tên trong danh sách "hang"
// (dò bằng "thu <số>"). KHÔNG thêm FUJITSU_AC: thư viện cảnh báo gửi sai
// model có thể làm máy Fujitsu treo, phải ngắt điện mới hết.
static const decode_type_t AC_PROTOCOLS[] = {
    decode_type_t::MITSUBISHI_AC,         // Mitsubishi Electric
    decode_type_t::MITSUBISHI_HEAVY_152,  // Mitsubishi Heavy
    decode_type_t::MIDEA,                 // Midea, Funiki (đã thử: bật/tắt được)
    decode_type_t::LG,                    // LG đời cũ
    decode_type_t::LG2,                   // LG đời mới
};

// Danh sách để dò hãng chưa biết giao thức (lệnh "hang" / "thu <số>"):
// các hãng ở trên + các giao thức OEM hay gặp ở máy giá rẻ / máy Trung Quốc.
static const decode_type_t AC_PROBE[] = {
    decode_type_t::MITSUBISHI_AC, decode_type_t::MITSUBISHI_HEAVY_152,
    decode_type_t::MITSUBISHI_HEAVY_88, decode_type_t::DAIKIN,
    decode_type_t::DAIKIN2, decode_type_t::PANASONIC_AC, decode_type_t::LG,
    decode_type_t::LG2, decode_type_t::SAMSUNG_AC, decode_type_t::TOSHIBA_AC,
    decode_type_t::SHARP_AC, decode_type_t::HITACHI_AC, decode_type_t::GREE,
    decode_type_t::MIDEA, decode_type_t::COOLIX, decode_type_t::TCL112AC,
    decode_type_t::KELVINATOR, decode_type_t::KELON, decode_type_t::HAIER_AC,
    decode_type_t::HAIER_AC_YRW02, decode_type_t::AIRWELL,
    decode_type_t::CARRIER_AC64, decode_type_t::ELECTRA_AC,
    decode_type_t::VOLTAS, decode_type_t::TECO, decode_type_t::MIRAGE,
};
#define N_PROBE (sizeof(AC_PROBE) / sizeof(AC_PROBE[0]))
#define AC_TEMP_DEFAULT 26
#define AC_TEMP_MIN 16
#define AC_TEMP_MAX 30
#define PROTOCOL_GAP_MS 60   // nghỉ giữa 2 hãng để máy thu tách được 2 khung

static IRac *s_ac = nullptr;
static IRsend *s_tv = nullptr;
static int s_temp = AC_TEMP_DEFAULT;

void ir_begin(uint8_t pin) {
    s_ac = new IRac(pin);
    s_tv = new IRsend(pin);
    s_tv->begin();
}

static stdAc::state_t ac_state(bool power) {
    stdAc::state_t st;
    st.power = power;
    st.mode = stdAc::opmode_t::kCool;
    st.degrees = s_temp;
    st.celsius = true;
    st.fanspeed = stdAc::fanspeed_t::kAuto;
    // swingv phải là kOff: với Midea/Funiki thư viện coi swing là nút "đảo",
    // gửi thêm 1 khung riêng mỗi lệnh -> chậm hơn và cánh gió bị đảo liên tục
    st.swingv = stdAc::swingv_t::kOff;
    return st;
}

static void ac_send_all(bool power) {
    stdAc::state_t st = ac_state(power);
    uint32_t t0 = millis();
    int sent = 0;
    for (decode_type_t p : AC_PROTOCOLS) {
        st.protocol = p;
        uint32_t t = millis();
        if (s_ac->sendAc(st, nullptr)) sent++;
        Serial.printf("%s    %-22s %4lu ms%s\r\n", C_DIM, typeToString(p).c_str(), millis() - t, C_RST);
        delay(PROTOCOL_GAP_MS);
    }
    Serial.printf("  %sIR dieu hoa: %s, %d do C%s -> %d hang, %lu ms\r\n", C_GREEN,
                  power ? "BAT" : "TAT", s_temp, C_RST, sent, millis() - t0);
}

void ir_ac_power(bool on) { ac_send_all(on); }

void ir_ac_change_temp(int delta) {
    s_temp = constrain(s_temp + delta, AC_TEMP_MIN, AC_TEMP_MAX);
    ac_send_all(true);   // điều hòa nhận cả trạng thái: gửi kèm power = bật
}

int ir_ac_temp() { return s_temp; }

void ir_ac_set_temp(int temp) { s_temp = constrain(temp, AC_TEMP_MIN, AC_TEMP_MAX); }

void ir_ac_probe_list() {
    Serial.println("Giao thuc dieu hoa de do (thu <so> = bat, thutat <so> = tat):");
    for (size_t i = 0; i < N_PROBE; i++)
        Serial.printf("  %2u  %s\r\n", (unsigned)i + 1, typeToString(AC_PROBE[i]).c_str());
}

void ir_ac_probe(int index, bool on) {
    if (index < 1 || index > (int)N_PROBE) {
        Serial.printf("%sSo phai tu 1 den %u, go \"hang\" de xem%s\r\n", C_RED, (unsigned)N_PROBE, C_RST);
        return;
    }
    decode_type_t p = AC_PROBE[index - 1];
    stdAc::state_t st = ac_state(on);
    st.protocol = p;
    uint32_t t0 = millis();
    s_ac->sendAc(st, nullptr);
    Serial.printf("  %sthu %d: %s %s, %d do C%s, %lu ms\r\n", C_GREEN, index,
                  typeToString(p).c_str(), on ? "BAT" : "TAT", s_temp, C_RST, millis() - t0);
}

// ---- tivi ------------------------------------------------------------------
// Mã nguồn / âm lượng quen thuộc của từng hãng. Samsung có mã bật và tắt riêng;
// các hãng còn lại chỉ có nút nguồn bật<->tắt, nên nói "tắt" khi tivi đang tắt
// sẽ làm nó bật lên.
enum tv_key_t { KEY_ON, KEY_OFF, KEY_VOL_UP, KEY_VOL_DOWN };

// Summy: mã đọc từ remote thật (ir_capture_photodiode.ino) là giao thức SONY
// 12 bit. Thứ tự PHẢI là {nguồn bật, nguồn tắt, tăng âm lượng, giảm âm lượng};
// remote chỉ có 1 nút nguồn nên bật và tắt cùng mã 0xA90. Mã 0 = không phát.
static const uint16_t SUMMY[] = {0xA90, 0xA90, 0x490, 0xC90};

static void tv_send_all(tv_key_t key) {
    static const uint32_t SAMSUNG[] = {0xE0E09966, 0xE0E019E6, 0xE0E0E01F, 0xE0E0D02F};
    static const uint32_t LG[] = {0x20DF10EF, 0x20DF10EF, 0x20DF40BF, 0x20DFC03F};

    uint32_t t0 = millis();
    s_tv->sendSAMSUNG(SAMSUNG[key]);
    delay(PROTOCOL_GAP_MS);
    s_tv->sendNEC(LG[key]);
    bool summy = SUMMY[key] != 0;
    if (summy) {
        delay(PROTOCOL_GAP_MS);
        s_tv->sendSony(SUMMY[key], 12, 2);   // Sony: 12 bit, gửi 3 lần như remote thật
    }
    static const char *NAMES[] = {"BAT", "TAT", "TANG AM LUONG", "GIAM AM LUONG"};
    Serial.printf("  %sIR tivi: %s%s -> Samsung, LG%s%s%s%s, %lu ms\r\n", C_GREEN, NAMES[key], C_RST,
                  summy ? ", Summy" : "", C_YELLOW, summy ? "" : " (Summy chua co ma)", C_RST,
                  millis() - t0);
}

// ---- học mã từ remote thật ---------------------------------------------------
void ir_learn(uint8_t rx_pin, uint32_t seconds) {
    // Tạo 1 lần, KHÔNG bao giờ huỷ: IRremoteESP8266 2.9.0 trên core ESP32 3.x
    // có lỗi - disableIRIn() giải phóng timer mà không xoá con trỏ, rồi hàm
    // huỷ gọi disableIRIn() lần nữa -> crash (đã gặp trên board).
    static IRrecv *s_rx = new IRrecv(rx_pin, 1024, 50, true);
    IRrecv &rx = *s_rx;
    rx.enableIRIn();
    decode_results res;
    Serial.printf("Huong remote vao mat thu (GPIO%u) va bam nut, nghe %lu giay...\r\n",
                  rx_pin, seconds);
    int got = 0;
    for (uint32_t t0 = millis(); millis() - t0 < seconds * 1000;) {
        if (rx.decode(&res)) {
            if (!res.repeat) {
                got++;
                Serial.printf("  giao thuc %s%-10s%s %2u bit  ma %s0x%llX%s\r\n",
                              C_CYAN, typeToString(res.decode_type).c_str(), C_RST, res.bits,
                              C_GREEN, (unsigned long long)res.value, C_RST);
            }
            rx.resume();
        }
        delay(10);
    }
    rx.disableIRIn();
    Serial.printf("Xong, doc duoc %d ma.%s%s%s\r\n", got, C_YELLOW,
                  got ? "" : " Kiem tra day mat thu: OUT->GPIO, VCC->3V3, GND->GND.", C_RST);
}

void ir_tv_power(bool on) { tv_send_all(on ? KEY_ON : KEY_OFF); }

void ir_tv_volume(bool up) { tv_send_all(up ? KEY_VOL_UP : KEY_VOL_DOWN); }
