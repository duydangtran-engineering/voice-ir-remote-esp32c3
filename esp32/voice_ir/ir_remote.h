// Remote IR vạn năng: mỗi lệnh phát lần lượt mã của nhiều hãng điều hòa /
// tivi phổ biến, máy nào nhận ra giao thức của mình thì làm theo.
#pragma once

#include <stdint.h>

enum ir_target_t { TARGET_AC, TARGET_TV };

// Màu ANSI cho log Serial (MobaXterm, Windows Terminal hiểu được). Định nghĩa
// trong voice_ir.ino; trả về "" khi đã tắt màu bằng lệnh "mau".
const char *ansi(const char *code);
#define C_RST ansi("\033[0m")
#define C_DIM ansi("\033[90m")
#define C_RED ansi("\033[1;31m")
#define C_GREEN ansi("\033[1;32m")
#define C_YELLOW ansi("\033[33m")
#define C_BLUE ansi("\033[1;34m")
#define C_MAGENTA ansi("\033[1;35m")
#define C_CYAN ansi("\033[1;36m")

void ir_begin(uint8_t pin);

// Điều hòa: bật (làm lạnh, nhiệt độ hiện tại), tắt, đổi nhiệt độ (delta < 0
// = lạnh hơn). Nhiệt độ được nhớ giữa các lệnh, giới hạn 16-30 độ C.
void ir_ac_power(bool on);
void ir_ac_change_temp(int delta);
int ir_ac_temp();
void ir_ac_set_temp(int temp);   // chỉ đặt lại giá trị nhớ, không phát IR

// Dò giao thức cho máy chưa biết hãng (vd Casper): in danh sách, rồi bắn
// lệnh bật/tắt bằng ĐÚNG 1 giao thức (index tính từ 1).
void ir_ac_probe_list();
void ir_ac_probe(int index, bool on);

// Tivi: bật/tắt (đa số hãng chỉ có 1 nút nguồn bật<->tắt), tăng/giảm âm lượng.
void ir_tv_power(bool on);
void ir_tv_volume(bool up);

// Đọc mã từ remote thật qua mắt thu IR (VS1838B...) trong `seconds` giây, in
// giao thức + mã ra Serial để điền vào bảng mã (vd tivi Summy).
void ir_learn(uint8_t rx_pin, uint32_t seconds);
