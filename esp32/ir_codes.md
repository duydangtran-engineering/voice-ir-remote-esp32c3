# Mã IR đọc từ remote thật

Đọc bằng `esp32/ir_capture_photodiode/ir_capture_photodiode.ino` (photodiode ở GPIO10).
Phát lại bằng `IRsend` (biến `s_tv` trong `voice_ir/ir_remote.cpp`).

## Thiết bị "mc" (19/11/2026)

Giao thức NEC, 32 bit. Nút bật và tắt có mã riêng.

| Nút | Mã | Câu lệnh phát |
|---|---|---|
| Bật | `0xC12FF20D` | `s_tv->send(decode_type_t::NEC, 0xC12FF20D, 32);` |
| Tắt | `0xC12F728D` | `s_tv->send(decode_type_t::NEC, 0xC12F728D, 32);` |
| Tăng | `0xC12F41BE` | `s_tv->send(decode_type_t::NEC, 0xC12F41BE, 32);` |
| Giảm | `0xC12FC13E` | `s_tv->send(decode_type_t::NEC, 0xC12FC13E, 32);` |

Theo thứ tự bảng `SUMMY` trong `ir_remote.cpp` ({bật, tắt, tăng, giảm}):

```cpp
static const decode_type_t SUMMY_PROTOCOL = decode_type_t::NEC;
static const uint64_t SUMMY[] = {0xC12FF20D, 0xC12F728D, 0xC12F41BE, 0xC12FC13E};
```

## Điều hòa Casper (19/11/2026)

Thư viện giải mã ra giao thức `ELECTRA_AC`, khung trạng thái 13 byte. Byte cuối là tổng
kiểm tra (tổng 12 byte đầu, lấy 8 bit thấp) và đã khớp ở cả 4 mã, tức là đọc không bị lỗi.
Dòng `ma_1` (SONY, 0 bit) là nhiễu, đã bỏ.

```cpp
static const uint8_t dh_bat[13]  = {0xCA, 0xED, 0x00, 0x00, 0x05, 0x00, 0x01, 0x00, 0x80, 0x20, 0x00, 0x45, 0xA2};
static const uint8_t dh_tat[13]  = {0xCA, 0xED, 0x00, 0x00, 0x05, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x45, 0x82};
static const uint8_t dh_tang[13] = {0xCA, 0xEE, 0x00, 0x00, 0x05, 0x00, 0x01, 0x00, 0x80, 0x20, 0x00, 0x40, 0x9E};
static const uint8_t dh_giam[13] = {0xCA, 0xED, 0x00, 0x00, 0x05, 0x00, 0x01, 0x00, 0x80, 0x20, 0x00, 0x41, 0x9E};
// phát: s_tv->send(decode_type_t::ELECTRA_AC, dh_bat, 13);   (tương tự cho 3 mã còn lại)
```

So sánh 4 mã:

| Byte | bat | tat | tang | giam | Ý nghĩa (suy ra) |
|---|---|---|---|---|---|
| 1 | `ED` | `ED` | `EE` | `ED` | nhiệt độ / cánh đảo gió |
| 9 | `20` | `00` | `20` | `20` | bit nguồn: `20` = bật, `00` = tắt |
| 11 | `45` | `45` | `40` | `41` | mã nút vừa bấm: `45` nguồn, `40` tăng, `41` giảm |
| 12 | `A2` | `82` | `9E` | `9E` | tổng kiểm tra |

Lưu ý:
- Remote điều hòa gửi **cả trạng thái** (nhiệt độ, chế độ, quạt...) chứ không gửi riêng
  "nút tăng". Phát lại `dh_tang` là đặt máy về đúng nhiệt độ lúc đọc mã, nên nói "tăng"
  nhiều lần thì nhiệt độ **không tăng tiếp**. Bật/tắt thì phát lại thẳng mã đọc được là ổn.
- Byte 0 là `0xCA`, khác `0xC3` mà thư viện dùng khi tự tạo mã ELECTRA_AC. Vì vậy cách
  tạo mã bằng `IRac` (lệnh `thu 23` trong `voice_ir.ino`) có thể không điều khiển được máy
  này. Phải thử trên máy thật mới biết.
