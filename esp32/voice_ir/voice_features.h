// Trích 294 đặc trưng trên ESP32 - bản C của src/features.py.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// clip: đúng 16000 mẫu (1 giây, 16 kHz), giá trị trong [-1, 1]
//       (từ int16: chia cho 32768.0f). Ngắn hơn thì đệm 0 vào cuối trước khi gọi.
//       Hàm GHI ĐÈ lên clip (trim + chuẩn hoá làm tại chỗ để đỡ 64 KB RAM).
// out:  mảng VF_N_FEATURES (294) phần tử, cùng thứ tự với features.FEATURE_NAMES.
// Hàm dùng bộ đệm tĩnh (~65 KB RAM) nên không gọi đồng thời từ 2 task.
void voice_extract_features(float *clip, float *out);

#ifdef __cplusplus
}
#endif
