// Định vị từ trong đoạn âm thanh vừa bắt được - bản C của
// step1_split.detect_words() + to_fixed_length(), giống live_demo.py.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VD_MAX_SAMPLES 20000   // đoạn bắt từ micro dài tối đa 1.25 giây

// Tìm các đoạn có tiếng trong audio[0..n) (PCM int16, n <= VD_MAX_SAMPLES) và
// trả về đoạn DÀI NHẤT qua *start / *end (chỉ số mẫu). Trả về số đoạn tìm
// được; 0 nghĩa là không định vị được từ nào.
int voice_locate_word(const int16_t *audio, int n, int *start, int *end);

// Căn giữa chunk[0..n) vào out[16000] (đệm 0 hoặc cắt quanh tâm), đổi sang
// float [-1, 1] - sẵn sàng cho voice_extract_features().
void voice_to_fixed_length(const int16_t *chunk, int n, float *out);

#ifdef __cplusplus
}
#endif
