// Chạy phần C (trích đặc trưng + model) trên PC với 7 clip trong
// voice_test_vectors.h, so với kết quả Python. Không cần ESP32.
//
//   gcc -O2 -I../voice_ir host_test.c ../voice_ir/voice_features.c ../voice_ir/voice_detect.c -o host_test -lm
//   ./host_test
//
// Đạt khi mọi clip: sai số đặc trưng lớn nhất < 0.05 và nhãn C == nhãn Python.
#include <math.h>
#include <stdio.h>

#include "voice_detect.h"
#include "voice_feature_tables.h"
#include "voice_features.h"
#include "voice_model.h"
#include "voice_test_vectors.h"

int main(void) {
    static float clip[VF_CLIP_SAMPLES];
    float feat[VOICE_N_FEATURES];
    int failed = 0;

    for (int i = 0; i < VT_N_CLIPS; i++) {
        voice_to_fixed_length(VT_PCM[i], VF_CLIP_SAMPLES, clip);
        voice_extract_features(clip, feat);

        float worst = 0.0f;
        int worst_idx = 0;
        for (int j = 0; j < VOICE_N_FEATURES; j++) {
            float err = fabsf(feat[j] - VT_FEATURES[i][j]);
            if (err > worst) { worst = err; worst_idx = j; }
        }
        int got = voice_model_predict(feat, VOICE_N_FEATURES);
        int ok = worst < 0.05f && got == VT_EXPECTED_CLASS[i];
        failed += !ok;

        printf("%-4s %-34s sai so max %.5f (dac trung %3d)  C: %-8s Python: %s\n",
               ok ? "OK" : "LOI", VT_NAMES[i], worst, worst_idx,
               VOICE_LABELS[got], VOICE_LABELS[VT_EXPECTED_CLASS[i]]);
    }
    printf(failed ? "\n%d clip KHONG khop\n" : "\nTat ca khop\n", failed);
    return failed != 0;
}
