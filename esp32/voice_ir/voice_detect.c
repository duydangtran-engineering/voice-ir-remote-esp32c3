#include "voice_detect.h"

#include <math.h>
#include <string.h>

#include "voice_feature_tables.h"

#define MAX_FRAMES (VD_MAX_SAMPLES / VD_HOP_LENGTH + 1)

static float s_rms[MAX_FRAMES];
static float s_sorted[MAX_FRAMES];

// librosa.feature.rms: center=True, đệm 0 VD_FRAME_LENGTH/2 mỗi đầu.
// Cộng bình phương bằng số nguyên (nhanh trên ESP32-C3 không có FPU); ngưỡng
// chỉ là tương đối nên không cần chia 32768.
static int frame_rms(const int16_t *y, int n) {
    int T = n / VD_HOP_LENGTH + 1, pad = VD_FRAME_LENGTH / 2;
    for (int t = 0; t < T; t++) {
        int64_t acc = 0;
        for (int k = 0; k < VD_FRAME_LENGTH; k++) {
            int i = t * VD_HOP_LENGTH + k - pad;
            if (i >= 0 && i < n) acc += (int32_t)y[i] * y[i];
        }
        s_rms[t] = sqrtf((float)acc / VD_FRAME_LENGTH);
    }
    return T;
}

// np.percentile, nội suy tuyến tính
static float percentile(const float *x, int n, float p) {
    memcpy(s_sorted, x, n * sizeof(float));
    for (int i = 1; i < n; i++) {
        float v = s_sorted[i];
        int j = i - 1;
        for (; j >= 0 && s_sorted[j] > v; j--) s_sorted[j + 1] = s_sorted[j];
        s_sorted[j + 1] = v;
    }
    float pos = p / 100.0f * (n - 1);
    int lo = (int)pos;
    if (lo >= n - 1) return s_sorted[n - 1];
    return s_sorted[lo] + (pos - lo) * (s_sorted[lo + 1] - s_sorted[lo]);
}

int voice_locate_word(const int16_t *audio, int n, int *start, int *end) {
    if (n > VD_MAX_SAMPLES) n = VD_MAX_SAMPLES;
    int T = frame_rms(audio, n);

    float peak = 0.0f;
    for (int t = 0; t < T; t++) if (s_rms[t] > peak) peak = s_rms[t];
    float thr = percentile(s_rms, T, VD_ENERGY_PERCENTILE) * 0.35f;
    if (thr < peak * 0.08f) thr = peak * 0.08f;

    // tính bằng số nguyên: 0.12f*16000/128 bằng float ra 14.99999 -> 14, Python ra 15
    int min_sil = VD_MIN_SILENCE_MS * VF_SAMPLE_RATE / (1000 * VD_HOP_LENGTH);
    int pad = VD_PAD_MS * VF_SAMPLE_RATE / 1000;
    int found = 0, best_len = -1, seg_start = -1, silence = 0;

    for (int i = 0; i <= T; i++) {
        int seg_end = -1;
        if (i == T) {
            if (seg_start >= 0) seg_end = T;
        } else if (s_rms[i] > thr) {
            if (seg_start < 0) seg_start = i;
            silence = 0;
        } else if (seg_start >= 0 && ++silence >= min_sil) {
            seg_end = i - silence;
        }
        if (seg_end < 0) continue;

        int s = seg_start * VD_HOP_LENGTH - pad;
        int e = seg_end * VD_HOP_LENGTH + pad;
        if (s < 0) s = 0;
        if (e > n) e = n;
        if (e - s > best_len) {   // giữ đoạn dài nhất (đoạn đầu tiên nếu bằng nhau)
            best_len = e - s;
            *start = s;
            *end = e;
        }
        found++;
        seg_start = -1;
        silence = 0;
    }
    return found;
}

void voice_to_fixed_length(const int16_t *chunk, int n, float *out) {
    if (n >= VF_CLIP_SAMPLES) {
        int s = n / 2 - VF_CLIP_SAMPLES / 2;
        chunk += s > 0 ? s : 0;
        for (int i = 0; i < VF_CLIP_SAMPLES; i++) out[i] = chunk[i] / 32768.0f;
        return;
    }
    int offset = (VF_CLIP_SAMPLES - n) / 2;
    memset(out, 0, VF_CLIP_SAMPLES * sizeof(float));
    for (int i = 0; i < n; i++) out[offset + i] = chunk[i] / 32768.0f;
}
