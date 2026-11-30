// Bản C của src/features.py, từng bước khớp với librosa 1.0 (mặc định ngầm
// được ghi chú ở mỗi bước). Đã kiểm chứng trên PC bằng host_test/ - chạy lại
// test đó sau mỗi lần sửa file này hoặc features.py.
#include "voice_features.h"

#include <math.h>
#include <string.h>

#include "voice_feature_tables.h"

#define N_BINS_FFT (VF_N_FFT / 2 + 1)
#define MAX_FRAMES (VF_CLIP_SAMPLES / VF_HOP + 1)

static float s_mel_db[MAX_FRAMES][VF_N_MELS];  // log-mel từng frame
static float s_mfcc[VF_N_MFCC][MAX_FRAMES];
static float s_delta[VF_N_MFCC][MAX_FRAMES];
static float s_zcr[MAX_FRAMES];
static float s_rms[MAX_FRAMES];
static float s_re[VF_N_FFT], s_im[VF_N_FFT];
static float s_cos[VF_N_FFT / 2], s_sin[VF_N_FFT / 2];
static int s_fft_ready = 0;

static int n_frames(int n) { return n / VF_HOP + 1; }   // center=True

// ---- FFT phức radix-2, 512 điểm ----------------------------------------
static void fft_init(void) {
    for (int k = 0; k < VF_N_FFT / 2; k++) {
        double a = -2.0 * M_PI * k / VF_N_FFT;
        s_cos[k] = (float)cos(a);
        s_sin[k] = (float)sin(a);
    }
    s_fft_ready = 1;
}

static void fft(float *re, float *im) {
    for (int i = 1, j = 0; i < VF_N_FFT; i++) {
        int bit = VF_N_FFT >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= VF_N_FFT; len <<= 1) {
        int step = VF_N_FFT / len;
        for (int i = 0; i < VF_N_FFT; i += len) {
            for (int k = 0; k < len / 2; k++) {
                float wr = s_cos[k * step], wi = s_sin[k * step];
                int a = i + k, b = i + k + len / 2;
                float xr = re[b] * wr - im[b] * wi;
                float xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr;        im[a] += xi;
            }
        }
    }
}

// ---- RMS / ZCR theo frame (librosa.feature.rms / zero_crossing_rate) ---
// rms: center=True, đệm 0 hai đầu (pad_mode="constant")
static void frame_rms(const float *y, int n, float *out) {
    int pad = VF_WIN / 2;
    for (int t = 0; t < n_frames(n); t++) {
        float acc = 0.0f;
        for (int k = 0; k < VF_WIN; k++) {
            int i = t * VF_HOP + k - pad;
            if (i >= 0 && i < n) acc += y[i] * y[i];
        }
        out[t] = sqrtf(acc / VF_WIN);
    }
}

// zcr: center=True nhưng đệm kiểu "edge" (lặp mẫu đầu/cuối); |x| <= 1e-10
// coi là 0 và 0 tính là dương; số lần đổi dấu chia cho VF_WIN
static void frame_zcr(const float *y, int n, float *out) {
    int pad = VF_WIN / 2;
    for (int t = 0; t < n_frames(n); t++) {
        int count = 0, prev_neg = 0;
        for (int k = 0; k < VF_WIN; k++) {
            int i = t * VF_HOP + k - pad;
            i = i < 0 ? 0 : (i >= n ? n - 1 : i);
            int neg = y[i] < -1e-10f;
            if (k > 0 && neg != prev_neg) count++;
            prev_neg = neg;
        }
        out[t] = (float)count / VF_WIN;
    }
}

// ---- trim_silence() ---------------------------------------------------
static void trim_silence(const float *clip, int *start, int *end) {
    frame_rms(clip, VF_CLIP_SAMPLES, s_rms);
    int T = n_frames(VF_CLIP_SAMPLES);
    float peak = 0.0f;
    for (int t = 0; t < T; t++) if (s_rms[t] > peak) peak = s_rms[t];
    float thr = peak * VF_TRIM_REL_THRESHOLD;
    if (thr < 1e-6f) thr = 1e-6f;

    int first = -1, last = -1, count = 0;
    for (int t = 0; t < T; t++) {
        if (s_rms[t] > thr) {
            if (first < 0) first = t;
            last = t;
            count++;
        }
    }
    *start = 0;
    *end = VF_CLIP_SAMPLES;
    if (count < 3) return;
    int s = (first - VF_TRIM_MARGIN_FRAMES) * VF_HOP;
    int e = (last + VF_TRIM_MARGIN_FRAMES + 1) * VF_HOP;
    *start = s < 0 ? 0 : s;
    *end = e > VF_CLIP_SAMPLES ? VF_CLIP_SAMPLES : e;
}

// ---- MFCC (librosa.feature.mfcc) --------------------------------------
// STFT center=True đệm 0 VF_N_FFT/2 mỗi đầu -> |X|^2 -> Mel (128, Slaney)
// -> power_to_db (10*log10, sàn 1e-10, cắt dưới max-80 dB trên CẢ clip)
// -> DCT-II ortho, giữ 13 hệ số
// Pre-emphasis (chỉ cho nhánh MFCC/delta) tính ngay khi lấy mẫu, đỡ 1 bộ đệm 64 KB.
static void compute_mfcc(const float *y, int n, int T) {
    int pad = VF_N_FFT / 2;
    float db_max = -1e30f;
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < VF_N_FFT; k++) {
            int i = t * VF_HOP + k - pad;
            float x = 0.0f;
            if (i >= 0 && i < n) x = i ? y[i] - VF_PRE_EMPHASIS * y[i - 1] : y[0];
            s_re[k] = x * VF_WINDOW[k];
            s_im[k] = 0.0f;
        }
        fft(s_re, s_im);
        for (int k = 0; k < N_BINS_FFT; k++)
            s_re[k] = s_re[k] * s_re[k] + s_im[k] * s_im[k];

        const float *w = VF_MEL_WEIGHTS;
        for (int m = 0; m < VF_N_MELS; m++) {
            float acc = 0.0f;
            for (int j = 0; j < VF_MEL_LEN[m]; j++)
                acc += w[j] * s_re[VF_MEL_START[m] + j];
            w += VF_MEL_LEN[m];
            float db = 10.0f * log10f(acc > 1e-10f ? acc : 1e-10f);
            s_mel_db[t][m] = db;
            if (db > db_max) db_max = db;
        }
    }
    float floor_db = db_max - VF_TOP_DB;
    for (int t = 0; t < T; t++) {
        for (int m = 0; m < VF_N_MELS; m++)
            if (s_mel_db[t][m] < floor_db) s_mel_db[t][m] = floor_db;
        for (int c = 0; c < VF_N_MFCC; c++) {
            float acc = 0.0f;
            for (int m = 0; m < VF_N_MELS; m++) acc += VF_DCT[c][m] * s_mel_db[t][m];
            s_mfcc[c][t] = acc;
        }
    }
}

// ---- delta (librosa.feature.delta: Savitzky-Golay 9 điểm, mode="interp") --
// Bên trong: độ dốc hồi quy tuyến tính sum(k*x[t+k])/60, k = -4..4.
// 4 frame mỗi đầu dùng lại độ dốc của cửa sổ 9 frame đầu/cuối.
static void compute_delta(int T) {
    for (int c = 0; c < VF_N_MFCC; c++) {
        if (T < 9) {
            for (int t = 0; t < T; t++) s_delta[c][t] = 0.0f;
            continue;
        }
        for (int t = 4; t < T - 4; t++) {
            float acc = 0.0f;
            for (int k = -4; k <= 4; k++) acc += k * s_mfcc[c][t + k];
            s_delta[c][t] = acc / 60.0f;
        }
        for (int t = 0; t < 4; t++) {
            s_delta[c][t] = s_delta[c][4];
            s_delta[c][T - 1 - t] = s_delta[c][T - 5];
        }
    }
}

// ---- _pool(): chia T frame thành VF_N_BINS đoạn như np.array_split ----
// (T % VF_N_BINS đoạn đầu dài hơn 1 frame)
static void pool(const float *row, int T, float *out, int stride) {
    int base = T / VF_N_BINS, extra = T % VF_N_BINS, t = 0;
    for (int b = 0; b < VF_N_BINS; b++) {
        int len = base + (b < extra ? 1 : 0);
        float acc = 0.0f;
        for (int j = 0; j < len; j++) acc += row[t + j];
        out[b * stride] = len ? acc / len : 0.0f;
        t += len;
    }
}

void voice_extract_features(float *clip, float *out) {
    if (!s_fft_ready) fft_init();

    // trim + chuẩn hoá đỉnh làm thẳng trên clip để đỡ RAM
    int start, end;
    trim_silence(clip, &start, &end);
    int n = end - start;
    float *y = clip;
    memmove(y, clip + start, n * sizeof(float));

    float peak = 0.0f;
    for (int i = 0; i < n; i++) if (fabsf(y[i]) > peak) peak = fabsf(y[i]);
    if (peak > 0.0f) for (int i = 0; i < n; i++) y[i] /= peak;

    int T = n_frames(n);
    compute_mfcc(y, n, T);

    // CMN: trừ trung bình theo thời gian của từng hệ số
    for (int c = 0; c < VF_N_MFCC; c++) {
        float mean = 0.0f;
        for (int t = 0; t < T; t++) mean += s_mfcc[c][t];
        mean /= T;
        for (int t = 0; t < T; t++) s_mfcc[c][t] -= mean;
    }
    compute_delta(T);
    frame_zcr(y, n, s_zcr);
    frame_rms(y, n, s_rms);

    // ghép vector theo đúng thứ tự FEATURE_NAMES
    float *o = out;
    for (int c = 0; c < VF_N_MFCC; c++) pool(s_mfcc[c], T, o + c, VF_N_MFCC);
    o += VF_N_MFCC * VF_N_BINS;
    for (int c = 0; c < VF_N_MFCC; c++) {   // std (ddof=0); mean đã là 0 sau CMN
        float acc = 0.0f;
        for (int t = 0; t < T; t++) acc += s_mfcc[c][t] * s_mfcc[c][t];
        *o++ = sqrtf(acc / T);
    }
    for (int c = 0; c < VF_N_MFCC; c++) pool(s_delta[c], T, o + c, VF_N_MFCC);
    o += VF_N_MFCC * VF_N_BINS;
    pool(s_zcr, T, o, 1);
    o += VF_N_BINS;
    pool(s_rms, T, o, 1);
    o += VF_N_BINS;
#if VF_USE_VOICED_DURATION
    *o++ = (float)n / VF_SAMPLE_RATE;
#endif
}
