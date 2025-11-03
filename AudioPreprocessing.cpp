// AudioPreprocessing.cpp
#include "AudioPreprocessing.h"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <variant>
#include <map>
#include <map>
#include <variant>
#include <iostream>

AudioPreprocessing::AudioPreprocessing() {
    // 初始化 FFTW
}

AudioPreprocessing::~AudioPreprocessing() {
    // 清理 FFTW 資源
}

std::vector<std::vector<float>> AudioPreprocessing::spectrogram(
    const std::vector<float>& waveform,
    int n_fft,
    int hop_length,
    int win_length,
    const std::string& window_fn,
    float power,
    bool normalized,
    bool center,
    const std::string& pad_mode
) {
    // 檢查參數
    if (n_fft <= 0) {
        throw std::invalid_argument("n_fft must be positive");
    }
    if (hop_length <= 0) {
        throw std::invalid_argument("hop_length must be positive");
    }
    if (win_length <= 0) {
        win_length = n_fft;  // 如果未指定，使用 n_fft 作為窗口長度
    }

    // 計算 STFT (短時傅立葉變換)
    auto stft_result = stft(waveform, n_fft, hop_length, win_length, window_fn, center, pad_mode);
    
    // 計算功率譜
    auto power_spectrogram = powerSpectrogram(stft_result, power, normalized);
    
    return power_spectrogram;
}

std::vector<std::vector<float>> AudioPreprocessing::log_spectrogram(
    const std::vector<float>& waveform,
    int n_fft,
    int hop_length,
    int win_length,
    const std::string& window_fn,
    bool normalized,
    bool center,
    const std::string& pad_mode
) {
    // 計算普通的功率譜
    auto spec = spectrogram(waveform, n_fft, hop_length, win_length, window_fn, 2.0, normalized, center, pad_mode);
    
    // 實現 Python 的 logpow 操作: pspec = np.maximum(sig**2, 1e-12); return np.log10(pspec)
    std::vector<std::vector<float>> log_spec(spec.size(), std::vector<float>(spec[0].size()));
    const float min_value = 1e-12f;

    for (size_t i = 0; i < spec.size(); ++i) {
        for (size_t j = 0; j < spec[i].size(); ++j) {
            // 已經在 spectrogram 中計算了 sig**2 (power=2.0)
            float pspec = std::max(spec[i][j], min_value);
            log_spec[i][j] = std::log10(pspec);
        }
    }
    
    return log_spec;
}

std::vector<std::vector<float>> AudioPreprocessing::mfcc(
    const std::vector<float>& waveform,
    int sample_rate,
    int n_mfcc,
    int dct_type,
    const std::string& norm,
    bool log_mels,
    const std::map<std::string, std::variant<int, float, std::string, bool>>& melkwargs
) {
    // 設置預設的 mel 頻譜參數
    int n_fft = 400;
    int hop_length = 200;
    int win_length = -1;
    std::string window_fn = "hann";
    float power = 2.0;
    bool normalized = false;
    bool center = true;
    std::string pad_mode = "reflection";
    int n_mels = 128;
    float f_min = 0.0;
    float f_max = sample_rate / 2.0;
    bool htk = true;
    
    // 從 melkwargs 中獲取參數 (如果有的話)
    for (const auto& pair : melkwargs) {
        const std::string& key = pair.first;
        const auto& value = pair.second;
        
        if (key == "n_fft" && std::holds_alternative<int>(value)) {
            n_fft = std::get<int>(value);
        }
        else if (key == "hop_length" && std::holds_alternative<int>(value)) {
            hop_length = std::get<int>(value);
        }
        else if (key == "win_length" && std::holds_alternative<int>(value)) {
            win_length = std::get<int>(value);
        }
        else if (key == "n_mels" && std::holds_alternative<int>(value)) {
            n_mels = std::get<int>(value);
        }
    }
    
    // 計算 Mel 頻譜
    auto mel_spec = melspectrogram(waveform, sample_rate, n_fft, hop_length, win_length, window_fn, 
                                   power, normalized, center, pad_mode, n_mels, f_min, f_max, htk);
    
    // 如果需要，轉換為對數刻度
    if (log_mels) {
        mel_spec = amplitudeToDb(mel_spec, 1.0, 80.0);
    }
    
    // 應用 DCT 轉換得到 MFCC
    auto mfcc_coeffs = dct(mel_spec, n_mfcc, dct_type, norm);
    
    return mfcc_coeffs;
}

std::vector<std::vector<float>> AudioPreprocessing::melspectrogram(
    const std::vector<float>& waveform,
    int sample_rate,
    int n_fft,
    int hop_length,
    int win_length,
    const std::string& window_fn,
    float power,
    bool normalized,
    bool center,
    const std::string& pad_mode,
    int n_mels,
    float f_min,
    float f_max,
    bool htk
) {
    // 檢查參數
    if (f_max < 0) {
        f_max = static_cast<float>(sample_rate) / 2.0f;
    }
    
    // 計算功率譜
    auto spec = spectrogram(waveform, n_fft, hop_length, win_length, window_fn, power, normalized, center, pad_mode);
    
    // 計算 Mel 濾波器組
    auto mel_filterbank = createMelFilterbank(n_fft, sample_rate, n_mels, f_min, f_max, htk);
    
    int n_freqs = n_fft / 2 + 1;

    // 應用 Mel 濾波器
    std::vector<std::vector<float>> mel_spec(spec.size(), std::vector<float>(n_mels, 0.0f));
    for (size_t i = 0; i < spec.size(); ++i) {
        for (size_t j = 0; j < n_mels; ++j) {
            // AudioPreprocessing.cpp (continued)
            for (size_t k = 0; k < spec[i].size(); ++k) {
                mel_spec[i][j] += spec[i][k] * mel_filterbank[j][k];
            }
        }
    }
    
    return mel_spec;
}

std::vector<float> AudioPreprocessing::createWindow(int win_length, const std::string& window_fn) {
    std::vector<float> window(win_length);
    
    if (window_fn == "hann") {
        // 實現 Hann 窗
        for (int i = 0; i < win_length; ++i) {
            window[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / win_length));
        }
    } else if (window_fn == "sqrt_hann") {
        // Square root of Hann window
        for (int i = 0; i < win_length; ++i) {
            float hann = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / win_length));
            window[i] = std::sqrt(hann);
        }
    } else if (window_fn == "hamming") {
        // 實現 Hamming 窗
        for (int i = 0; i < win_length; ++i) {
            window[i] = 0.54f - 0.46f * std::cos(2.0f * M_PI * i / win_length);
        }
    } else if (window_fn == "blackman") {
        // 實現 Blackman 窗
        for (int i = 0; i < win_length; ++i) {
            float x = i / static_cast<float>(win_length - 1);
            window[i] = 0.42f - 0.5f * std::cos(2.0f * M_PI * x) + 0.08f * std::cos(4.0f * M_PI * x);
        }
    } else if (window_fn == "bartlett") {
        // 實現 Bartlett 窗
        for (int i = 0; i < win_length; ++i) {
            window[i] = 1.0f - std::abs(2.0f * i / (win_length - 1) - 1.0f);
        }
    } else if (window_fn == "rect" || window_fn == "boxcar") {
        // 實現矩形窗
        std::fill(window.begin(), window.end(), 1.0f);
    } else {
        throw std::invalid_argument("Unsupported window function: " + window_fn);
    }
    
    return window;
}

std::vector<float> AudioPreprocessing::padSignal(const std::vector<float>& signal, int pad_length, const std::string& pad_mode) {
    int signal_length = static_cast<int>(signal.size());
    std::vector<float> padded_signal(signal_length + 2 * pad_length);
    
    // 複製原始信號到中間
    std::copy(signal.begin(), signal.end(), padded_signal.begin() + pad_length);
    
    if (pad_mode == "reflection") {
        // 反射填充模式 (類似 numpy.pad 的 'reflect')
        for (int i = 0; i < pad_length; ++i) {
            // 左側填充
            padded_signal[pad_length - 1 - i] = signal[i + 1];
            // 右側填充
            padded_signal[pad_length + signal_length + i] = signal[signal_length - 2 - i];
        }
    } else if (pad_mode == "constant") {
        // 左側和右側填充為零
        std::fill(padded_signal.begin(), padded_signal.begin() + pad_length, 0.0f);
        std::fill(padded_signal.begin() + pad_length + signal_length, padded_signal.end(), 0.0f);
    } else if (pad_mode == "edge") {
        // 邊緣填充模式 (重複邊緣值)
        std::fill(padded_signal.begin(), padded_signal.begin() + pad_length, signal.front());
        std::fill(padded_signal.begin() + pad_length + signal_length, padded_signal.end(), signal.back());
    } else {
        throw std::invalid_argument("Unsupported padding mode: " + pad_mode);
    }
    
    return padded_signal;
}

std::vector<std::complex<float>> AudioPreprocessing::rfft(
    const std::vector<float>& frame,
    int n_fft,
    const std::vector<float>& window
) {
    if (n_fft <= 0) {
        throw std::invalid_argument("n_fft must be positive");
    }
    if (!window.empty() && window.size() > static_cast<size_t>(n_fft)) {
        throw std::invalid_argument("Window length cannot exceed n_fft");
    }

    // Allocate FFTW memory
    float* in = (float*) fftwf_malloc(sizeof(float) * n_fft);
    fftwf_complex* out = (fftwf_complex*) fftwf_malloc(sizeof(fftwf_complex) * (n_fft / 2 + 1));

    // Create FFTW plan
    fftwf_plan plan = fftwf_plan_dft_r2c_1d(n_fft, in, out, FFTW_ESTIMATE);

    // Prepare input
    std::fill(in, in + n_fft, 0.0f);
    int win_length = window.empty() ? n_fft : window.size();
    int win_offset = (n_fft - win_length) / 2;

    for (int i = 0; i < n_fft; ++i) {
        float sample_val = (i < static_cast<int>(frame.size())) ? frame[i] : 0.0f;
        if (!window.empty() && i >= win_offset && i < win_offset + win_length) {
            int win_idx = i - win_offset;
            in[i] = sample_val * window[win_idx];
        } else {
            in[i] = window.empty() ? sample_val : 0.0f;
        }
    }

    // Execute FFT
    fftwf_execute(plan);

    // Copy results
    std::vector<std::complex<float>> result(n_fft / 2 + 1);
    for (int k = 0; k < n_fft / 2 + 1; ++k) {
        result[k] = std::complex<float>(out[k][0], out[k][1]);
    }

    // Cleanup
    fftwf_destroy_plan(plan);
    fftwf_free(in);
    fftwf_free(out);

    return result;
}

std::vector<std::vector<std::complex<float>>> AudioPreprocessing::stft(
    const std::vector<float>& waveform, 
    int n_fft, 
    int hop_length, 
    int win_length, 
    const std::string& window_fn,
    bool center,
    const std::string& pad_mode
) {

    // 如果需要，對信號進行填充
    std::vector<float> padded_waveform;
    if (center) {
        int pad_length = n_fft / 2;
        padded_waveform = padSignal(waveform, pad_length, pad_mode);
    } else {
        padded_waveform = waveform;
    }
    
    // 創建窗函數
    std::vector<float> window = createWindow(win_length, window_fn);
    
    // 計算幀數
    int num_frames = 1 + (padded_waveform.size() - n_fft) / hop_length;
    
    // 為 STFT 結果分配內存
    std::vector<std::vector<std::complex<float>>> stft_result(num_frames, std::vector<std::complex<float>>(n_fft / 2 + 1));
    
    // 對每一幀執行 FFT
    for (int frame = 0; frame < num_frames; ++frame) {
        std::vector<float> frame_data(n_fft);
        // 應用窗函數並將數據複製到 FFT 輸入
        int frame_start = frame * hop_length;
        int win_length = window.size();
        // 填充 FFT 輸入
        int win_offset = (n_fft - win_length) / 2;
        for (int i = 0; i < n_fft; ++i) {
            int sample_idx = frame_start + i;
            frame_data[i] = (sample_idx >= 0 && sample_idx < static_cast<int>(padded_waveform.size()))
                                ? padded_waveform[sample_idx]
                                : 0.0f;
        }

        // Compute FFT for the frame
        stft_result[frame] = rfft(frame_data, n_fft, window);
    }
        
    return stft_result;
}

std::vector<std::vector<float>> AudioPreprocessing::powerSpectrogram(
    const std::vector<std::vector<std::complex<float>>>& stft_result, 
    float power, 
    bool normalized
) {
    int num_frames = stft_result.size();
    int num_freqs = stft_result[0].size();
    
    std::vector<std::vector<float>> power_spec(num_frames, std::vector<float>(num_freqs));
    
    for (int i = 0; i < num_frames; ++i) {
        for (int j = 0; j < num_freqs; ++j) {
            float magnitude = std::abs(stft_result[i][j]);
            
            if (power == 1.0f) {
                // 振幅譜
                power_spec[i][j] = magnitude;
            } else if (power == 2.0f) {
                // 功率譜 (平方振幅)
                power_spec[i][j] = magnitude * magnitude;
            } else if (power == 0.0f) {
                // 複數譜 (不支持返回複數，但可以返回振幅)
                power_spec[i][j] = magnitude;
            } else {
                // 其他功率係數
                power_spec[i][j] = std::pow(magnitude, power);
            }
            
            // 歸一化
            if (normalized && j > 0 && j < num_freqs - 1) {
                power_spec[i][j] *= std::sqrt(2.0f);
            }
        }
    }
    return power_spec;
}

std::vector<std::vector<float>> AudioPreprocessing::amplitudeToDb(
    const std::vector<std::vector<float>>& spectrogram, 
    float ref, 
    float top_db
) {
    int num_frames = spectrogram.size();
    int num_freqs = spectrogram[0].size();
    
    std::vector<std::vector<float>> db_spec(num_frames, std::vector<float>(num_freqs));
    
    float ref_value = std::pow(ref, 2.0f);
    float min_value = std::pow(10.0f, -top_db / 10.0f) * ref_value;
    
    for (int i = 0; i < num_frames; ++i) {
        for (int j = 0; j < num_freqs; ++j) {
            float power = std::max(min_value, spectrogram[i][j]);
            db_spec[i][j] = 10.0f * std::log10(power / ref_value);
        }
    }
    
    return db_spec;
}

std::vector<std::vector<float>> AudioPreprocessing::createTriangularFilterbank(
    const std::vector<float>& all_freqs,
    const std::vector<float>& f_pts
) {
    size_t n_freqs = all_freqs.size();
    size_t n_filter = f_pts.size() - 2; // 濾波器數量 = f_pts.size() - 2

    // 初始化濾波器組 - 注意這裡調整了維度順序以匹配 PyTorch (n_freqs, n_filter)
    std::vector<std::vector<float>> fb(n_filter, std::vector<float>(n_freqs, 0.0f));

    // 計算相鄰濾波器中點的差值 (f_diff)
    std::vector<float> f_diff(n_filter + 1);
    for (size_t i = 0; i < n_filter + 1; ++i) {
        f_diff[i] = f_pts[i + 1] - f_pts[i];
    }

    // 計算斜率
    // slopes[i][j] = f_pts[j] - all_freqs[i] (與 PyTorch 相同)
    std::vector<std::vector<float>> slopes(n_freqs, std::vector<float>(n_filter + 2));
    for (size_t i = 0; i < n_freqs; ++i) {
        for (size_t j = 0; j < n_filter + 2; ++j) {
            slopes[i][j] = f_pts[j] - all_freqs[i];
        }
    }

    // 創建三角形濾波器
    for (size_t i = 0; i < n_freqs; ++i) {
        for (size_t j = 0; j < n_filter; ++j) {
            // down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
            // 這裡對應 PyTorch 中的 slopes[:, :-2] 即 slopes 的前 n_filter 列
            float down_slope = (-slopes[i][j]) / f_diff[j];
            
            // up_slopes = slopes[:, 2:] / f_diff[1:]
            // 這裡對應 PyTorch 中的 slopes[:, 2:] 即 slopes 從第3列開始
            float up_slope = slopes[i][j + 2] / f_diff[j + 1];
            
            // fb = max(0, min(down_slopes, up_slopes))
            fb[j][i] = std::max(0.0f, std::min(down_slope, up_slope));
        }
    }

    return fb;
}

float AudioPreprocessing::hzToMel(float freq, const std::string& mel_scale) {
    if (mel_scale != "htk" && mel_scale != "slaney") {
        throw std::invalid_argument("mel_scale must be 'htk' or 'slaney'");
    }

    if (mel_scale == "htk") {
        return 2595.0f * std::log10(1.0f + freq / 700.0f);
    }

    // Slaney 刻度
    const float f_min = 0.0f;
    const float f_sp = 200.0f / 3.0f;
    float mel = (freq - f_min) / f_sp;

    const float min_log_hz = 1000.0f;
    const float min_log_mel = (min_log_hz - f_min) / f_sp;
    const float logstep = std::log(6.4f) / 27.0f;

    if (freq >= min_log_hz) {
        mel = min_log_mel + std::log(freq / min_log_hz) / logstep;
    }

    return mel;
}

float AudioPreprocessing::melToHz(float mel, const std::string& mel_scale) {
    if (mel_scale != "htk" && mel_scale != "slaney") {
        throw std::invalid_argument("mel_scale must be 'htk' or 'slaney'");
    }

    if (mel_scale == "htk") {
        return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f);
    }

    // Slaney 刻度
    const float f_min = 0.0f;
    const float f_sp = 200.0f / 3.0f;
    float freq = f_min + f_sp * mel;

    const float min_log_hz = 1000.0f;
    const float min_log_mel = (min_log_hz - f_min) / f_sp;
    const float logstep = std::log(6.4f) / 27.0f;

    if (mel >= min_log_mel) {
        freq = min_log_hz * std::exp(logstep * (mel - min_log_mel));
    }

    return freq;
}

std::vector<std::vector<float>> AudioPreprocessing::createMelFilterbank(
    int n_fft,
    int sample_rate, 
    int n_mels, 
    float f_min, 
    float f_max, 
    bool htk
) {

    int n_freqs = n_fft / 2 + 1;
    
    // 計算 Mel 刻度上的均勻間隔
    float mel_min = hzToMel(f_min, "htk");
    float mel_max = hzToMel(f_max, "htk");
    std::vector<float> mel_points(n_mels + 2);
    for (int i = 0; i <= n_mels + 1; ++i) {
        mel_points[i] = mel_min + (mel_max - mel_min) * i / (n_mels + 1);
    }
    
    // 轉換回頻率
    std::vector<float> f_points(n_mels + 2);
    for (int i = 0; i <= n_mels + 1; ++i) {
        f_points[i] = melToHz(mel_points[i], "htk");
    }
    
    // 計算 FFT 頻點對應的頻率
    std::vector<float> freq_bins(n_freqs);
    for (int i = 0; i < n_freqs; ++i) {
        // freq_bins[i] = static_cast<float>(i) * sample_rate / (2 * (n_freqs - 1));
        freq_bins[i] = static_cast<float>(i) * sample_rate / n_fft;
    }

    auto filterbank = createTriangularFilterbank(freq_bins, f_points);
    
    return filterbank;
}

std::vector<std::vector<float>> AudioPreprocessing::dct(
    const std::vector<std::vector<float>>& mel_spectrogram, 
    int n_mfcc, 
    int dct_type, 
    const std::string& norm
) {
    int num_frames = mel_spectrogram.size();
    int n_mels = mel_spectrogram[0].size();
    
    // 確保 n_mfcc 不超過 n_mels
    n_mfcc = std::min(n_mfcc, n_mels);
    
    std::vector<std::vector<float>> mfcc(num_frames, std::vector<float>(n_mfcc));
    
// AudioPreprocessing.cpp (continued)
    // 創建 DCT 矩陣
    std::vector<std::vector<float>> dct_matrix(n_mfcc, std::vector<float>(n_mels));
    
    // 實現 DCT 類型 2 (常用)
    if (dct_type == 2) {
        for (int i = 0; i < n_mfcc; ++i) {
            for (int j = 0; j < n_mels; ++j) {
                dct_matrix[i][j] = std::cos(M_PI * i * (j + 0.5) / n_mels);
            }
        }
    } else if (dct_type == 1) {
        // 實現 DCT 類型 1
        for (int i = 0; i < n_mfcc; ++i) {
            for (int j = 0; j < n_mels; ++j) {
                dct_matrix[i][j] = std::cos(M_PI * i * j / (n_mels - 1));
            }
        }
    } else if (dct_type == 3) {
        // 實現 DCT 類型 3 (DCT 類型 2 的逆變換)
        for (int i = 0; i < n_mfcc; ++i) {
            for (int j = 0; j < n_mels; ++j) {
                if (i == 0) {
                    dct_matrix[i][j] = 0.5f;
                } else {
                    dct_matrix[i][j] = std::cos(M_PI * (i + 0.5) * j / n_mels);
                }
            }
        }
    } else {
        throw std::invalid_argument("Unsupported DCT type: " + std::to_string(dct_type));
    }
    
    // 歸一化 DCT 矩陣
    if (norm == "ortho") {
        // 正交歸一化
        for (int i = 0; i < n_mfcc; ++i) {
            float scale = std::sqrt(2.0f / n_mels);
            if (i == 0 && (dct_type == 2 || dct_type == 3)) {
                scale *= std::sqrt(0.5f);
            }
            for (int j = 0; j < n_mels; ++j) {
                dct_matrix[i][j] *= scale;
            }
        }
    }
    
    // 應用 DCT
    for (int i = 0; i < num_frames; ++i) {
        for (int j = 0; j < n_mfcc; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n_mels; ++k) {
                sum += mel_spectrogram[i][k] * dct_matrix[j][k];
            }
            mfcc[i][j] = sum;
        }
    }
    
    return mfcc;
}