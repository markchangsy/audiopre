// AudioPreprocessing.h
#pragma once

#include <vector>
#include <complex>
#include <cmath>
#include <algorithm>
#include <string>
#include <memory>
#include <stdexcept>
#include <map>      // 修正: 確保 std::map 可用
#include <variant>  // 修正: 確保 std::variant 可用
#include <fftw3.h>

class AudioPreprocessing {
public:
    // 構造函數
    AudioPreprocessing();
    
    // 析構函數
    ~AudioPreprocessing();

    /**
     * 計算原始頻譜圖 (Raw Spectrogram)
     * 
     * 與 torchaudio.transforms.Spectrogram 對齊
     * 
     * @param waveform 輸入的音頻波形數據 (1D vector)
     * @param n_fft FFT 點數
     * @param hop_length 幀移動步長
     * @param win_length 窗口長度，默認為 n_fft
     * @param window_fn 窗口函數，默認為 "hann"
     * @param power 功率因子，默認為 2.0 (平方振幅)，1.0 為振幅譜，0.0 為複數譜
     * @param normalized 是否歸一化，默認為 false
     * @param center 是否對信號進行填充，默認為 true
     * @param pad_mode 填充模式，默認為 "reflection"
     * @return 頻譜圖數組 (num_frames x n_fft/2 + 1)
     */
    std::vector<std::vector<float>> spectrogram(
        const std::vector<float>& waveform,
        int n_fft = 400,
        int hop_length = 200,
        int win_length = -1,
        const std::string& window_fn = "hann",
        float power = 2.0,
        bool normalized = false,
        bool center = true,
        const std::string& pad_mode = "reflection"
    );

    /**
     * 計算對數功率頻譜圖 (Log Power Spectrogram)
     * 
     * 與 torchaudio 的處理流程對齊，先計算 spectrogram 然後取對數
     * 
     * @param waveform 輸入的音頻波形數據 (1D vector)
     * @param n_fft FFT 點數
     * @param hop_length 幀移動步長
     * @param win_length 窗口長度，默認為 n_fft
     * @param window_fn 窗口函數，默認為 "hann"
     * @param normalized 是否歸一化，默認為 false
     * @param center 是否對信號進行填充，默認為 true
     * @param pad_mode 填充模式，默認為 "reflection"
     * @return 對數功率頻譜圖數組 (num_frames x n_fft/2 + 1)
     */
    std::vector<std::vector<float>> log_spectrogram(
        const std::vector<float>& waveform,
        int n_fft = 400,
        int hop_length = 200,
        int win_length = -1,
        const std::string& window_fn = "hann",
        bool normalized = false,
        bool center = true,
        const std::string& pad_mode = "reflection"
    );

    /**
     * 計算 MFCC (Mel-frequency Cepstral Coefficients)
     * 
     * 與 torchaudio.transforms.MFCC 對齊
     * 
     * @param waveform 輸入的音頻波形數據 (1D vector)
     * @param sample_rate 音頻採樣率
     * @param n_mfcc 要保留的 MFCC 係數數量
     * @param dct_type DCT 類型，默認為 2
     * @param norm 歸一化類型，默認為 "ortho"
     * @param log_mels 是否使用對數 Mel 頻譜，默認為 true
     * @param melkwargs Mel 頻譜參數，包括 n_fft, hop_length 等
     * @return MFCC 係數數組 (num_frames x n_mfcc)
     */
    std::vector<std::vector<float>> mfcc(
        const std::vector<float>& waveform,
        int sample_rate = 16000,
        int n_mfcc = 40,
        int dct_type = 2,
        const std::string& norm = "ortho",
        bool log_mels = false,
        const std::map<std::string, std::variant<int, float, std::string, bool>>& melkwargs = {}
    );

    /**
     * 計算 Mel 頻譜 (用於 MFCC 計算)
     * 
     * 與 torchaudio.transforms.MelSpectrogram 對齊
     * 
     * @param waveform 輸入的音頻波形數據 (1D vector)
     * @param sample_rate 音頻採樣率
     * @param n_fft FFT 點數
     * @param hop_length 幀移動步長
     * @param win_length 窗口長度，默認為 n_fft
     * @param window_fn 窗口函數，默認為 "hann"
     * @param power 功率因子，默認為 2.0
     * @param normalized 是否歸一化，默認為 false
     * @param center 是否對信號進行填充，默認為 true
     * @param pad_mode 填充模式，默認為 "reflection"
     * @param n_mels Mel 濾波器數量，默認為 128
     * @param f_min 最小頻率，默認為 0.0
     * @param f_max 最大頻率，默認為 sample_rate/2
     * @param htk 是否使用 HTK 公式，默認為 false
     * @return Mel 頻譜數組 (num_frames x n_mels)
     */
    std::vector<std::vector<float>> melspectrogram(
        const std::vector<float>& waveform,
        int sample_rate = 16000,
        int n_fft = 400,
        int hop_length = 200,
        int win_length = -1,
        const std::string& window_fn = "hann",
        float power = 2.0,
        bool normalized = false,
        bool center = true,
        const std::string& pad_mode = "reflection",
        int n_mels = 128,
        float f_min = 0.0,
        float f_max = -1.0,
        bool htk = true
    );

    /**
     * Create a window function
     * 
     * Generates coefficients for a specified window function, used in STFT and RFFT computations.
     * 
     * @param win_length Length of the window
     * @param window_fn Window function type, supports "hann", "hamming", "blackman", "bartlett", "rect", "sqrt_hann"
     * @return Window coefficients
     */
    std::vector<float> createWindow(int win_length, const std::string& window_fn);

    /**
     * Compute Real-to-Complex FFT for a single frame
     * 
     * Computes the FFT of a single frame of audio data with an optional window.
     * 
     * @param frame Input audio frame (1D vector, length >= n_fft)
     * @param n_fft FFT size
     * @param window Window coefficients, empty if no windowing is desired
     * @return Complex FFT output (length n_fft/2 + 1)
     */
    std::vector<std::complex<float>> rfft(
        const std::vector<float>& frame,
        int n_fft = 400,
        const std::vector<float>& window = {}
    );

    /**
     * Compute Short-Time Fourier Transform (STFT)
     * 
     * Computes the STFT of an input waveform, producing a complex-valued spectrogram.
     * Aligns with torchaudio.transforms.Spectrogram with power=0.0.
     * 
     * @param waveform Input audio waveform data (1D vector)
     * @param n_fft FFT size
     * @param hop_length Hop length between frames
     * @param win_length Window length, defaults to n_fft
     * @param window_fn Window function, supports "hann", "hamming", "blackman", "bartlett", "rect", "sqrt_hann"
     * @param center Whether to pad the signal, defaults to true
     * @param pad_mode Padding mode, defaults to "reflection"
     * @return Complex spectrogram array (num_frames x n_fft/2 + 1)
     */
    std::vector<std::vector<std::complex<float>>> stft(
        const std::vector<float>& waveform, 
        int n_fft = 400, 
        int hop_length = 200, 
        int win_length = -1, 
        const std::string& window_fn = "hann", 
        bool center = true,
        const std::string& pad_mode = "reflection"
    );

private:
    // 私有工具函數
    float hzToMel(float freq, const std::string& mel_scale);
    float melToHz(float mel, const std::string& mel_scale);
    std::vector<float> padSignal(const std::vector<float>& signal, int pad_length, const std::string& pad_mode);
    std::vector<std::vector<float>> powerSpectrogram(const std::vector<std::vector<std::complex<float>>>& stft_result, 
                                                    float power, bool normalized);
    std::vector<std::vector<float>> amplitudeToDb(const std::vector<std::vector<float>>& spectrogram, 
                                                 float ref, float top_db);
    std::vector<std::vector<float>> createMelFilterbank(int n_fft, int sample_rate, int n_mels, 
                                                       float f_min, float f_max, bool htk);
    std::vector<std::vector<float>> dct(const std::vector<std::vector<float>>& mel_spectrogram, 
                                       int n_mfcc, int dct_type, const std::string& norm);
    std::vector<std::vector<float>> createTriangularFilterbank(const std::vector<float>& all_freqs,
                                                                const std::vector<float>& f_pts);
};