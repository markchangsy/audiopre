// PyAudioProcessing.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <map>
#include <variant>
#include "AudioPreprocessing.h"

namespace py = pybind11;

// 將 C++ std::vector<std::vector<float>> 轉換為 numpy 數組
py::array_t<float> vectorToNumpy(const std::vector<std::vector<float>>& vec) {
    if (vec.empty()) {
        return py::array_t<float>();
    }
    
    size_t rows = vec.size();
    size_t cols = vec[0].size();
    
    // 創建具有適當形狀的 numpy 數組
    py::array_t<float> result({rows, cols});
    auto buffer = result.request();
    float* ptr = static_cast<float*>(buffer.ptr);
    
    // 複製數據
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            ptr[i * cols + j] = vec[i][j];
        }
    }
    
    return result;
}

py::array_t<float> vector1DToNumpy(const std::vector<float>& vec) {
    if (vec.empty()) {
        return py::array_t<float>();
    }
    
    size_t size = vec.size();
    
    // 創建 numpy 數組
    py::array_t<float> result({size});
    auto buffer = result.request();
    float* ptr = static_cast<float*>(buffer.ptr);
    
    // 複製數據
    std::copy(vec.begin(), vec.end(), ptr);
    
    return result;
}

py::array_t<std::complex<float>> vectorComplexToNumpy(const std::vector<std::vector<std::complex<float>>>& vec) {
    if (vec.empty()) {
        return py::array_t<std::complex<float>>();
    }
    
    size_t rows = vec.size();
    size_t cols = vec[0].size();
    
    // 創建 numpy 數組
    py::array_t<std::complex<float>> result({rows, cols});
    auto buffer = result.request();
    std::complex<float>* ptr = static_cast<std::complex<float>*>(buffer.ptr);
    
    // 複製數據
    for (size_t i = 0; i < rows; ++i) {
        std::copy(vec[i].begin(), vec[i].end(), ptr + i * cols);
    }
    
    return result;
}

// 將 numpy 數組轉換為 C++ std::vector<float>
std::vector<float> numpyToVector(py::array_t<float> array) {
    py::buffer_info buf = array.request();
    float* ptr = static_cast<float*>(buf.ptr);
    size_t size = 1;
    for (size_t i = 0; i < buf.ndim; ++i) {
        size *= buf.shape[i];
    }
    
    return std::vector<float>(ptr, ptr + size);
}

// 將 numpyToMap 函數用於處理可選參數
std::map<std::string, std::variant<int, float, std::string, bool>> dictToVariantMap(py::dict dict) {
    std::map<std::string, std::variant<int, float, std::string, bool>> result;
    
    for (auto item : dict) {
        std::string key = py::cast<std::string>(item.first);
        
        if (py::isinstance<py::int_>(item.second)) {
            result[key] = py::cast<int>(item.second);
        } else if (py::isinstance<py::float_>(item.second)) {
            result[key] = py::cast<float>(item.second);
        } else if (py::isinstance<py::str>(item.second)) {
            result[key] = py::cast<std::string>(item.second);
        } else if (py::isinstance<py::bool_>(item.second)) {
            result[key] = py::cast<bool>(item.second);
        }
    }
    
    return result;
}

PYBIND11_MODULE(audiopre, m) {
    m.doc() = "Audio preprocessing tools compatible with torchaudio";
    
    py::class_<AudioPreprocessing>(m, "AudioPreprocessing")
        .def(py::init<>())
        .def("rfft", [](AudioPreprocessing& self, py::array_t<float> frame, 
                        int n_fft, const std::string& window_fn = "") {
            auto vec_frame = numpyToVector(frame);
            std::vector<float> window;
            if (!window_fn.empty()) {
                window = self.createWindow(n_fft, window_fn);
            }
            auto result = self.rfft(vec_frame, n_fft, window);
            return vectorComplexToNumpy({result}); // Wrap in a vector for 2D NumPy array
        }, py::arg("frame"), py::arg("n_fft"), py::arg("window_fn") = "",
           "Compute real-to-complex FFT for a single audio frame")
        .def("stft", [](AudioPreprocessing& self, py::array_t<float> waveform, 
                              int n_fft, int hop_length, int win_length, const std::string& window_fn,
                              bool center, const std::string& pad_mode) {
            auto vec_waveform = numpyToVector(waveform);
            auto result = self.stft(vec_waveform, n_fft, hop_length, win_length, window_fn, 
                                    center, pad_mode);
            return vectorComplexToNumpy(result);
        }, py::arg("waveform"), py::arg("n_fft") = 400, py::arg("hop_length") = 200, 
           py::arg("win_length") = -1, py::arg("window_fn") = "hann", py::arg("center") = true, 
           py::arg("pad_mode") = "reflection",
           "Compute stft for the input signal")

        .def("spectrogram", [](AudioPreprocessing& self, py::array_t<float> waveform, 
                              int n_fft, int hop_length, int win_length, const std::string& window_fn,
                              float power, bool normalized, bool center, const std::string& pad_mode) {
            auto vec_waveform = numpyToVector(waveform);
            auto result = self.spectrogram(vec_waveform, n_fft, hop_length, win_length, window_fn, 
                                         power, normalized, center, pad_mode);
            return vectorToNumpy(result);
        }, py::arg("waveform"), py::arg("n_fft") = 400, py::arg("hop_length") = 200, 
           py::arg("win_length") = -1, py::arg("window_fn") = "hann", py::arg("power") = 2.0,
           py::arg("normalized") = false, py::arg("center") = true, py::arg("pad_mode") = "reflection",
           "Compute spectrogram for the input signal")
        
        .def("log_spectrogram", [](AudioPreprocessing& self, py::array_t<float> waveform, 
                                  int n_fft, int hop_length, int win_length, const std::string& window_fn,
                                  bool normalized, bool center, const std::string& pad_mode) {
            auto vec_waveform = numpyToVector(waveform);
            auto result = self.log_spectrogram(vec_waveform, n_fft, hop_length, win_length, window_fn, 
                                             normalized, center, pad_mode);
            return vectorToNumpy(result);
        }, py::arg("waveform"), py::arg("n_fft") = 400, py::arg("hop_length") = 200, 
           py::arg("win_length") = -1, py::arg("window_fn") = "hann", py::arg("normalized") = false,
           py::arg("center") = true, py::arg("pad_mode") = "reflection", 
           "Compute log power spectrogram for the input signal")
        
        .def("melspectrogram", [](AudioPreprocessing& self, py::array_t<float> waveform, int sample_rate,
                                 int n_fft, int hop_length, int win_length, const std::string& window_fn,
                                 float power, bool normalized, bool center, const std::string& pad_mode,
                                 int n_mels, float f_min, float f_max, bool htk) {
            auto vec_waveform = numpyToVector(waveform);
            auto result = self.melspectrogram(vec_waveform, sample_rate, n_fft, hop_length, win_length, 
                                             window_fn, power, normalized, center, pad_mode, 
                                             n_mels, f_min, f_max, htk);
            return vectorToNumpy(result);
        }, py::arg("waveform"), py::arg("sample_rate") = 16000, py::arg("n_fft") = 400, 
           py::arg("hop_length") = 200, py::arg("win_length") = -1, py::arg("window_fn") = "hann", 
           py::arg("power") = 2.0, py::arg("normalized") = false, py::arg("center") = true, 
           py::arg("pad_mode") = "reflection", py::arg("n_mels") = 128, py::arg("f_min") = 0.0,
           py::arg("f_max") = -1.0, py::arg("htk") = false, "Compute mel spectrogram for the input signal")
        
        .def("mfcc", [](AudioPreprocessing& self, py::array_t<float> waveform, int sample_rate,
                       int n_mfcc, int dct_type, const std::string& norm, bool log_mels, py::dict melkwargs) {
            auto vec_waveform = numpyToVector(waveform);
            auto map_melkwargs = dictToVariantMap(melkwargs);
            auto result = self.mfcc(vec_waveform, sample_rate, n_mfcc, dct_type, norm, log_mels, map_melkwargs);
            return vectorToNumpy(result);
        }, py::arg("waveform"), py::arg("sample_rate") = 16000, py::arg("n_mfcc") = 40, 
           py::arg("dct_type") = 2, py::arg("norm") = "ortho", py::arg("log_mels") = true,
           py::arg("melkwargs") = py::dict(), "Compute MFCC for the input signal");
}