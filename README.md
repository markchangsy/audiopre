# AudioPreprocessing Library

The `AudioPreprocessing` library is a C++-based audio processing toolkit designed to compute various audio features such as spectrograms, log spectrograms, Mel spectrograms, and Mel-frequency cepstral coefficients (MFCCs). It is compatible with `torchaudio` and provides a Python interface via `pybind11`. This library leverages `FFTW3` for efficient Fourier transforms and supports advanced audio preprocessing tasks.

## Features

- **Spectrogram**: Compute raw spectrograms with customizable FFT size, hop length, window function, and power settings.
- **Log Spectrogram**: Generate log power spectrograms by applying a logarithmic transformation to the power spectrogram.
- **Mel Spectrogram**: Calculate Mel spectrograms with configurable Mel filter banks and frequency ranges.
- **MFCC**: Compute Mel-frequency cepstral coefficients with options for DCT type and normalization.
- Supports multiple window functions (Hann, Hamming, Blackman, Bartlett, Rectangular).
- Flexible padding modes (reflection, constant, edge).
- Integration with NumPy for seamless data exchange between C++ and Python.

## Processing Flow

The following diagram illustrates the audio processing pipeline supported by the `AudioPreprocessing` library, showing the transformations from a time-domain waveform to various frequency-domain representations:

![Audio Processing Flow](docs/audio_processing_flow.png)

**Note**: Transforms shown with dotted lines (e.g., `T_GriffinLim`, `T_InverseSpectrogram`, `T_InverseMelScale`) are approximations and not currently implemented in this library.

## Prerequisites

Before installing and using the library, ensure you have the following dependencies installed:

- **C++ Compiler**: A C++17-compatible compiler (e.g., GCC, Clang, MSVC).
- **Python**: Version 3.6 or higher.
- **FFTW3**: Fast Fourier Transform library for efficient signal processing.
  - On Ubuntu: `sudo apt-get install libfftw3-dev`
  - On macOS: `brew install fftw`
  - On Windows: Download precompiled binaries or build from source (see [FFTW website](http://www.fftw.org/)).
- **pybind11**: For binding C++ code to Python.
  - Install via pip: `pip install pybind11`
- **NumPy**: For array handling in Python.
  - Install via pip: `pip install numpy`
- **CMake**: For building the library (version 3.12 or higher).
  - On Ubuntu: `sudo apt-get install cmake`
  - On macOS: `brew install cmake`
  - On Windows: Download from [CMake website](https://cmake.org/download/).

## Installation

Follow these steps to build and install the `AudioPreprocessing` library as a Python module:

1. **Clone the Repository** (if applicable):
   ```bash
   git clone <repository_url>
   cd <repository_directory>
   ```

2. **Set Up a Virtual Environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Python Dependencies**:
   ```bash
   pip install pybind11 numpy
   ```

4. **Install the Python Module**:
   From the project root directory, install the module using pip:
   ```bash
   pip install .
   ```
   This will copy the compiled module to your Python environment, making it available for import.

5. **Verify Installation**:
   Test the installation by importing the module in Python:
   ```python
   import audiopre
   print(audiopre.__doc__)
   ```
   This should print: `Audio preprocessing tools compatible with torchaudio`.

## Usage

The `AudioPreprocessing` class provides several public methods for audio feature extraction. Below are examples of how to call these methods in Python.

### Importing the Module

```python
import audiopre
import numpy as np
```

### Initializing the AudioPreprocessing Class

```python
processor = audiopre.AudioPreprocessing()
```

### 1. Spectrogram

Compute a raw spectrogram from an input waveform.

```python
# Example waveform (1D NumPy array)
waveform = np.random.randn(16000).astype(np.float32)  # 1-second audio at 16kHz

# Compute spectrogram
spec = processor.spectrogram(
    waveform=waveform,
    n_fft=400,
    hop_length=200,
    win_length=400,
    window_fn="hann",
    power=2.0,
    normalized=False,
    center=True,
    pad_mode="reflection"
)

print("Spectrogram shape:", spec.shape)  # Shape: (num_frames, n_fft/2 + 1)
```

### 2. Log Spectrogram

Compute a log power spectrogram by applying a logarithmic transformation to the power spectrogram, with a minimum value of `1e-12` to avoid numerical instability.

```python
log_spec = processor.log_spectrogram(
    waveform=waveform,
    n_fft=400,
    hop_length=200,
    win_length=400,
    window_fn="hann",
    normalized=False,
    center=True,
    pad_mode="reflection"
)

print("Log Spectrogram shape:", log_spec.shape)  # Shape: (num_frames, n_fft/2 + 1)
```

**Note**: The current implementation of `log_spectrogram` ignores the `ref` and `top_db` parameters and directly applies the transformation `log10(max(sig^2, 1e-12))` to the power spectrogram.

### 3. Mel Spectrogram

Compute a Mel spectrogram with customizable Mel filter banks.

```python
mel_spec = processor.melspectrogram(
    waveform=waveform,
    sample_rate=16000,
    n_fft=400,
    hop_length=200,
    win_length=400,
    window_fn="hann",
    power=2.0,
    normalized=False,
    center=True,
    pad_mode="reflection",
    n_mels=128,
    f_min=0.0,
    f_max=8000.0,
    htk=True
)

print("Mel Spectrogram shape:", mel_spec.shape)  # Shape: (num_frames, n_mels)
```

### 4. MFCC

Compute Mel-frequency cepstral coefficients.

```python
# Optional melkwargs dictionary for Mel spectrogram parameters
melkwargs = {
    "n_fft": 400,
    "hop_length": 200,
    "win_length": 400,
    "n_mels": 128
}

mfcc = processor.mfcc(
    waveform=waveform,
    sample_rate=16000,
    n_mfcc=40,
    dct_type=2,
    norm="ortho",
    log_mels=True,
    melkwargs=melkwargs
)

print("MFCC shape:", mfcc.shape)  # Shape: (num_frames, n_mfcc)
```

## Notes

- **Input Waveform**: The input `waveform` must be a 1D NumPy array of type `np.float32`. Ensure the data is properly scaled and normalized as needed.
- **Parameter Defaults**: The methods provide sensible defaults (e.g., `n_fft=400`, `hop_length=200`, `window_fn="hann"`), but you can customize them to suit your needs.
- **Window Functions**: Supported options are `"hann"`, `"hamming"`, `"blackman"`, `"bartlett"`, and `"rect"` (rectangular/boxcar).
- **Padding Modes**: Supported options are `"reflection"`, `"constant"`, and `"edge"`.
- **Performance**: The library uses `FFTW3` for efficient FFT computations, but large `n_fft` values or long waveforms may increase computation time.
- **Error Handling**: Invalid parameters (e.g., negative `n_fft`) will raise exceptions with descriptive messages.
- **Log Spectrogram Specifics**: The `log_spectrogram` method applies a simple logarithmic transformation (`log10(max(sig^2, 1e-12))`) to the power spectrogram

## Troubleshooting

- **Module Not Found**: Ensure the `pip install .` command was successful and that you are using the correct Python environment.
- **FFTW3 Not Found**: Verify that `libfftw3` is installed and accessible. On some systems, you may need to set `LD_LIBRARY_PATH` (Linux) or add FFTW3 to your PATH (Windows).
- **Memory Issues**: For very long waveforms, consider downsampling or processing in chunks to avoid memory exhaustion.
- **CMake Errors**: Ensure all dependencies (e.g., `pybind11`, `FFTW3`) are installed and that CMake can find them. You may need to specify paths using `-DFFTW_DIR` or `-Dpybind11_DIR`.

