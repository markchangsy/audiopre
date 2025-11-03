# example.py
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import audiopre
import torch
import torchaudio
import torchaudio.transforms as T
import soundfile as sf

waveform, fs = sf.read("mix.wav", dtype='float32')

sample_rate = 16000
duration = 2.0  # 秒
waveform = waveform[:int(sample_rate*duration)]

torch_waveform = torch.from_numpy(waveform).type(torch.float).unsqueeze(0)

audio_processor = audiopre.AudioPreprocessing()

n_fft = 512
hop_length = 200
win_length = 400
f_min = 0
f_max = 8000
n_mels = 64
n_mfcc = 40


kn_stft = audio_processor.stft(
    waveform, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
    window_fn = "sqrt_hann"
)

window = torch.hann_window(win_length).sqrt()
torch_stft = torch.stft(torch_waveform, n_fft=n_fft, hop_length=hop_length,
    win_length=win_length, window=window, return_complex=True, center=True
)
torch_stft = torch_stft.squeeze().numpy().T

kn_spectrogram = audio_processor.spectrogram(
    waveform, n_fft=n_fft, hop_length=hop_length, win_length=win_length, power=2.0
)

torch_spec = T.Spectrogram(
    n_fft=n_fft, hop_length=hop_length, win_length=win_length, power=2.0
)(torch_waveform)

torch_spec_np = torch_spec.squeeze().numpy().T


# 計算 Mel 頻譜圖
kn_mel_spec = audio_processor.melspectrogram(
    waveform, sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, 
    win_length=win_length, n_mels=n_mels, f_min=f_min, f_max=f_max)

# 使用 torchaudio 計算 Mel 頻譜圖
mel_transform = T.MelSpectrogram(
    sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, 
    win_length=win_length, n_mels=n_mels, 
    f_min=f_min, f_max=f_max, mel_scale='htk')

torch_mel_spec = mel_transform(torch_waveform).squeeze().numpy().T

# 計算 MFCC
kn_mfcc = audio_processor.mfcc(
    waveform, sample_rate=sample_rate, n_mfcc=n_mfcc, melkwargs={
        'n_fft': n_fft, 'hop_length': hop_length, 'win_length': win_length, 'n_mels': n_mels
    }
)
# 使用 torchaudio 計算 MFCC
torch_mfcc = T.MFCC(
    sample_rate=sample_rate, n_mfcc=n_mfcc, 
    melkwargs={'n_fft': n_fft, 'hop_length': hop_length, 'win_length': win_length, 'n_mels': n_mels}
)(torch_waveform)

torch_mfcc = torch_mfcc.squeeze().numpy().T

print(f"Stft 最大差異: {np.max(np.abs(kn_stft[0] - torch_stft[0]))}")
print(f"Spectrogram 最大差異: {np.max(np.abs(kn_spectrogram[0] - torch_spec_np[0]))}")
print(f"Mel Spectrogram 最大差異: {np.max(np.abs(kn_mel_spec[0] - torch_mel_spec[0]))}")
print(f"Mfcc 最大差異: {np.max(np.abs(kn_mfcc[0] - torch_mfcc[0]))}")
