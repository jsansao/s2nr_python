import numpy as np
from s2nr import s2nr_call

filename = 'your_audio.wav'
NFFT = 512
RTH = 0.6
alpha = 0.9
sigma = 0.1

S2NR, T_axis, S2NR_mean = s2nr_call(filename, NFFT, RTH, alpha, sigma)

print(f"S2NR mean: {S2NR_mean:.2f} dB")
print(f"S2NR vector shape: {S2NR.shape}")
print(f"Time axis shape: {T_axis.shape}")
