# S2NR - Signal-to-Noise Ratio for dysphonic voices
# Copyright (C) 2024  João Sansão, Maurílio Vieira
#
# Original MATLAB implementation by João Sansão and Maurílio Vieira (2011).
# Ported to Python under GPLv3.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from .normalise import normalise
from .s2nr_measurement import s2nr_measurement


def s2nr_from_signal(Y, rate, NFFT=512, RTH=0.6, alpha=0.9, sigma=0.1):
    NOVERLAP = int(np.ceil(alpha * NFFT))
    OFFSET = 10

    if Y.ndim > 1:
        Y = np.mean(Y, axis=1)
    Y = Y.astype(np.float64)

    param = {
        'eps': 1e-16,
        'blksze1': 5,
        'thresh': sigma,
        'blksze2': 16,
        'gradientsigma': 1,
        'blocksigma': 5,
        'orientsmoothsigma': 5,
        'windsze': 5,
        'minWaveLength': 1,
        'maxWaveLength': 15,
        'kx': 0.15,
        'ky': 0.15,
        'rthresh': RTH,
        'OFFSET': OFFSET,
        'NFFT': NFFT,
        'NOVERLAP': NOVERLAP,
        'TotalTime': (len(Y) - 1) / rate,
        'FS': rate,
    }

    Y = Y / np.max(np.abs(Y))

    f, t, B = stft(Y, fs=rate, window='hann', nperseg=NFFT, noverlap=NOVERLAP, nfft=NFFT, return_onesided=True)
    Ampli = np.abs(B)
    AmpliNorm = normalise(Ampli)

    AmpliLog = 20 * np.log10(np.abs(B) + 1e-8)
    AmpliNormLog = normalise(AmpliLog)

    SpectrumInput = np.vstack([np.zeros((OFFSET, AmpliNorm.shape[1])), AmpliNorm])
    SpectrumInputLog = np.vstack([np.zeros((OFFSET, AmpliNormLog.shape[1])), AmpliNormLog])

    HNR, SNR = s2nr_measurement(SpectrumInput, SpectrumInputLog, param)

    T_axis = np.arange(len(HNR)) / rate

    idx_start = int(np.floor(0.25 * len(HNR)))
    idx_end = int(np.floor(0.75 * len(HNR)))
    S2NR_mean = 10 * np.log10(np.mean(10 ** (HNR[idx_start:idx_end] / 10)))

    return HNR, T_axis, S2NR_mean


def s2nr_call(filename, NFFT=512, RTH=0.6, alpha=0.9, sigma=0.1):
    rate, data = wavfile.read(filename)
    if data.dtype == np.int16:
        Y = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        Y = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        Y = (data.astype(np.float64) - 128) / 128.0
    else:
        Y = data.astype(np.float64)

    return s2nr_from_signal(Y, rate, NFFT, RTH, alpha, sigma)
