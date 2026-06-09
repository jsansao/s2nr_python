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
from scipy.ndimage import median_filter
from scipy.signal import medfilt
from .ridgesegment import ridgesegment
from .ridgeorient import ridgeorient
from .ridgefreq import ridgefreq
from .ridgefilter import ridgefilter


def s2nr_measurement(im, imlog, param=None):
    if param is None:
        eps = 1e-12
        blksze1 = 4
        thresh = 1e-2
        blksze2 = 16
        FS = 22050
        gradientsigma = 1
        blocksigma = 5
        orientsmoothsigma = 5
        windsze = 5
        minWaveLength = 1
        maxWaveLength = 15
        kx = 0.05
        ky = 0.05
        rthresh = 0.6
        OFFSET = 10
        TotalTime = 3
    else:
        eps = param['eps']
        blksze1 = param['blksze1']
        thresh = param['thresh']
        blksze2 = param['blksze2']
        FS = param['FS']
        gradientsigma = param['gradientsigma']
        blocksigma = param['blocksigma']
        orientsmoothsigma = param['orientsmoothsigma']
        windsze = param['windsze']
        minWaveLength = param['minWaveLength']
        maxWaveLength = param['maxWaveLength']
        kx = param['kx']
        ky = param['ky']
        rthresh = param['rthresh']
        OFFSET = param['OFFSET']
        TotalTime = param['TotalTime']

    normim, mask = ridgesegment(imlog, blksze1, thresh)[:2]

    orientim, reliability = ridgeorient(normim, gradientsigma, blocksigma, orientsmoothsigma)

    freq, medfreq = ridgefreq(normim, mask, orientim, blksze2, windsze, minWaveLength, maxWaveLength)

    freq = medfreq * mask

    newim = ridgefilter(normim, orientim, freq, kx, ky, 0)

    binim = newim > 0

    MascaraR = reliability > rthresh
    Mascara = binim.astype(float) * mask.astype(float) * MascaraR.astype(float)

    MascaraNew = Mascara

    ImM = MascaraNew * im
    ImMNot = (~MascaraNew.astype(bool)).astype(float) * im
    ImMNot = median_filter(ImMNot, size=3)

    SImH = np.sum(ImM ** 2, axis=0)
    SImM = np.sum(im ** 2, axis=0)
    SImMNot = np.sum(ImMNot ** 2, axis=0)

    Temp = (SImM + eps) / (SImMNot + eps)
    Temp2 = (SImH + eps) / (SImMNot + eps)
    Temp_filt = medfilt(Temp, kernel_size=15)
    Temp2_filt = medfilt(Temp2, kernel_size=15)
    HNR = 10 * np.log10(Temp2_filt)
    SNR = 10 * np.log10(Temp_filt)

    return HNR, SNR
