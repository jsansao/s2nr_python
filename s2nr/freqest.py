# S2NR - Signal-to-Noise Ratio for dysphonic voices
# Copyright (C) 2024  João Sansão, Maurílio Vieira
#
# Adapted from Peter Kovesi's MATLAB fingerprint enhancement code
# (https://www.peterkovesi.com/matlabfns/)
# Original copyright (C) 1996-2005 Peter Kovesi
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
from scipy.ndimage import rotate, maximum_filter1d


def freqest(im, orientim, windsze, minWaveLength, maxWaveLength):
    debug = 0

    rows, cols = im.shape

    orientim_flat = 2 * orientim.ravel()
    cosorient = np.mean(np.cos(orientim_flat))
    sinorient = np.mean(np.sin(orientim_flat))
    orient = np.arctan2(sinorient, cosorient) / 2

    rotim = rotate(im, orient / np.pi * 180 + 90, order=0, reshape=False, mode='constant', cval=0)

    cropsze = int(rows / np.sqrt(2))
    offset = int((rows - cropsze) / 2)
    rotim = rotim[offset:offset + cropsze, offset:offset + cropsze]

    proj = np.sum(rotim, axis=0)

    dilation = maximum_filter1d(proj, windsze, mode='constant', cval=0)

    maxpts = (dilation == proj) & (proj > np.mean(proj))
    maxind = np.where(maxpts)[0]

    if len(maxind) < 2:
        freqim = np.zeros_like(im)
    else:
        NoOfPeaks = len(maxind)
        waveLength = (maxind[-1] - maxind[0]) / (NoOfPeaks - 1)
        if minWaveLength < waveLength < maxWaveLength:
            freqim = (1.0 / waveLength) * np.ones_like(im)
        else:
            freqim = np.zeros_like(im)

    if debug:
        import matplotlib.pyplot as plt
        plt.figure(1)
        plt.imshow(im, cmap='gray')
        plt.figure(2)
        plt.imshow(rotim, cmap='gray')
        plt.figure(3)
        plt.plot(proj)
        meanproj = np.mean(proj)
        if len(maxind) < 2:
            print('No peaks found')
        else:
            plt.plot(maxind, dilation[maxind], 'r*')
            waveLength = (maxind[-1] - maxind[0]) / (NoOfPeaks - 1)

    return freqim
