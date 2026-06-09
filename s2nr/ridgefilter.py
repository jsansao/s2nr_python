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
from scipy.ndimage import rotate


def ridgefilter(im, orient, freq, kx, ky, showfilter=0):
    angleInc = 1

    im = im.astype(np.float64)
    rows, cols = im.shape
    newim = np.zeros((rows, cols))

    validr, validc = np.where(freq > 0)

    freq_rounded = freq.copy()
    freq_rounded[validr, validc] = np.round(freq[validr, validc] * 100) / 100

    unfreq = np.unique(freq_rounded[validr, validc])

    freqindex = np.zeros(101, dtype=int)
    for k, uf in enumerate(unfreq):
        idx = int(round(uf * 100))
        if 0 <= idx <= 100:
            freqindex[idx] = k

    filters = [[None for _ in range(180 // angleInc)] for _ in range(len(unfreq))]
    sze = np.zeros(len(unfreq), dtype=int)

    for k, uf in enumerate(unfreq):
        sigmax = (1.0 / uf) * kx
        sigmay = (1.0 / uf) * ky

        sze_k = int(round(3 * max(sigmax, sigmay)))
        sze[k] = sze_k

        x = np.arange(-sze_k, sze_k + 1)
        y = np.arange(-sze_k, sze_k + 1)
        X, Y = np.meshgrid(x, y)

        reffilter = np.exp(-(X ** 2 / sigmax ** 2 + Y ** 2 / sigmay ** 2) / 2) * np.cos(
            2 * np.pi * uf * X
        )

        for o in range(180 // angleInc):
            angle = -((o + 1) * angleInc + 90)
            filters[k][o] = rotate(reffilter, angle, order=1, reshape=False, mode='constant', cval=0)

    if showfilter:
        import matplotlib.pyplot as plt
        plt.figure(7)
        plt.imshow(filters[0][-1], cmap='gray')
        plt.title('Gabor Filter')

    maxsze = sze[0]
    boundary_mask = (
        (validr > maxsze) & (validr < rows - maxsze) &
        (validc > maxsze) & (validc < cols - maxsze)
    )
    finalind = np.where(boundary_mask)[0]

    maxorientindex = int(round(180 / angleInc))
    orientindex = np.round(orient / np.pi * 180 / angleInc).astype(int)
    orientindex[orientindex < 1] += maxorientindex
    orientindex[orientindex > maxorientindex] -= maxorientindex
    orientindex = orientindex - 1

    for k_idx in finalind:
        r = validr[k_idx]
        c = validc[k_idx]

        fi = int(freqindex[int(round(freq_rounded[r, c] * 100))])
        s = sze[fi]

        local_region = im[r - s:r + s + 1, c - s:c + s + 1]
        newim[r, c] = np.sum(local_region * filters[fi][orientindex[r, c]])

    return newim
