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
from .freqest import freqest


def ridgefreq(im, mask, orient, blksze, windsze, minWaveLength, maxWaveLength):
    rows, cols = im.shape
    freq = np.zeros_like(im)

    for r in range(0, rows - blksze, blksze):
        for c in range(0, cols - blksze, blksze):
            blkim = im[r:r + blksze, c:c + blksze]
            blkor = orient[r:r + blksze, c:c + blksze]

            freq[r:r + blksze, c:c + blksze] = freqest(
                blkim, blkor, windsze, minWaveLength, maxWaveLength
            )

    freq = freq * mask

    valid = freq[freq > 0]
    if len(valid) > 0:
        medianfreq = np.median(valid)
    else:
        medianfreq = 0

    return freq, medianfreq
