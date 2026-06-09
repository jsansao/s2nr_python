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
from .normalise import normalise


def ridgesegment(im, blksze, thresh):
    im = normalise(im, 0, 1)

    rows, cols = im.shape
    stddevim = np.zeros_like(im)
    for r in range(0, rows, blksze):
        for c in range(0, cols, blksze):
            r_end = min(r + blksze, rows)
            c_end = min(c + blksze, cols)
            block = im[r:r_end, c:c_end]
            std_val = np.std(block, ddof=1)
            stddevim[r:r_end, c:c_end] = std_val

    mask = stddevim > thresh

    im = im.astype(np.float64)
    im = im - im[mask].mean()
    normim = im / im[mask].std(ddof=1)

    maskind = np.where(mask)

    return normim, mask, maskind
