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


def normalise(im, reqmean=None, reqvar=None):
    if reqmean is None and reqvar is None:
        if im.ndim == 3:
            import matplotlib.colors as mcolors
            hsv = mcolors.rgb_to_hsv(im)
            v = hsv[:, :, 2]
            v = v - v.min()
            v = v / v.max()
            hsv[:, :, 2] = v
            return mcolors.hsv_to_rgb(hsv)
        else:
            im = im.astype(np.float64)
            n = im - im.min()
            n = n / n.max()
            return n
    else:
        if im.ndim == 3:
            raise ValueError('cannot normalise colour image to desired mean and variance')
        im = im.astype(np.float64)
        im = im - im.mean()
        im = im / im.std(ddof=1)
        n = reqmean + im * np.sqrt(reqvar)
        return n
