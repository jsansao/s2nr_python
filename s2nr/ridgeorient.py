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
from scipy.ndimage import gaussian_filter


def ridgeorient(im, gradientsigma, blocksigma, orientsmoothsigma):
    rows, cols = im.shape

    Gx = gaussian_filter(im, gradientsigma, order=[1, 0], mode='constant', cval=0)
    Gy = gaussian_filter(im, gradientsigma, order=[0, 1], mode='constant', cval=0)

    Gxx = Gx ** 2
    Gxy = Gx * Gy
    Gyy = Gy ** 2

    Gxx = gaussian_filter(Gxx, blocksigma, mode='constant', cval=0)
    Gxy = 2 * gaussian_filter(Gxy, blocksigma, mode='constant', cval=0)
    Gyy = gaussian_filter(Gyy, blocksigma, mode='constant', cval=0)

    denom = np.sqrt(Gxy ** 2 + (Gxx - Gyy) ** 2) + np.finfo(float).eps
    sin2theta = Gxy / denom
    cos2theta = (Gxx - Gyy) / denom

    cos2theta = gaussian_filter(cos2theta, orientsmoothsigma, mode='constant', cval=0)
    sin2theta = gaussian_filter(sin2theta, orientsmoothsigma, mode='constant', cval=0)

    orientim = np.pi / 2 + np.arctan2(sin2theta, cos2theta) / 2

    Imin = (Gyy + Gxx) / 2 - (Gxx - Gyy) * cos2theta / 2 - Gxy * sin2theta / 2
    Imax = Gyy + Gxx - Imin

    reliability = 1 - Imin / (Imax + 0.001)
    reliability = reliability * (denom > 0.001)

    return orientim, reliability
