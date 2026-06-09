# S2NR — Signal-to-Noise Ratio for dysphonic voices

Python implementation of the **S2NR** (Signal-to-Noise Ratio) measurement
algorithm for dysphonic voices. The method processes a speech spectrogram
using fingerprint-enhancement techniques (oriented Gabor filtering) to
separate harmonic (signal) from noisy components.

## Reference

> Vieira, M. N., Sansão, J. P. H., & Yehia, H. C. (2014). Measurement of
> signal-to-noise ratio in dysphonic voices by image processing of
> spectrograms. *Speech Communication*, 61, 17–32.

## Credits

- **João Sansão** and **Maurílio Vieira** — original S2NR algorithm (MATLAB)
- **Peter Kovesi** — fingerprint enhancement routines (normalise, ridge
  segment, ridge orient, ridge frequency, ridge filter) adapted from
  [MATLAB code](https://www.peterkovesi.com/matlabfns/)

## Installation

```bash
pip install .
```

Requires Python ≥ 3.8, NumPy, and SciPy.

## Usage

```python
from s2nr import s2nr_call

S2NR, T_axis, S2NR_mean = s2nr_call('audio.wav')
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `NFFT`    | 512     | FFT window size |
| `RTH`     | 0.6     | Reliability threshold |
| `alpha`   | 0.9     | STFT window overlap fraction |
| `sigma`   | 0.1     | Image segmentation threshold |

### Returns

| Output      | Description |
|-------------|-------------|
| `S2NR`      | Time-varying S2NR vector (dB) |
| `T_axis`    | Time axis (seconds) |
| `S2NR_mean` | Mean S2NR over the central 50% of the utterance (dB) |

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later).
See [LICENSE](LICENSE).
