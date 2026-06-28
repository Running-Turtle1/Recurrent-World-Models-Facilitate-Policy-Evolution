import numpy as np
from PIL import Image


def _bilinear_resample():
  if hasattr(Image, 'Resampling'):
    return Image.Resampling.BILINEAR
  return Image.BILINEAR


def _to_uint8(arr, cmin=None, cmax=None):
  arr = np.asarray(arr)
  if arr.dtype == np.uint8 and cmin is None and cmax is None:
    return arr

  arr = arr.astype(np.float32)
  lo = arr.min() if cmin is None else cmin
  hi = arr.max() if cmax is None else cmax
  if hi <= lo:
    return np.zeros(arr.shape, dtype=np.uint8)

  arr = (arr - lo) * (255.0 / (hi - lo))
  return np.clip(arr, 0, 255).round().astype(np.uint8)


def resize(arr, size):
  """Small Pillow-backed replacement for scipy.misc.imresize."""
  arr = np.asarray(arr)
  image = Image.fromarray(_to_uint8(arr))
  height, width = size
  resized = image.resize((int(width), int(height)), _bilinear_resample())
  return np.asarray(resized)


def toimage(arr, cmin=None, cmax=None):
  return Image.fromarray(_to_uint8(arr, cmin=cmin, cmax=cmax))
