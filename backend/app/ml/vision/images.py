"""
Opening images safely, the same way at upload, training and prediction.

Every image is decoded with Pillow behind a pixel limit (decompression bomb guard), turned the
right way up (EXIF), reduced to its first frame (GIF / multi-page TIFF) and converted to RGB
(CMYK, palette, 16-bit, transparency). Files are opened in `with` blocks so Windows never
keeps a lock on them.
"""

import io
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import get_settings


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
FORMATS = {"JPEG", "PNG", "BMP", "WEBP", "GIF", "TIFF", "MPO"}
THUMBNAIL_MAX = 512


class BadImage(ValueError):
    """The file is not an image we accept; the message says why, in plain words."""


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    mode: str
    format: str


def _limit() -> int:
    return get_settings().image_max_pixels


def _open(source: Path | bytes) -> Image.Image:
    Image.MAX_IMAGE_PIXELS = _limit()
    data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            image = Image.open(io.BytesIO(data))
            if image.format not in FORMATS:
                raise BadImage(f"unsupported image format {image.format}")
            if image.width * image.height > _limit():
                raise BadImage(f"{image.width}x{image.height} is larger than {_limit() / 1e6:.0f} megapixels")
            image.load()
        except BadImage:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise BadImage(f"larger than {_limit() / 1e6:.0f} megapixels")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise BadImage(f"not a readable image ({type(exc).__name__})")
    return image


def inspect(source: Path | bytes) -> ImageInfo:
    """Size, mode and format; raises BadImage when the file cannot be fully decoded."""
    image = _open(source)
    return ImageInfo(width=image.width, height=image.height, mode=image.mode, format=image.format)


def open_rgb(source: Path | bytes) -> Image.Image:
    """The first frame, upright, as RGB (a transparent background becomes white)."""
    image = _open(source)
    if getattr(image, "n_frames", 1) > 1:
        image.seek(0)
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    if image.mode.startswith("I"):           # 16 / 32-bit grey: scale to 8 bit
        image = image.convert("I").point(lambda v: v * (1 / 256)).convert("L")
    return image.convert("RGB")


def thumbnail(source: Path | bytes, size: int = 256) -> bytes:
    """A re-encoded JPEG; the original file itself is never served."""
    image = open_rgb(source)
    image.thumbnail((min(size, THUMBNAIL_MAX), min(size, THUMBNAIL_MAX)))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=85)
    return out.getvalue()
