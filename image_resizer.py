# Revision 1.5
"""Image Resizer: save a smaller or larger copy of an image next to the original."""

import io
import sys
from importlib.util import find_spec
from pathlib import Path

from PIL import Image, ImageOps
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QRadioButton, QVBoxLayout,
    QWidget,
)

SIZES = (1600, 1280, 1024, 800, 640, 480, 320, 160)  # longer side, in pixels
FACTORS = (2, 3, 4)  # upscaling
MAX_SIDE = 16383  # largest side WebP can store; used as the limit for all
FORMATS = {"JPEG", "PNG", "WEBP", "TIFF", "BMP", "GIF"}
# (label, format); None keeps the original format.
CONVERSIONS = (("None", None), ("PNG", "PNG"), ("WebP", "WEBP"),
               ("JPEG", "JPEG"))
EXTENSIONS = {"PNG": ".png", "WEBP": ".webp", "JPEG": ".jpg"}

# The model for the "Sharp" option. It is not downloaded by this program.
MODEL_PATH = (Path.home() / ".local/share/image-resizer/models"
              / "RealESRGAN_x4plus.pth")
TILE = 512     # the image goes through the graphics card in squares this big
OVERLAP = 32   # extra border around each square, so that no seams show


def load_image(path):
    """Return (upright image, format name)."""
    with Image.open(path) as source:
        # Many phone photos report MPO: a JPEG with extra frames.
        fmt = "JPEG" if source.format == "MPO" else source.format
        if fmt not in FORMATS:
            raise ValueError(f"Unsupported format: {fmt}")
        image = ImageOps.exif_transpose(source)
        image.load()
    # Palette, 1-bit and colour-key images do not resample well as they are.
    if image.mode in ("P", "PA", "1") or "transparency" in image.info:
        image = image.convert("RGBA" if image.has_transparency_data else "RGB")
    return image, fmt


def to_8_bit(image):
    """Scale 16-bit grey to 8-bit; a plain convert() would clip it."""
    return image.convert("I").point(lambda v: v * (1 / 256)).convert("L")


def adapt(image, fmt):
    """Return the image in a colour mode that the new format can store."""
    if image.mode.startswith("I;16") and fmt != "PNG":
        image = to_8_bit(image)
    if fmt == "JPEG":
        if image.has_transparency_data:
            # JPEG has no transparency: put the image on a white background.
            rgba = image.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            return Image.alpha_composite(white, rgba).convert("RGB")
        if image.mode not in ("L", "RGB", "CMYK"):
            return image.convert("RGB")
    elif image.mode == "CMYK":
        return image.convert("RGB")
    return image


def sharp_unavailable():
    """Return why the Sharp option cannot be used, or None if it can."""
    missing = [name for name in ("torch", "torchvision", "spandrel", "numpy")
               if find_spec(name) is None]
    if missing:
        return f"not installed: {', '.join(missing)}"
    if not MODEL_PATH.is_file():
        return f"model file missing: {MODEL_PATH}"
    return None


class Cancelled(Exception):
    pass


class Upscaler:
    """Enlarge with the model file, keeping the last result for reuse."""

    def __init__(self):
        self.model = None
        self.source = None
        self.result = None

    def load(self):
        import torch
        from spandrel import ImageModelDescriptor, ModelLoader

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot use the NVIDIA card")
        model = ModelLoader().load_from_file(MODEL_PATH)
        if not isinstance(model, ImageModelDescriptor):
            raise RuntimeError("This model file is not an image upscaler")
        model.cuda().eval()
        if model.supports_half:
            model.half()  # uses about half the graphics memory
        self.model = model

    def __call__(self, image, progress):
        """Return the image enlarged by the model's own factor."""
        if image is self.source:
            return self.result
        if image.mode == "CMYK":
            raise ValueError("Sharp cannot handle CMYK; use Faithful")
        if self.model is None:
            progress("Loading the model…")
            self.load()

        import torch

        mode = image.mode
        if mode.startswith("I;16") or mode in ("I", "F"):
            source = to_8_bit(image)  # the result is 8-bit
            mode = "L"
        else:
            source = image
        rgb = source.convert("RGB")

        tile = TILE
        while True:
            try:
                large = self.run_tiles(rgb, tile, progress)
                break
            except torch.cuda.OutOfMemoryError:
                if tile <= 128:
                    raise RuntimeError(
                        "Not enough free graphics memory; close other programs"
                    ) from None
                tile //= 2
                torch.cuda.empty_cache()

        # The model only sees colour: enlarge transparency with Lanczos.
        if mode == "L":
            large = large.convert("L")
        if source.has_transparency_data:
            alpha = source.convert("RGBA").getchannel("A")
            large.putalpha(alpha.resize(large.size, Image.Resampling.LANCZOS))

        self.source, self.result = image, large
        return large

    def run_tiles(self, rgb, tile, progress):
        import numpy
        import torch

        pixels = numpy.array(rgb)
        height, width = pixels.shape[:2]
        scale = self.model.scale
        output = numpy.empty((height * scale, width * scale, 3), numpy.uint8)
        corners = [(x, y) for y in range(0, height, tile)
                   for x in range(0, width, tile)]

        for number, (x, y) in enumerate(corners, 1):
            progress(f"Upscaling: part {number} of {len(corners)}")
            left, top = max(x - OVERLAP, 0), max(y - OVERLAP, 0)
            right = min(x + tile + OVERLAP, width)
            bottom = min(y + tile + OVERLAP, height)
            patch = torch.from_numpy(pixels[top:bottom, left:right].copy())
            patch = patch.permute(2, 0, 1).unsqueeze(0).cuda()
            patch = patch.to(self.model.dtype) / 255
            with torch.inference_mode():
                result = self.model(patch)
            result = result[0].float().clamp(0, 1) * 255
            result = result.round().byte().permute(1, 2, 0).cpu().numpy()

            # Keep the middle of the square and drop the overlap.
            part_width = (min(x + tile, width) - x) * scale
            part_height = (min(y + tile, height) - y) * scale
            from_x, from_y = (x - left) * scale, (y - top) * scale
            output[y * scale:y * scale + part_height,
                   x * scale:x * scale + part_width] = result[
                       from_y:from_y + part_height,
                       from_x:from_x + part_width]

        return Image.fromarray(output)


def encode(image, source_format, target_format, long_side,
           upscaler=None, progress=lambda text: None):
    """Return ((width, height), file bytes) for a resized copy.

    Without an upscaler, every size is made with Lanczos.
    """
    scale = long_side / max(image.size)
    size = tuple(max(1, round(side * scale)) for side in image.size)
    enlarged = image
    if upscaler and scale > 1:
        enlarged = upscaler(image, progress)
    progress("Saving a preview of the file…")
    resized = enlarged.resize(size, Image.Resampling.LANCZOS)

    fmt = target_format or source_format
    profile = image.info.get("icc_profile")
    if fmt != source_format:
        resized = adapt(resized, fmt)
        # A CMYK or grey profile is wrong once the pixels are RGB.
        if image.mode == "CMYK" and resized.mode != "CMYK":
            profile = None
        if image.mode in ("L", "I;16") and fmt == "WEBP":
            profile = None

    options = {
        "JPEG": {"quality": 85 if scale <= 1 else 95, "optimize": True},
        "PNG": {"optimize": True},
        "WEBP": {"quality": 85 if scale <= 1 else 95},
        "TIFF": {"compression": "tiff_deflate"},
    }.get(fmt, {})
    options["icc_profile"] = profile

    buffer = io.BytesIO()
    resized.save(buffer, fmt, **options)
    return size, buffer.getvalue()


def save_copy(original, data, suffix, tag="_S"):
    """Write data as name_S.ext (then _S_2, _S_3...) without overwriting."""
    number = 1
    while True:
        tail = tag if number == 1 else f"{tag}_{number}"
        target = original.with_name(f"{original.stem}{tail}{suffix}")
        try:
            file = target.open("xb")
        except FileExistsError:
            number += 1
            continue
        try:
            with file:
                file.write(data)
        except OSError:
            target.unlink(missing_ok=True)
            raise
        return target


def readable(byte_count):
    if byte_count < 1_000_000:
        return f"{byte_count / 1000:.0f} KB"
    return f"{byte_count / 1_000_000:.2f} MB"


class Worker(QThread):
    """Resize in the background, so that the window stays responsive."""

    progress = Signal(str)
    done = Signal(object, object)  # (size, data) or None, then error or None

    def __init__(self, parent, *arguments):
        super().__init__(parent)
        self.arguments = arguments

    def report(self, text):
        if self.isInterruptionRequested():
            raise Cancelled
        self.progress.emit(text)

    def run(self):
        try:
            result = encode(*self.arguments, progress=self.report)
        except Exception as error:
            self.done.emit(None, error)
        else:
            self.done.emit(result, None)


class Window(QWidget):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.image, self.format = load_image(path)
        self.data = None
        self.long_side = None
        self.target_format = None
        self.sharp = False
        self.upscaler = Upscaler()
        self.worker = None
        self.closing = False
        self.setWindowTitle(f"Image Resizer: {path.name}")

        layout = QVBoxLayout(self)

        preview = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        thumbnail = self.image.convert("RGBA")
        thumbnail.thumbnail((480, 360))
        pixels = QImage(
            thumbnail.tobytes(), thumbnail.width, thumbnail.height,
            thumbnail.width * 4, QImage.Format.Format_RGBA8888,
        )
        preview.setPixmap(QPixmap.fromImage(pixels))
        layout.addWidget(preview)

        width, height = self.image.size
        layout.addWidget(QLabel(
            f"Original: {width} × {height}, {readable(path.stat().st_size)}",
            alignment=Qt.AlignmentFlag.AlignCenter,
        ))

        # Everything that must be locked while a resize is running.
        self.controls = QWidget()
        controls = QVBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.controls)
        self.group = QButtonGroup(self)

        smaller_box = QGroupBox("Smaller")
        grid = QGridLayout(smaller_box)
        for index, long_side in enumerate(SIZES):
            button = self.size_button(
                f"{long_side} px", long_side,
                long_side <= max(self.image.size),
            )
            grid.addWidget(button, index // 4, index % 4)
        controls.addWidget(smaller_box)

        larger_box = QGroupBox("Larger")
        larger = QVBoxLayout(larger_box)
        row = QHBoxLayout()
        for factor in FACTORS:
            long_side = max(self.image.size) * factor
            row.addWidget(self.size_button(
                f"{factor}×", long_side, long_side <= MAX_SIDE,
            ))
        larger.addLayout(row)
        methods = QHBoxLayout()
        faithful = QRadioButton("Faithful (Lanczos)")
        faithful.setChecked(True)
        faithful.clicked.connect(lambda: self.use_sharp(False))
        methods.addWidget(faithful)
        sharp = QRadioButton("Sharp (AI model)")
        sharp.clicked.connect(lambda: self.use_sharp(True))
        methods.addWidget(sharp)
        larger.addLayout(methods)
        reason = sharp_unavailable()
        if reason:
            sharp.setEnabled(False)
            note = QLabel(f"Sharp is off, {reason}")
            note.setWordWrap(True)
            larger.addWidget(note)
        controls.addWidget(larger_box)

        convert_box = QGroupBox("Convert to")
        row = QHBoxLayout(convert_box)
        for label, target_format in CONVERSIONS:
            option = QRadioButton(label)
            option.setChecked(target_format is None)
            option.clicked.connect(
                lambda _, f=target_format: self.convert_to(f)
            )
            row.addWidget(option)
        controls.addWidget(convert_box)

        self.info = QLabel(
            "Choose a size", alignment=Qt.AlignmentFlag.AlignCenter
        )
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        self.save_button = QPushButton("Save")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save)
        layout.addWidget(self.save_button)

    def size_button(self, label, long_side, enabled):
        button = QPushButton(label)
        button.setCheckable(True)
        button.setEnabled(enabled)
        button.clicked.connect(lambda: self.choose(long_side))
        self.group.addButton(button)
        return button

    def choose(self, long_side):
        self.long_side = long_side
        self.update_preview()

    def convert_to(self, target_format):
        self.target_format = target_format
        if self.long_side:
            self.update_preview()

    def use_sharp(self, sharp):
        self.sharp = sharp
        if self.long_side and self.long_side > max(self.image.size):
            self.update_preview()

    def update_preview(self):
        self.data = None
        self.save_button.setEnabled(False)
        self.controls.setEnabled(False)
        self.info.setText("Working…")
        self.worker = Worker(
            self, self.image, self.format, self.target_format, self.long_side,
            self.upscaler if self.sharp else None,
        )
        self.worker.progress.connect(self.info.setText)
        self.worker.done.connect(self.preview_ready)
        self.worker.start()

    def preview_ready(self, result, error):
        self.worker.wait()
        self.worker.deleteLater()
        self.worker = None
        if self.closing:
            self.close()
            return
        self.controls.setEnabled(True)
        if error:
            self.info.setText(f"Could not resize: {error}")
            return
        (width, height), self.data = result
        self.info.setText(f"{width} × {height}, {readable(len(self.data))}")
        self.save_button.setEnabled(True)

    def closeEvent(self, event):
        if self.worker:
            # Stop after the current part, then close.
            self.closing = True
            self.worker.requestInterruption()
            self.info.setText("Stopping…")
            event.ignore()
        else:
            event.accept()

    def save(self):
        suffix = self.path.suffix
        if self.target_format not in (None, self.format):
            suffix = EXTENSIONS[self.target_format]
        tag = "_L" if self.long_side > max(self.image.size) else "_S"
        try:
            save_copy(self.path, self.data, suffix, tag)
        except OSError as error:
            QMessageBox.critical(self, "Image Resizer", f"Not saved: {error}")
            return
        self.close()


def main():
    app = QApplication(sys.argv)
    # Lets the desktop match the window to its menu entry and icon.
    app.setDesktopFileName("image-resizer")
    app.setWindowIcon(QIcon.fromTheme("imageresizer"))
    arguments = app.arguments()[1:]
    if arguments:
        name = arguments[0]
    else:
        name, _ = QFileDialog.getOpenFileName(
            None, "Open image", str(Path.home()),
            "Images (*.jpg *.jpeg *.png *.webp *.tif *.tiff *.bmp *.gif)",
        )
    if not name:
        return 0
    try:
        window = Window(Path(name).resolve())
    except Exception as error:
        QMessageBox.critical(None, "Image Resizer", f"Cannot open: {error}")
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
