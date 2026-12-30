# Revision 1.6
"""Image Resizer: save a smaller or larger copy of an image next to the original."""

import io
import sys
from importlib.util import find_spec
from pathlib import Path

from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QFileDialog, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QRadioButton, QSizePolicy, QVBoxLayout, QWidget,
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
# PNG files above this many pixels are compressed less, to save time.
BIG_PNG = 4_000_000
OPEN_FILTER = "Images (*.jpg *.jpeg *.png *.webp *.tif *.tiff *.bmp *.gif)"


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
        "PNG": ({"optimize": True} if size[0] * size[1] <= BIG_PNG
                else {"compress_level": 4}),
        "WEBP": {"quality": 85 if scale <= 1 else 95},
        "TIFF": {"compression": "tiff_deflate"},
    }.get(fmt, {})
    options["icc_profile"] = profile

    buffer = io.BytesIO()
    resized.save(buffer, fmt, **options)
    return size, buffer.getvalue()


def save_copy(original, data, suffix, tag="_S", folder=None):
    """Write data as name_S.ext (then _S_2, _S_3...) without overwriting.

    The copy goes into folder, or next to the original if there is none.
    """
    folder = folder or original.parent
    number = 1
    while True:
        tail = tag if number == 1 else f"{tag}_{number}"
        target = folder / f"{original.stem}{tail}{suffix}"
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


def to_qimage(image):
    """Return a copy of a Pillow image that Qt can draw."""
    if image.mode.startswith("I;16") or image.mode in ("I", "F"):
        image = to_8_bit(image)
    rgba = image.convert("RGBA")
    return QImage(
        rgba.tobytes(), rgba.width, rgba.height, rgba.width * 4,
        QImage.Format.Format_RGBA8888,
    ).copy()


def decode(data):
    """Open the bytes of a copy made here, however many pixels it has."""
    limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None  # the limit guards against unknown files
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return image
    finally:
        Image.MAX_IMAGE_PIXELS = limit


class Worker(QThread):
    """Resize in the background, so that the window stays responsive."""

    progress = Signal(str)
    done = Signal(object, object)  # result or None, then error or None

    def __init__(self, parent, image, source_format, target_format,
                 long_side, upscaler):
        super().__init__(parent)
        self.arguments = (image, source_format, target_format, long_side,
                          upscaler)

    def report(self, text):
        if self.isInterruptionRequested():
            raise Cancelled
        self.progress.emit(text)

    def run(self):
        try:
            image = self.arguments[0]
            size, data = encode(*self.arguments, progress=self.report)
            self.report("Preparing the comparison…")
            # Show the file as it will be saved, including JPEG losses.
            after = to_qimage(decode(data))
            faithful = to_qimage(
                image.resize(size, Image.Resampling.LANCZOS))
            self.report("Done")
        except Exception as error:
            self.done.emit(None, error)
        else:
            self.done.emit((size, data, after, faithful), None)


class View:
    """Zoom and position, shared by the two pictures."""

    def __init__(self):
        self.panels = []
        self.reference = (1, 1)  # pixel size that "100%" refers to
        self.fit()

    def fit(self):
        self.zoom = None  # screen pixels per reference pixel; None fits
        self.center = QPointF(0.5, 0.5)  # as a fraction of the picture
        self.redraw()

    def scale(self, panel):
        """Return widget units per reference pixel."""
        if self.zoom is None:
            width, height = self.reference
            return min(panel.width() / width, panel.height() / height)
        return self.zoom / panel.devicePixelRatioF()

    def target(self, panel):
        """Return where the whole picture lies, in widget coordinates."""
        scale = self.scale(panel)
        width, height = (side * scale for side in self.reference)
        return QRectF(
            panel.width() / 2 - self.center.x() * width,
            panel.height() / 2 - self.center.y() * height,
            width, height,
        )

    def zoom_by(self, factor, panel, anchor=None):
        """Zoom, keeping the point under anchor where it is."""
        anchor = anchor or QPointF(panel.width() / 2, panel.height() / 2)
        before = self.target(panel)
        x = (anchor.x() - before.x()) / before.width()
        y = (anchor.y() - before.y()) / before.height()
        current = self.scale(panel) * panel.devicePixelRatioF()
        self.zoom = min(max(current * factor, 0.02), 32)
        after = self.target(panel)
        self.center = QPointF(
            self.center.x() + (after.x() + x * after.width()
                               - anchor.x()) / after.width(),
            self.center.y() + (after.y() + y * after.height()
                               - anchor.y()) / after.height(),
        )
        self.limit()

    def move(self, delta, panel):
        target = self.target(panel)
        self.center -= QPointF(delta.x() / target.width(),
                               delta.y() / target.height())
        self.limit()

    def limit(self):
        self.center = QPointF(min(max(self.center.x(), 0), 1),
                              min(max(self.center.y(), 0), 1))
        self.redraw()

    def redraw(self):
        for panel in self.panels:
            panel.update()


class Panel(QWidget):
    """One of the two pictures."""

    def __init__(self, view, placeholder):
        super().__init__()
        self.view = view
        view.panels.append(self)
        self.placeholder = placeholder
        self.image = None
        self.small = None  # smoothly reduced copy, to avoid jagged edges
        self.drag = None
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def show_image(self, image):
        self.image = image
        self.small = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(45, 45, 45))
        if self.image is None:
            painter.setPen(QColor(170, 170, 170))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             self.placeholder)
            return
        target = self.view.target(self)
        image = self.image
        wanted = target.size() * self.devicePixelRatioF()
        if wanted.width() < image.width():
            size = wanted.toSize()
            if self.small is None or self.small.size() != size:
                self.small = image.scaled(
                    size, Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation)
            image = self.small
        # Enlarged pixels are left square, to show what is really there.
        visible = target.intersected(QRectF(self.rect()))
        x_ratio = image.width() / target.width()
        y_ratio = image.height() / target.height()
        source = QRectF(
            (visible.x() - target.x()) * x_ratio,
            (visible.y() - target.y()) * y_ratio,
            visible.width() * x_ratio, visible.height() * y_ratio,
        )
        painter.drawImage(visible, image, source)

    def wheelEvent(self, event):
        if self.image is not None and event.angleDelta().y():
            self.view.zoom_by(1.25 ** (event.angleDelta().y() / 120),
                              self, event.position())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.view.move(event.position() - self.drag, self)
            self.drag = event.position()

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)


class Window(QWidget):
    def __init__(self, path):
        super().__init__()
        self.upscaler = Upscaler()
        self.worker = None
        self.closing = False
        self.folder = None  # chosen destination; None follows the original
        self.view = View()
        self.setAcceptDrops(True)

        layout = QVBoxLayout(self)

        # Open and zoom.
        bar = QHBoxLayout()
        self.open_button = QPushButton("Open…")
        self.open_button.clicked.connect(self.ask_for_image)
        bar.addWidget(self.open_button)
        bar.addStretch()
        for label, action in (
            ("Fit", self.view.fit),
            ("100%", self.actual_size),
            ("−", lambda: self.view.zoom_by(0.8, self.after)),
            ("+", lambda: self.view.zoom_by(1.25, self.after)),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda _, a=action: a())
            bar.addWidget(button)
        layout.addLayout(bar)

        # The two pictures.
        pictures = QGridLayout()
        self.left_choice = QComboBox()
        self.left_choice.addItems(["Original", "Faithful (Lanczos)"])
        self.left_choice.currentIndexChanged.connect(self.show_left)
        pictures.addWidget(self.left_choice, 0, 0,
                           Qt.AlignmentFlag.AlignHCenter)
        pictures.addWidget(QLabel("Result"), 0, 1,
                           Qt.AlignmentFlag.AlignHCenter)
        self.before = Panel(self.view, "No image")
        self.after = Panel(self.view, "Choose a size to see the result")
        pictures.addWidget(self.before, 1, 0)
        pictures.addWidget(self.after, 1, 1)
        pictures.setColumnStretch(0, 1)
        pictures.setColumnStretch(1, 1)
        layout.addLayout(pictures, stretch=1)

        self.original_label = QLabel()
        self.info = QLabel()
        self.info.setWordWrap(True)
        status = QHBoxLayout()
        status.addWidget(self.original_label, 1)
        status.addWidget(self.info, 1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        status.addWidget(self.cancel_button)
        layout.addLayout(status)

        # Everything that must be locked while a resize is running.
        self.controls = QWidget()
        controls = QHBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.controls)
        self.group = QButtonGroup(self)

        smaller_box = QGroupBox("Smaller")
        grid = QGridLayout(smaller_box)
        self.smaller_buttons = []
        for index, long_side in enumerate(SIZES):
            button = self.size_button(f"{long_side} px", long_side, None)
            self.smaller_buttons.append((button, long_side))
            grid.addWidget(button, index // 4, index % 4)
        controls.addWidget(smaller_box)

        larger_box = QGroupBox("Larger")
        larger = QVBoxLayout(larger_box)
        row = QHBoxLayout()
        self.larger_buttons = []
        for factor in FACTORS:
            button = self.size_button(f"{factor}×", None, factor)
            self.larger_buttons.append((button, factor))
            row.addWidget(button)
        larger.addLayout(row)
        methods = QHBoxLayout()
        self.faithful = QRadioButton("Faithful (Lanczos)")
        self.faithful.setChecked(True)
        self.faithful.clicked.connect(lambda: self.use_sharp(False))
        methods.addWidget(self.faithful)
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
        self.conversions = []
        for label, target_format in CONVERSIONS:
            option = QRadioButton(label)
            option.clicked.connect(
                lambda _, f=target_format: self.convert_to(f)
            )
            self.conversions.append(option)
            row.addWidget(option)
        controls.addWidget(convert_box)

        # Destination and Save.
        destination = QHBoxLayout()
        destination.addWidget(QLabel("Save to:"))
        self.folder_line = QLineEdit(readOnly=True)
        destination.addWidget(self.folder_line, 1)
        self.folder_note = QLabel("Not the original's folder")
        self.folder_note.setStyleSheet("color: #d97706; font-weight: bold")
        destination.addWidget(self.folder_note)
        self.browse_button = QPushButton("Browse…")
        self.browse_button.clicked.connect(self.browse)
        destination.addWidget(self.browse_button)
        self.same_button = QPushButton("Same as original")
        self.same_button.clicked.connect(lambda: self.set_folder(None))
        destination.addWidget(self.same_button)
        self.save_button = QPushButton("Save")
        self.save_button.clicked.connect(self.save)
        destination.addWidget(self.save_button)
        layout.addLayout(destination)

        self.open_image(path)

    def size_button(self, label, long_side, factor):
        button = QPushButton(label)
        button.setCheckable(True)
        button.clicked.connect(lambda: self.choose(
            long_side or max(self.image.size) * factor))
        self.group.addButton(button)
        return button

    def ask_for_image(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "Open image", str(self.path.parent), OPEN_FILTER)
        if not name:
            return  # keep the current image
        self.try_open(Path(name))

    def try_open(self, path):
        try:
            self.open_image(path.resolve())
        except Exception as error:
            QMessageBox.critical(self, "Image Resizer",
                                 f"Cannot open: {error}")

    def open_image(self, path):
        """Start over with another image; the destination stays."""
        image, fmt = load_image(path)
        picture = to_qimage(image)
        size_on_disk = path.stat().st_size
        self.path, self.image, self.format = path, image, fmt
        self.original = picture
        self.upscaler.source = self.upscaler.result = None
        self.long_side = None
        self.target_format = None
        self.sharp = False

        longest = max(image.size)
        self.group.setExclusive(False)
        for button in self.group.buttons():
            button.setChecked(False)
        self.group.setExclusive(True)
        for button, long_side in self.smaller_buttons:
            button.setEnabled(long_side <= longest)
        for button, factor in self.larger_buttons:
            button.setEnabled(longest * factor <= MAX_SIDE)
        self.faithful.setChecked(True)
        self.conversions[0].setChecked(True)

        self.setWindowTitle(f"Image Resizer: {path.name}")
        self.original_label.setText(
            f"Original: {image.width} × {image.height}, "
            f"{readable(size_on_disk)}")
        self.info.setText("Choose a size")
        self.clear_result()
        self.view.fit()
        self.set_folder(self.folder)

    def clear_result(self):
        self.data = None
        self.faithful_picture = None
        self.save_button.setEnabled(False)
        self.left_choice.setCurrentIndex(0)
        self.left_choice.setEnabled(False)
        self.view.reference = self.image.size
        self.before.show_image(self.original)
        self.after.show_image(None)

    def show_left(self, index):
        picture = self.faithful_picture if index else self.original
        if picture is not None:
            self.before.show_image(picture)

    def actual_size(self):
        self.view.zoom = 1
        self.view.redraw()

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

    def busy(self, busy):
        for widget in (self.controls, self.open_button, self.browse_button,
                       self.same_button):
            widget.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        if not busy:
            self.same_button.setEnabled(self.folder is not None)

    def update_preview(self):
        self.data = None
        self.save_button.setEnabled(False)
        self.busy(True)
        self.info.setText("Working…")
        self.worker = Worker(
            self, self.image, self.format, self.target_format, self.long_side,
            self.upscaler if self.sharp else None,
        )
        self.worker.progress.connect(self.info.setText)
        self.worker.done.connect(self.preview_ready)
        self.worker.start()

    def cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.info.setText("Stopping…")

    def preview_ready(self, result, error):
        self.worker.wait()
        self.worker.deleteLater()
        self.worker = None
        if self.closing:
            self.close()
            return
        self.busy(False)
        if error:
            self.clear_result()
            self.group.setExclusive(False)
            for button in self.group.buttons():
                button.setChecked(False)
            self.group.setExclusive(True)
            self.long_side = None
            self.info.setText(
                "Cancelled" if isinstance(error, Cancelled)
                else f"Could not resize: {error}")
            return
        (width, height), self.data, after, self.faithful_picture = result
        self.view.reference = (width, height)
        self.left_choice.setEnabled(True)
        self.show_left(self.left_choice.currentIndex())
        self.after.show_image(after)
        self.info.setText(
            f"Result: {width} × {height}, {readable(len(self.data))}")
        self.save_button.setEnabled(True)

    def browse(self):
        name = QFileDialog.getExistingDirectory(
            self, "Destination folder",
            str(self.folder or self.path.parent))
        if name:
            self.set_folder(Path(name))

    def set_folder(self, folder):
        """Use folder until the app is closed; None follows the original."""
        if folder is not None and not folder.is_dir():
            self.info.setText(
                f"{folder} is not available: saving next to the original")
            folder = None
        self.folder = folder
        self.folder_line.setText(str(folder or self.path.parent))
        self.folder_note.setVisible(
            folder is not None and folder.resolve() != self.path.parent)
        self.same_button.setEnabled(folder is not None)
        self.save_button.setEnabled(self.data is not None)

    def save(self):
        if self.folder is not None and not self.folder.is_dir():
            # For example, a drive that was unplugged. Let the user look
            # at the new destination before pressing Save again.
            self.set_folder(self.folder)
            return
        suffix = self.path.suffix
        if self.target_format not in (None, self.format):
            suffix = EXTENSIONS[self.target_format]
        tag = "_L" if self.long_side > max(self.image.size) else "_S"
        try:
            target = save_copy(self.path, self.data, suffix, tag, self.folder)
        except OSError as error:
            QMessageBox.critical(self, "Image Resizer", f"Not saved: {error}")
            return
        self.save_button.setEnabled(False)  # until something changes
        self.info.setText(f"Saved as {target.name}")

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if not self.worker and urls and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.try_open(Path(event.mimeData().urls()[0].toLocalFile()))

    def closeEvent(self, event):
        if self.worker:
            # Stop after the current part, then close.
            self.closing = True
            self.cancel()
            event.ignore()
        else:
            event.accept()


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
            None, "Open image", str(Path.home()), OPEN_FILTER)
    if not name:
        return 0
    try:
        window = Window(Path(name).resolve())
    except Exception as error:
        QMessageBox.critical(None, "Image Resizer", f"Cannot open: {error}")
        return 1
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
