# Image Resizer

A small desktop app that saves a smaller or larger copy of an image, after letting you compare it with the original. The original file is never changed.

## Scope

Image Resizer is for quick, one-image-at-a-time resizing on your own computer: pick an image, pick a size, compare, save. Images are processed locally and are not uploaded anywhere.

It is not an image editor, and it does not process folders or batches.

## Features

- **Smaller:** longer side of 1600, 1280, 1024, 800, 640, 480, 320 or 160 pixels.
- **Larger:** 2×, 3× or 4×, up to 16383 pixels on the longer side.
  - **Faithful (Lanczos):** standard resampling. It adds no invented detail.
  - **Sharp (AI model):** uses the Real-ESRGAN x4plus model. It can look crisper, but it invents detail.
- **Convert:** keep the original format, or save as PNG, WebP or JPEG.
- Reads JPEG, PNG, WebP, TIFF, BMP and GIF (first frame only for animations).
- Reduced copies are named `name_S`, enlarged copies `name_L`. Existing files are not overwritten.

Photo metadata (EXIF) is not copied.

## Using it

- **Compare:** the original is on the left, the result on the right. Scroll to zoom and drag to move; both sides move together. **Fit** shows the whole picture, and **100%** shows the result pixel for pixel.
- The list above the left picture switches it between the original and a Lanczos version of the same size, to see what Sharp adds.
- **Open…**, or dropping a file on the window, starts over with another image.
- **Save** writes the copy and leaves the app open. Close the window when you are done.
- **Save to** is the original's folder unless you pick another with **Browse…**. Your choice lasts until you close the app; **Same as original** undoes it.
- **Cancel** stops a long upscale.

## Installing

These steps are for Linux. The app has been tried on Fedora 45 (KDE) only. You need Python 3.11 to 3.15 and git.

```bash
git clone https://github.com/studioartegallery-cmd/Image-Resizer.git
cd Image-Resizer
```

### Basic (without AI upscaling)

Everything except Sharp needs only [Pillow](https://pypi.org/project/pillow/) and [PySide6](https://pypi.org/project/PySide6/).

```bash
python3 -m venv .venv
.venv/bin/pip install pillow PySide6
.venv/bin/python image_resizer.py photo.jpg
```

Without a file name, the app opens a file chooser.

### With Sharp (AI upscaling)

Sharp stays greyed out until the libraries and the model file below are present; the app downloads nothing by itself. It needs an NVIDIA card that PyTorch can use. It has been tested on an RTX 4060 Ti (8 GB) with driver 580; for an older driver or card, pick a suitable PyTorch build at [pytorch.org](https://pytorch.org/get-started/locally/). Allow about 6 GB of disk space, plus the download.

The Python libraries and the model can live on another drive (formatted as ext4, btrfs or NTFS, not FAT or exFAT). Choose **one** of these two lines:

```bash
# A: on your main drive
DATA="$HOME/.local/share/image-resizer"

# B: on another drive (change the path to yours)
DATA="/mnt/your-drive/image-resizer"
```

Then, in the same terminal, from the `Image-Resizer` folder:

```bash
mkdir -p "$DATA/models" "$DATA/tmp"
python3 -m venv "$DATA/venv"
TMPDIR="$DATA/tmp" "$DATA/venv/bin/pip" install --no-cache-dir pillow PySide6 numpy torch torchvision spandrel safetensors
curl -L -o "$DATA/models/RealESRGAN_x4plus.pth" https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
rm -rf "$DATA/tmp"
```

**Only if you chose B**, link the folder to the place where the app looks for the model. The last command must not find an existing `image-resizer` folder there; if it does, move that folder away first.

```bash
mkdir -p ~/.local/share
ln -sn "$DATA" ~/.local/share/image-resizer
```

Start the app:

```bash
~/.local/share/image-resizer/venv/bin/python image_resizer.py photo.jpg
```

If you chose B, that command works only while the other drive is mounted.

The model comes from the [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) project (BSD-3-Clause) and is loaded with [Spandrel](https://github.com/chaiNNer-org/spandrel). Sharp does not accept CMYK images, and returns 16-bit grey images as 8-bit.

## Licence

[MIT](LICENSE). The libraries and the model file have their own licences.
