# Image Resizer

A small desktop app that saves a smaller or larger copy of an image next to the original. The original file is never changed.

## Scope

Image Resizer is for quick, one-image-at-a-time resizing on your own computer: pick an image, pick a size, save. Images are processed locally and are not uploaded anywhere.

It is not an image editor, and it does not process folders or batches.

## Features

- **Smaller:** longer side of 1600, 1280, 1024, 800, 640, 480, 320 or 160 pixels.
- **Larger:** 2×, 3× or 4×, up to 16383 pixels on the longer side.
  - **Faithful (Lanczos):** standard resampling. It adds no invented detail.
  - **Sharp (AI model):** uses the Real-ESRGAN x4plus model. It can look crisper, but it invents detail. *Experimental: not yet tested with the real model.*
- **Convert:** keep the original format, or save as PNG, WebP or JPEG.
- Reads JPEG, PNG, WebP, TIFF, BMP and GIF (first frame only for animations).
- Reduced copies are named `name_S`, enlarged copies `name_L`. Existing files are not overwritten.

The preview picture shows the original; the line below it shows the dimensions and file size of the copy before you save it. Photo metadata (EXIF) is not copied.

## Running it

Requires Python 3 with [Pillow](https://pypi.org/project/pillow/) and [PySide6](https://pypi.org/project/PySide6/).

```bash
python3 image_resizer.py photo.jpg
```

Without a file name, the app opens a file chooser.

## The Sharp option (optional)

It stays greyed out until all of these are present:

- An NVIDIA graphics card that PyTorch can use.
- The Python packages `torch`, `torchvision`, `spandrel` and `numpy`.
- The model file [`RealESRGAN_x4plus.pth`](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) in `~/.local/share/image-resizer/models/`. The app does not download it.

The model comes from the [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) project (BSD-3-Clause) and is loaded with [Spandrel](https://github.com/chaiNNer-org/spandrel). Sharp does not accept CMYK images, and returns 16-bit grey images as 8-bit.
