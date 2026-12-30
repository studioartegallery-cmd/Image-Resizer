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

See [INSTALL.md](INSTALL.md) for the prerequisites and the installation steps.

## The Sharp model

The model comes from the [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) project (BSD-3-Clause) and is loaded with [Spandrel](https://github.com/chaiNNer-org/spandrel). Sharp does not accept CMYK images, and returns 16-bit grey images as 8-bit.

## Licence

[MIT](LICENSE). The libraries and the model file have their own licences.
