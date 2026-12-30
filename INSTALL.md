# Installing Image Resizer on Linux

These steps install Image Resizer for your own user, add it to the application launcher, and offer it under **Open With** when you right-click an image.

The app was first installed and used on **Fedora 45 (KDE Plasma)**. The commands for Ubuntu, Debian and Arch have not been tried on those systems yet.

Run everything in a terminal, as your normal user (only step 1 uses `sudo`).

## Prerequisites

**For the app**

- A Linux desktop (Fedora, Ubuntu, Debian or Arch for the commands below).
- Python 3.11 to 3.15.
- git, curl and an internet connection for the installation.
- `sudo` rights, to install the system packages.

**Also for Sharp (optional)**

- An NVIDIA graphics card with its driver already installed: `nvidia-smi` should list the card. It has been tested on an RTX 4060 Ti (8 GB) with driver 580; for an older driver or card, pick a suitable PyTorch build at [pytorch.org](https://pytorch.org/get-started/locally/).
- About 6 GB of free disk space, plus room for the download. It can be on another drive, formatted as ext4, btrfs or NTFS (not FAT or exFAT).

## 1. System packages

**Fedora**

```bash
sudo dnf install python3 git curl desktop-file-utils
```

**Ubuntu (24.04 or later) and Debian (12 or later)**

```bash
sudo apt update
sudo apt install python3 python3-venv git curl libxcb-cursor0 desktop-file-utils
```

**Arch Linux**

```bash
sudo pacman -S --needed python git curl xcb-util-cursor desktop-file-utils
```

The remaining steps are the same on every distribution.

## 2. The app

The app stays in this folder, so choose a place where you will keep it. If you move it later, do step 3 again.

```bash
mkdir -p ~/Applications
git clone https://github.com/studioartegallery-cmd/Image-Resizer.git ~/Applications/Image-Resizer
cd ~/Applications/Image-Resizer
python3 -m venv .venv
.venv/bin/pip install pillow PySide6
```

## 3. Launcher and "Open With"

Run this from the app's folder. It creates a start command, the icon and the menu entry.

```bash
APP="$PWD"
mkdir -p ~/.local/bin ~/.local/share/applications ~/.local/share/icons/hicolor/256x256/apps

cat > ~/.local/bin/image-resizer <<EOF
#!/bin/sh
# Use the environment with the AI libraries if it is there.
python="\$HOME/.local/share/image-resizer/venv/bin/python"
[ -x "\$python" ] || python="$APP/.venv/bin/python"
exec "\$python" "$APP/image_resizer.py" "\$@"
EOF
chmod +x ~/.local/bin/image-resizer

.venv/bin/python -c 'import sys; from PIL import Image; Image.open("Image Resizer Icon.png").resize((256, 256), Image.Resampling.LANCZOS).save(sys.argv[1])' \
    ~/.local/share/icons/hicolor/256x256/apps/imageresizer.png

cat > ~/.local/share/applications/image-resizer.desktop <<EOF
[Desktop Entry]
Type=Application
Name=Image Resizer
Comment=Make a smaller or larger copy of an image
Exec="$HOME/.local/bin/image-resizer" %f
Icon=imageresizer
Terminal=false
Categories=Graphics;
MimeType=image/jpeg;image/png;image/webp;image/tiff;image/bmp;image/gif;
EOF
update-desktop-database ~/.local/share/applications
```

**Image Resizer** is now in your application launcher, under Graphics. In the file manager, right-click an image and choose **Open With**. This does not change which program opens images when you double-click them.

If it does not appear straight away, log out and back in.

## 4. Sharp, the AI upscaling (optional)

Check the prerequisites for Sharp first. The libraries and the model can live on your main drive or another one. Choose **one** of these two lines:

```bash
# A: on your main drive
DATA="$HOME/.local/share/image-resizer"

# B: on another drive (change the path to yours)
DATA="/mnt/your-drive/image-resizer"
```

Then, in the same terminal:

```bash
mkdir -p "$DATA/models" "$DATA/tmp"
python3 -m venv "$DATA/venv"
TMPDIR="$DATA/tmp" "$DATA/venv/bin/pip" install --no-cache-dir pillow PySide6 numpy torch torchvision spandrel safetensors
curl -L -o "$DATA/models/RealESRGAN_x4plus.pth" https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
rm -rf "$DATA/tmp"
```

**Only if you chose B**, link the folder to the place where the app looks for the model. There must be no `image-resizer` folder there already; if there is one, move it away first.

```bash
mkdir -p ~/.local/share
ln -sn "$DATA" ~/.local/share/image-resizer
```

The menu entry from step 3 now starts the app with Sharp. If the other drive is not mounted, the app starts without it.

## Updating

```bash
cd ~/Applications/Image-Resizer && git pull
```

## Removing

```bash
rm ~/.local/bin/image-resizer ~/.local/share/applications/image-resizer.desktop ~/.local/share/icons/hicolor/256x256/apps/imageresizer.png
rm -rf ~/Applications/Image-Resizer
```

If you installed Sharp, also delete the `image-resizer` folder you chose in step 4, and `~/.local/share/image-resizer` if it is a link to it.
