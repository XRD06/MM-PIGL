"""Download and verify the single MM-PIGL model state from GitHub Releases."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

NAME = "mm-pigl.safetensors"
URL = f"https://github.com/cool6boy/MM-PIGL/releases/download/v1.0.0/{NAME}"
SHA256 = "74f522e26082a34435cecbde40d97701eca6d2c4669ef04813cc8d6497754df4"


def verify(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Checksum mismatch for {path}. Expected {SHA256}, got {digest}.")


def main():
    destination = Path("weights") / NAME
    destination.parent.mkdir(exist_ok=True)
    if not destination.exists():
        with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
            temp = Path(file.name)
        try:
            with urlopen(URL, timeout=120) as response, temp.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            verify(temp)
            temp.replace(destination)
        finally:
            temp.unlink(missing_ok=True)
    verify(destination)
    print(f"Verified {destination}")


if __name__ == "__main__":
    main()
