"""Remove only the verified project-local MiDaS file, never shared caches."""

from pipeline import checked

if __name__ == "__main__":
    checked("small.onnx").unlink()
