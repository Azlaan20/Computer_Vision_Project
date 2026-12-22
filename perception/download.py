"""Download the pinned models once: python -m perception.download"""

from .inference import MODELS, ModelError, download, model_path


def main() -> None:
    for name in MODELS:
        try:
            model_path(name)
        except ModelError:
            download(name)
        print(f"{name}: ok")


if __name__ == "__main__":
    main()
