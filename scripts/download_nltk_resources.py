"""Download and verify the NLTK datasets required by the project."""
from pathlib import Path
import sys

import nltk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from text_tools import NLTK_RESOURCES, nltk_resource_available


def main():
    for package, resource_path in NLTK_RESOURCES.items():
        print(f"Checking {package}...")
        if not nltk_resource_available(resource_path):
            if not nltk.download(package):
                raise RuntimeError(f"NLTK could not download the required package: {package}")
            if not nltk_resource_available(resource_path):
                raise RuntimeError(f"NLTK package was downloaded but could not be found: {package}")
    print("All required NLTK data is ready.")


if __name__ == "__main__":
    main()
