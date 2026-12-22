"""Helper script to download a monthly Lichess PGN dataset dump."""

import argparse
import logging
from pathlib import Path
import urllib.request
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Default to a recent standard month
DEFAULT_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2023-01.pgn.zst"


class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_dump(url: str, dest_path: str) -> Path:
    """Download file from url to dest_path with progress bar."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading %s to %s", url, dest)
    with DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc=dest.name) as t:
        urllib.request.urlretrieve(url, filename=dest, reporthook=t.update_to)

    logger.info("Download completed: %s", dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Lichess database dump.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Lichess dump URL")
    parser.add_argument(
        "--dest",
        default="data/raw/lichess_db_standard_rated_2023-01.pgn.zst",
        help="Destination file path",
    )
    args = parser.parse_args()
    download_dump(args.url, args.dest)
