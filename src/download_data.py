from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from zipfile import ZipFile, BadZipFile
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ARCHIVE_URL = "https://github.com/zygmuntz/goodbooks-10k/releases/download/v1.0/goodbooks-10k.zip"
RAW_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/{}"
FILES = ["ratings.csv", "books.csv", "book_tags.csv", "tags.csv", "to_read.csv"]
REQUIRED = ["ratings.csv", "books.csv"]


def download_file(url, destination):
    temporary = destination.with_name(destination.name + ".part")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(request, timeout=90) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def extract_dataset(archive_path):
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        for file_name in FILES:
            matches = [name for name in names if Path(name).name == file_name]
            if matches and not (RAW_DIR / file_name).exists():
                with archive.open(matches[0]) as source, (RAW_DIR / file_name).open("wb") as target:
                    shutil.copyfileobj(source, target)


def download_dataset():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED if not (RAW_DIR / name).exists() or (RAW_DIR / name).stat().st_size == 0]
    if not missing:
        print("فایل‌های اصلی دیتاست از قبل موجود هستند.")
        return

    archive_path = RAW_DIR / ".goodbooks-10k-download.zip"
    try:
        print("در حال دریافت دیتاست از مخزن اصلی...")
        download_file(ARCHIVE_URL, archive_path)
        extract_dataset(archive_path)
    except (URLError, HTTPError, TimeoutError, OSError, BadZipFile) as error:
        print("دریافت فایل فشرده انجام نشد؛ دریافت فایل‌ها به‌صورت جداگانه شروع می‌شود.")
        print(str(error))
    finally:
        archive_path.unlink(missing_ok=True)

    for file_name in FILES:
        destination = RAW_DIR / file_name
        if destination.exists() and destination.stat().st_size > 0:
            continue
        try:
            download_file(RAW_URL.format(file_name), destination)
        except (URLError, HTTPError, TimeoutError, OSError) as error:
            if file_name in REQUIRED:
                raise RuntimeError(f"دریافت {file_name} ناموفق بود. اتصال اینترنت را بررسی کنید.") from error

    missing = [name for name in REQUIRED if not (RAW_DIR / name).exists() or (RAW_DIR / name).stat().st_size == 0]
    if missing:
        raise RuntimeError("فایل‌های ضروری دریافت نشدند: " + ", ".join(missing))

    print("دریافت دیتاست تمام شد.")
    print("مسیر فایل‌ها:", RAW_DIR)


if __name__ == "__main__":
    download_dataset()
