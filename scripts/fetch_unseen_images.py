"""Acquire the curated Wikimedia Commons evaluation suite and license manifest."""

import hashlib
import io
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maskdet.data import dhash, publish_outputs, write_json

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "CS406Lab05MaskDetection/1.0 (https://github.com/kevin1238874; educational lab)"
MANIFESTS = ROOT / "manifests"
IMAGE_DIR = ROOT / "data/external/images"
THUMB_WIDTH = 1280
MAX_RESPONSE_BYTES = 16 * 1024**2
NON_PHOTO_TITLE = re.compile(
    r"\b(?:posters?|illustrations?|infographics?|cartoons?|psa|logos?|icons?|nose goes inside the mask)\b",
    re.IGNORECASE,
)

# The second and later titles in a row are substitutes for the same scene type.
SUITE = (
    ("masked_portrait", "proper_mask", (
        "A young man with mask in Hasselblad Gallery.jpg",
        "Man and mask COVID19 pandemic.jpg",
    )),
    ("masked_medium", "proper_mask", (
        "A woman wearing a protective face mask.jpg",
        "Woman wearing mask during COVID.jpg",
    )),
    ("bare_conversation", "bare_face", (
        "Two young people demonstrating a lively conversation.jpg",
        "Men talking to each other.jpg",
    )),
    ("bare_portrait", "bare_face", ("Street portrait of a young woman with glasses, São Paulo.jpg",)),
    ("masked_street", "masked_crowd", (
        "People with protective masks during the COVID-19 pandemic in Spain 07.jpg",
        "People wearing masks in Hong Kong for Wuhan coronavirus outbreak.jpg",
    )),
    ("masked_commuters", "masked_crowd", (
        "Passengers wearing masks before boarding.jpg",
        "Face masks on public transport.jpg",
    )),
    ("mask_on_chin", "improper_mask", (
        "Jimmy Moreland (cropped).jpg",
        "Ishay Hadas.jpg",
    )),
    ("sunglasses", "occluded_or_profile", ("Woman wearing sunglasses.jpg",)),
    ("mask_without_people", "hard_negative", ("Face Mask used in Coronavirus pandemic COVID-19.jpg",)),
)
CATEGORIES = frozenset(category for _, category, _ in SUITE)


def is_open_cc(url: str) -> bool:
    parsed = urlsplit(url)
    return (parsed.scheme in ("http", "https") and parsed.hostname == "creativecommons.org"
            and re.fullmatch(r"/(?:licenses/(?:by|by-sa)/[\d.]+(?:/[\w-]+)?"
                             r"|publicdomain/(?:zero|mark)/1\.0)/?(?:deed(?:\.[\w-]+)?)?", parsed.path)
            is not None)


def verify_photo_title(title: str) -> None:
    if NON_PHOTO_TITLE.search(title.replace("_", " ").replace("-", " ")):
        raise ValueError(f"Excluded illustration or promotional graphic: {title}")


def verify_manifest(manifest: dict, root: Path) -> list[dict]:
    """Verify the source, suite coverage, hashes, and decoded RGB dimensions."""
    images = manifest["images"]
    if manifest["source"] != API or manifest["max_width"] != THUMB_WIDTH:
        raise ValueError("Unexpected Wikimedia suite source or width limit")
    if not 8 <= len(images) <= 10 or {image["category"] for image in images} != CATEGORIES:
        raise ValueError("Expected 8–10 images spanning all six external categories")
    for key in ("image_id", "title", "image_path", "sha256"):
        if len({image[key] for image in images}) != len(images):
            raise ValueError(f"Duplicate external image {key}")
    for image in images:
        image_id = image["image_id"]
        relative = Path(image["image_path"])
        if (relative.parent != Path("data/external/images") or relative.stem != image_id
                or relative.suffix != ".png"):
            raise ValueError(f"Invalid image path for {image_id}")
        if (not all(image.get(key) for key in ("title", "author", "license", "license_url", "attribution"))
                or urlsplit(image["source_url"]).hostname != "commons.wikimedia.org"
                or urlsplit(image["url"]).hostname not in {"upload.wikimedia.org", "thumb.wikimedia.org"}):
            raise ValueError(f"Incomplete Wikimedia attribution for {image_id}")
        verify_photo_title(image["title"])
        license_url = image["license_url"]
        public_domain = (image["license"].casefold() == "public domain"
                         and license_url == image["source_url"] + "#Licensing")
        if not (is_open_cc(license_url) or public_domain):
            raise ValueError(f"Unsupported Wikimedia license URL for {image_id}")
        data = (root / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != image["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {image_id}")
        with Image.open(io.BytesIO(data)) as decoded:
            decoded.load()
            if (decoded.mode != "RGB" or image["mode"] != "RGB"
                    or decoded.size != (image["width"], image["height"])
                    or not 0 < decoded.width <= THUMB_WIDTH):
                raise ValueError(f"Unexpected image mode or dimensions for {image_id}")
    return images


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    return " ".join(" ".join(parser.parts).split())


def download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        sleep(0.35)
        try:
            with urlopen(request, timeout=25) as response:
                data = response.read(MAX_RESPONSE_BYTES + 1)
            if len(data) > MAX_RESPONSE_BYTES:
                raise ValueError(f"Response exceeds {MAX_RESPONSE_BYTES} bytes")
            return data
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            retry = error.headers.get("Retry-After", "")
            sleep(min(30, int(retry)) if retry.isdigit() else 2**attempt)
        except URLError as error:
            if isinstance(error.reason, PermissionError) or attempt == 2:
                raise
            sleep(2**attempt)
    raise RuntimeError("Download retries exhausted")


def imageinfo(title: str) -> dict:
    params = {
        "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
        "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": THUMB_WIDTH, "iiextmetadatalanguage": "en",
        "iiextmetadatafilter": "Artist|Credit|Attribution|LicenseShortName|LicenseUrl|Copyrighted|License",
    }
    term = re.sub(r'[^\w\s-]', ' ', Path(title).stem).strip()
    for query in (
        {"generator": "search", "gsrnamespace": 6, "gsrlimit": 5, "gsrsearch": f'intitle:"{term}"'},
        {"titles": f"File:{title}"},
    ):
        data = json.loads(download(f"{API}?{urlencode({**params, **query})}"))
        if "error" in data:
            raise ValueError(data["error"]["info"])
        for page in data.get("query", {}).get("pages", []):
            if not page.get("imageinfo"):
                continue
            if "titles" in query or page["title"].casefold() == f"file:{title}".casefold():
                return {"title": page["title"], **page["imageinfo"][0]}
    raise ValueError(f"Commons file not found: {title}")


def license_fields(info: dict) -> dict:
    metadata = info.get("extmetadata", {})

    def field(name: str) -> str:
        return plain_text(metadata.get(name, {}).get("value", ""))

    license_name = field("LicenseShortName")
    license_url = field("LicenseUrl")
    if is_open_cc(license_url):
        license_url = urlsplit(license_url)._replace(scheme="https").geturl()
    elif license_name.casefold() == "public domain" and field("Copyrighted").casefold() == "false":
        license_url = info["descriptionurl"] + "#Licensing"
    else:
        raise ValueError(f"Commons metadata has no supported open license ({license_name or 'missing'})")
    author = field("Artist")
    if not author or not license_name:
        raise ValueError("Commons metadata has incomplete attribution")
    return {"author": author, "license": license_name, "license_url": license_url,
            "attribution": field("Attribution") or author, "credit": field("Credit")}


def decode_rgb(data: bytes, path: Path) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if image.width > THUMB_WIDTH:
            image.thumbnail((THUMB_WIDTH, image.height), Image.Resampling.LANCZOS)
        image.save(path, format="PNG")
    with Image.open(path) as saved:
        saved.load()
        if saved.mode != "RGB":
            raise ValueError("Saved image failed RGB verification")
        return saved.size


def acquire_image(staged: Path, image_id: str, category: str, title: str,
                  references: list[tuple[int, float]]) -> dict:
    verify_photo_title(title)
    info = imageinfo(title)
    verify_photo_title(info["title"])
    if info.get("mime") != "image/jpeg":
        raise ValueError("Expected a JPEG photograph")
    license_metadata = license_fields(info)
    url = info.get("thumburl") or (info["url"] if info["width"] <= THUMB_WIDTH else None)
    if not url or urlsplit(url).hostname not in {"upload.wikimedia.org", "thumb.wikimedia.org"}:
        raise ValueError("Commons did not return a suitable thumbnail")
    path = staged / f"{image_id}.png"
    width, height = decode_rgb(download(url), path)
    fingerprint, aspect = dhash(path), width / height
    if any(abs(aspect - ratio) / min(aspect, ratio) < 0.05 and (fingerprint ^ other).bit_count() <= 4
           for other, ratio in references):
        raise ValueError("Near-duplicate of a Lab 05 dataset image or an earlier external image")
    references.append((fingerprint, aspect))
    return {
        "image_id": image_id, "category": category, "title": info["title"],
        "source_url": info["descriptionurl"], "url": url, "original_url": info["url"],
        **license_metadata,
        "image_path": (IMAGE_DIR / path.name).relative_to(ROOT).as_posix(),
        "width": width, "height": height, "mode": "RGB",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "modifications": "Wikimedia thumbnail, EXIF orientation applied, encoded as RGB PNG",
    }


def main() -> None:
    splits = json.loads((MANIFESTS / "splits.json").read_text(encoding="utf-8"))
    references = [(int(record["dhash"], 16), record["width"] / record["height"])
                  for record in splits["image_metadata"].values()]
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "data") as directory:
        staged = Path(directory)
        images = []
        for image_id, category, titles in SUITE:
            for title in titles:
                try:
                    image = acquire_image(staged, image_id, category, title, references)
                except HTTPError as error:
                    if error.code != 404:
                        raise
                    print(f"{title}: {error}", flush=True)
                except (ValueError, OSError) as error:
                    if isinstance(error, URLError):
                        raise
                    print(f"{title}: {error}", flush=True)
                else:
                    images.append(image)
                    print(f"Verified {image['title']} ({image['license']}).", flush=True)
                    break
        if not 8 <= len(images) <= 10 or {image["category"] for image in images} != CATEGORIES:
            raise SystemExit("Could not assemble 8–10 verified photos covering all six categories.")
        manifest = staged / "external_images.json"
        write_json(manifest, {"source": API, "max_width": THUMB_WIDTH, "images": images})
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        paths = [(staged / Path(image["image_path"]).name, ROOT / image["image_path"]) for image in images]
        retired = "mask_below_nose.png"
        publish_outputs([*paths, (manifest, MANIFESTS / manifest.name)],
                        [(staged / retired, IMAGE_DIR / retired)])
    print(f"Saved {len(images)} photographs and manifests/external_images.json.")


if __name__ == "__main__":
    try:
        main()
    except URLError as error:
        raise SystemExit(f"Wikimedia Commons download failed: {error}") from None
