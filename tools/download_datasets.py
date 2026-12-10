import csv
import hashlib
import time
import cv2
import numpy as np
import requests
from pathlib import Path
from icrawler.builtin import BingImageCrawler

try:
    from ddgs import DDGS
    HAS_DDGS = True
except ImportError:
    HAS_DDGS = False

try:
    from rembg import remove as rembg_remove
    from PIL import Image
    import io
    HAS_REMBG = True
except ImportError:
    HAS_REMBG = False


VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

_NO_PEOPLE_NO_WM = (
    "-hand -hands -person -holding -bowl -plate -table -bunch -cluster -group -basket -slice -slices "
    "-shutterstock -istock -alamy -depositphotos -dreamstime -gettyimages -pngtree -freepik "
    "-vecteezy -123rf -adobe -stock -watermark"
)

_BOTTLE_FILTER = (
    "-perfume -cologne -fragrance -jar -cosmetic -shampoo -lotion -wine -glass -beer -alcohol "
    "-mug -cup -thermos -metal -hand -hands -person -holding "
    "-shutterstock -istock -alamy -depositphotos -dreamstime -gettyimages -pngtree -freepik "
    "-vecteezy -123rf -adobe -stock -watermark"
)

_BLOCKED_DOMAINS = (
    "shutterstock", "istockphoto", "alamy", "depositphotos", "dreamstime",
    "gettyimages", "pngtree", "freepik", "vecteezy", "123rf", "stock.adobe",
    "canstockphoto", "bigstockphoto", "megapixl", "colourbox",
)


def _is_blocked_url(url: str) -> bool:
    low = url.lower()
    return any(dom in low for dom in _BLOCKED_DOMAINS)


def _download_image_url(url: str, out_path: Path, timeout: int = 8) -> bool:
    if _is_blocked_url(url):
        return False
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
        )
        if resp.status_code != 200 or len(resp.content) < 4096:
            return False
        arr = np.frombuffer(resp.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False
        cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return True
    except Exception:
        return False


def _crawl_ddg(keyword: str, dest_dir: Path, max_num: int, prefix: str) -> None:
    if not HAS_DDGS:
        return
    try:
        with DDGS() as ddgs:
            results = list(ddgs.images(keyword, max_results=max_num * 2))
        saved = 0
        for idx, item in enumerate(results):
            if saved >= max_num:
                break
            url = item.get("image") or ""
            if url and _download_image_url(url, dest_dir / f"{prefix}_ddg_{idx:03d}.jpg"):
                saved += 1
    except Exception:
        pass


def _crawl_wikimedia(keyword: str, dest_dir: Path, max_num: int, prefix: str) -> None:
    # Wikimedia Commons API funciona melhor com termos limpos (sem operadores '-')
    clean_q = " ".join(w for w in keyword.split() if not w.startswith("-"))
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": clean_q,
                "gsrlimit": max_num,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 1000,
                "format": "json",
            },
            timeout=10,
            headers={"User-Agent": "BananasGarrafasPDI/1.0"},
        )
        if resp.status_code != 200:
            return
        pages = resp.json().get("query", {}).get("pages", {})
        for idx, page in enumerate(pages.values()):
            info = (page.get("imageinfo") or [{}])[0]
            url = info.get("thumburl") or info.get("url") or ""
            if url:
                _download_image_url(url, dest_dir / f"{prefix}_wiki_{idx:03d}.jpg")
    except Exception:
        pass


def compute_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def compute_dhash(img: np.ndarray, hash_size: int = 8) -> int:
    """Calcula o dHash no bounding box do objeto (ignorando bordas pretas)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 15)
    if len(xs) > 0 and len(ys) > 0:
        gray = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return sum(1 << i for i, v in enumerate(diff.flatten()) if v)


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def record_rejected_hash(staging_dir: Path, img_hash: int | None = None, md5: str | None = None) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    if img_hash is not None:
        rejected_file = staging_dir / "rejected_hashes.txt"
        with open(rejected_file, "a", encoding="utf-8") as f:
            f.write(f"{img_hash}\n")
    if md5:
        md5_file = staging_dir / "rejected_md5s.txt"
        with open(md5_file, "a", encoding="utf-8") as f:
            f.write(f"{md5}\n")


def load_existing_hashes(base_dir: Path, staging_dir: Path) -> tuple[list[int], set[str]]:
    """Carrega dHashes e MD5s das imagens do dataset, staging e rejeitadas."""
    hashes: list[int] = []
    md5s: set[str] = set()

    for root in (base_dir, staging_dir):
        for cls_name in ("organico", "reciclavel"):
            cls_dir = root / cls_name
            if cls_dir.exists():
                for p in cls_dir.iterdir():
                    if p.is_file() and p.suffix.lower() in VALID_EXTS:
                        md5s.add(compute_md5(p))
                        img = cv2.imread(str(p))
                        if img is not None:
                            hashes.append(compute_dhash(img))

    rejected_file = staging_dir / "rejected_hashes.txt"
    if rejected_file.exists():
        for line in rejected_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    hashes.append(int(line))
                except ValueError:
                    pass

    md5_file = staging_dir / "rejected_md5s.txt"
    if md5_file.exists():
        for line in md5_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                md5s.add(line)

    return hashes, md5s


def get_dark_border_ratio(img: np.ndarray, threshold: int = 55, border_px: int = 6) -> float:
    """Retorna a proporção de pixels escuros nas bordas da imagem."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    bp = min(border_px, h // 4, w // 4)
    if bp < 1:
        return 0.0

    top = gray[:bp, :].ravel()
    bottom = gray[-bp:, :].ravel()
    left = gray[bp:-bp, :bp].ravel()
    right = gray[bp:-bp, -bp:].ravel()
    borders = np.concatenate([top, bottom, left, right])
    return float(np.mean(borders <= threshold))


def enforce_pure_black_background(img_path: Path) -> bool:
    """Remove o fundo usando rembg (se disponível) e compõe sobre preto absoluto (#000000)."""
    if not HAS_REMBG:
        return False
    try:
        with open(img_path, "rb") as f:
            input_bytes = f.read()
        output_bytes = rembg_remove(input_bytes)
        rgba = Image.open(io.BytesIO(output_bytes)).convert("RGBA")
        black_bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        composited = Image.alpha_composite(black_bg, rgba).convert("RGB")
        composited.save(img_path, quality=95)
        return True
    except Exception:
        return False


def deduplicate_all(base_dir: Path, staging_dir: Path, max_hamming: int = 2) -> int:
    """Remove duplicatas em dataset/ e dataset_staging/ e registra hashes para não baixar de novo."""
    seen: list[tuple[Path, str, int, int]] = []  # (path, cls, md5, dhash)
    removed = 0

    # Prioridade: dataset com máscara > dataset sem máscara > staging
    candidates: list[tuple[int, Path, str]] = []
    for cls_name in ("organico", "reciclavel"):
        cls_dir = base_dir / cls_name
        mask_dir = base_dir / "masks" / cls_name
        if cls_dir.exists():
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in VALID_EXTS:
                    has_mask = (mask_dir / f"{p.stem}.png").exists()
                    candidates.append((0 if has_mask else 1, p, cls_name))
        stg_dir = staging_dir / cls_name
        if stg_dir.exists():
            for p in sorted(stg_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in VALID_EXTS:
                    candidates.append((2, p, cls_name))

    candidates.sort(key=lambda x: x[0])

    for priority, p, cls_name in candidates:
        img = cv2.imread(str(p))
        if img is None:
            continue
        md5 = compute_md5(p)
        dh = compute_dhash(img)

        is_dup = any(
            s_md5 == md5 or (s_cls == cls_name and hamming_distance(dh, s_dh) <= max_hamming)
            for _, s_cls, s_md5, s_dh in seen
        )
        if is_dup:
            record_rejected_hash(staging_dir, dh, md5)
            p.unlink(missing_ok=True)
            if priority < 2:
                (base_dir / cls_name / f"{p.stem}.json").unlink(missing_ok=True)
                (base_dir / "masks" / cls_name / f"{p.stem}.png").unlink(missing_ok=True)
            removed += 1
        else:
            seen.append((p, cls_name, md5, dh))

    if removed > 0:
        generate_catalog(base_dir)
    return removed


def clean_and_deduplicate_folder(
    folder: Path,
    existing_hashes: list[int],
    existing_md5s: set[str] | None = None,
    min_border_ratio: float = 0.75,
    enforce_black_bg: bool = True,
    max_hamming: int = 3,
) -> tuple[int, int, int]:
    """Remove imagens corrompidas, pequenas, sem fundo escuro ou duplicadas."""
    if not folder.exists():
        return 0, 0, 0

    if existing_md5s is None:
        existing_md5s = set()

    removed_quality = 0
    removed_dup = 0
    kept = 0
    staging_dir = folder.parent

    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VALID_EXTS:
            continue
        try:
            md5 = compute_md5(p)
            if md5 in existing_md5s:
                p.unlink()
                removed_dup += 1
                continue

            img = cv2.imread(str(p))
            if img is None or img.shape[0] < 100 or img.shape[1] < 100:
                p.unlink()
                removed_quality += 1
                continue

            ratio = get_dark_border_ratio(img)
            if ratio < min_border_ratio:
                p.unlink()
                removed_quality += 1
                continue

            h = compute_dhash(img)
            if any(hamming_distance(h, eh) <= max_hamming for eh in existing_hashes):
                record_rejected_hash(staging_dir, h, md5)
                p.unlink()
                removed_dup += 1
                continue

            existing_hashes.append(h)
            existing_md5s.add(md5)
            if enforce_black_bg:
                enforce_pure_black_background(p)
            kept += 1
        except Exception:
            p.unlink(missing_ok=True)
            removed_quality += 1

    print(
        f"[*] {folder.name}: {kept} novas prontas para revisão | "
        f"{removed_dup} duplicadas removidas | {removed_quality} fora do padrão."
    )
    return kept, removed_dup, removed_quality


def generate_catalog(base_dir: Path) -> Path:
    """Gera dataset/catalog.csv com metadados das imagens válidas para ML."""
    catalog_path = base_dir / "catalog.csv"
    rows = []
    for cls_name in ("organico", "reciclavel"):
        cls_dir = base_dir / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in VALID_EXTS:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            ratio = get_dark_border_ratio(img, threshold=15)
            rows.append([str(p.relative_to(base_dir)), cls_name, w, h, f"{ratio:.3f}"])

    with open(catalog_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filepath", "class", "width", "height", "pure_black_border_ratio"])
        writer.writerows(rows)

    print(f"[*] Catálogo salvo em {catalog_path} ({len(rows)} registros).")
    return catalog_path


def download_batch(
    target: str = "ambas",
    custom_query: str = "",
    samples_per_query: int = 15,
    progress_cb=None,
) -> tuple[int, int]:
    """Baixa um lote de imagens para dataset_staging/ com deduplicação e filtro de fundo escuro."""
    base_dir = Path("dataset")
    staging_dir = Path("dataset_staging")
    org_staging = staging_dir / "organico"
    rec_staging = staging_dir / "reciclavel"

    org_staging.mkdir(parents=True, exist_ok=True)
    rec_staging.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("Indexando hashes existentes...")
    existing_hashes, existing_md5s = load_existing_hashes(base_dir, staging_dir)

    queries_cascas = (
        [f"{custom_query.strip()} {_NO_PEOPLE_NO_WM}"]
        if custom_query.strip()
        else [
            f"single yellow banana peel on black background {_NO_PEOPLE_NO_WM}",
            f"single green banana peel on black background {_NO_PEOPLE_NO_WM}",
            f"single spotted overripe banana peel on black background {_NO_PEOPLE_NO_WM}",
            f"single rotten brown banana peel on black background {_NO_PEOPLE_NO_WM}",
            f"empty banana peel isolated black background {_NO_PEOPLE_NO_WM}",
            f"single discarded banana skin dark background {_NO_PEOPLE_NO_WM}",
            f"casca de banana fundo preto {_NO_PEOPLE_NO_WM}",
        ]
    )

    queries_organico = (
        [f"{custom_query.strip()} {_NO_PEOPLE_NO_WM}"]
        if custom_query.strip()
        else [
            f"single ripe yellow banana on black background {_NO_PEOPLE_NO_WM}",
            f"single green unripe banana on black background {_NO_PEOPLE_NO_WM}",
            f"single spotted overripe banana on black background {_NO_PEOPLE_NO_WM}",
            f"single rotten brown black banana on black background {_NO_PEOPLE_NO_WM}",
            f"single bruised old banana isolated dark background {_NO_PEOPLE_NO_WM}",
            f"single yellow banana peel on black background {_NO_PEOPLE_NO_WM}",
            f"single spotted banana peel on black background {_NO_PEOPLE_NO_WM}",
            f"single rotten brown banana peel on black background {_NO_PEOPLE_NO_WM}",
            f"single green banana peel dark background {_NO_PEOPLE_NO_WM}",
            f"banana inteira fundo preto {_NO_PEOPLE_NO_WM}",
        ]
    )

    queries_reciclavel = (
        [f"{custom_query.strip()} {_BOTTLE_FILTER}"]
        if custom_query.strip()
        else [
            f"single clear disposable plastic pet water bottle on black background {_BOTTLE_FILTER}",
            f"single empty crushed plastic pet bottle on black background {_BOTTLE_FILTER}",
            f"single green disposable plastic pet soda bottle on black background {_BOTTLE_FILTER}",
            f"single blue disposable plastic pet water bottle on black background {_BOTTLE_FILTER}",
            f"single plastic pet bottle lying down black background {_BOTTLE_FILTER}",
            f"single empty plastic water bottle without label black background {_BOTTLE_FILTER}",
            f"single disposable plastic soda bottle without cap black background {_BOTTLE_FILTER}",
            f"single translucent plastic bottle isolated dark background {_BOTTLE_FILTER}",
            f"single squeezed disposable water bottle black background {_BOTTLE_FILTER}",
            f"garrafa pet descartavel vazia fundo preto {_BOTTLE_FILTER}",
        ]
    )

    run_seed = int(time.time()) % 100000

    def _run_queries(queries: list[str], dest_dir: Path, label: str):
        for idx, q in enumerate(queries):
            prefix = f"{run_seed}_{idx:02d}"
            if progress_cb:
                progress_cb(f"[Bing] {label} ({idx+1}/{len(queries)})...")
            offset = run_seed * 100 + (idx + 1) * 100
            try:
                crawler = BingImageCrawler(storage={"root_dir": str(dest_dir)}, log_level="ERROR")
                crawler.crawl(keyword=q, max_num=samples_per_query, file_idx_offset=offset)
            except Exception:
                pass

            if progress_cb:
                progress_cb(f"[DuckDuckGo] {label} ({idx+1}/{len(queries)})...")
            _crawl_ddg(q, dest_dir, samples_per_query, prefix)

            if idx < 4:
                if progress_cb:
                    progress_cb(f"[Wikimedia] {label} ({idx+1}/4)...")
                _crawl_wikimedia(q, dest_dir, max(5, samples_per_query // 2), prefix)

    if target == "cascas":
        _run_queries(queries_cascas, org_staging, "Cascas de Banana")

    if target in ("ambas", "organico"):
        _run_queries(queries_organico, org_staging, "Bananas e Cascas")

    if target in ("ambas", "reciclavel"):
        _run_queries(queries_reciclavel, rec_staging, "Garrafas PET")

    if progress_cb:
        progress_cb("Filtrando fundo escuro e removendo duplicatas...")

    org_kept = 0
    rec_kept = 0
    if target in ("ambas", "organico", "cascas"):
        org_kept, _, _ = clean_and_deduplicate_folder(org_staging, existing_hashes, existing_md5s)
    if target in ("ambas", "reciclavel"):
        rec_kept, _, _ = clean_and_deduplicate_folder(rec_staging, existing_hashes, existing_md5s)

    return org_kept, rec_kept


def populate_staging_dataset(samples_per_query: int = 25, download: bool = True):
    if not download:
        return
    print("=" * 65)
    print("DOWNLOAD PARA REVISÃO (STAGING) - FUNDO PRETO & DEDUPLICAÇÃO")
    print("=" * 65)
    org_kept, rec_kept = download_batch(
        target="ambas",
        samples_per_query=samples_per_query,
        progress_cb=lambda msg: print(f"[*] {msg}"),
    )
    print("\n" + "=" * 65)
    print(f"Prontas para revisão em dataset_staging/organico:   {org_kept} imagens")
    print(f"Prontas para revisão em dataset_staging/reciclavel: {rec_kept} imagens")
    print("Execute '.venv/bin/python tools/tinder_rotulador.py' para aprovar e rotular!")
    print("=" * 65)


if __name__ == "__main__":
    populate_staging_dataset(samples_per_query=25, download=True)
