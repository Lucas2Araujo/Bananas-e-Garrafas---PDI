import csv
import hashlib
import random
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
    from rembg import new_session as rembg_new_session, remove as rembg_remove
    from PIL import Image
    import io
    HAS_REMBG = True
except ImportError:
    HAS_REMBG = False

_REMBG_SESSION = None


def _get_rembg_session(model_name: str = "isnet-general-use"):
    """Cria e reutiliza uma única sessão ONNX (isnet-general-use) para evitar recarregar a cada imagem."""
    global _REMBG_SESSION
    if not HAS_REMBG:
        return None
    if _REMBG_SESSION is None:
        _REMBG_SESSION = rembg_new_session(model_name)
    return _REMBG_SESSION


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

_SINGLE_CRUSHED_BOTTLE_FILTER = (
    f"{_BOTTLE_FILTER} "
    "-pile -heap -many -multiple -several -group -lot -bin -trash -garbage -recycling -stack -collection"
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


def compose_on_custom_background(
    img_path: Path,
    bg_path: Path | None = None,
    feather_px: int = 2,
    save_mask: bool = True,
) -> tuple[bool, Path | None]:
    """
    Remove o fundo com rembg e compõe o objeto sobre uma foto real de fundo (ex.: estante/esteira)
    com suavização leve de borda (feather), evitando o aspecto artificial do preto absoluto.
    Se save_mask=True, grava '<stem>.rembg_mask.png' ao lado da imagem para o Tinder Rotulador.
    """
    if not HAS_REMBG:
        return False, None
    try:
        with open(img_path, "rb") as f:
            input_bytes = f.read()
        session = _get_rembg_session("isnet-general-use")
        output_bytes = rembg_remove(input_bytes, session=session)
        rgba = np.array(Image.open(io.BytesIO(output_bytes)).convert("RGBA"))
        h, w = rgba.shape[:2]

        fg_bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
        alpha_raw = rgba[:, :, 3]

        # Garante que há objeto válido detectado (pelo menos 1% da imagem)
        fg_mask_bin = (alpha_raw > 127).astype(np.uint8) * 255
        if np.count_nonzero(fg_mask_bin) < 0.01 * h * w:
            return False, None

        # Preenche buracos internos causados por transparência/reflexo (comum em garrafas PET)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        closed = cv2.morphologyEx(fg_mask_bin, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            filled_holes = np.zeros_like(fg_mask_bin)
            max_area = max(cv2.contourArea(c) for c in contours)
            for c in contours:
                if cv2.contourArea(c) >= 0.1 * max_area:
                    cv2.drawContours(filled_holes, [c], -1, 255, thickness=cv2.FILLED)
            alpha_filled = np.maximum(alpha_raw, filled_holes)
        else:
            alpha_filled = alpha_raw

        # Suavização leve na borda do canal alfa para fusão natural com o fundo
        if feather_px > 0:
            k = max(3, int(feather_px) * 2 + 1)
            alpha_soft = cv2.GaussianBlur(alpha_filled, (k, k), 0).astype(np.float32) / 255.0
        else:
            alpha_soft = alpha_filled.astype(np.float32) / 255.0
        alpha_3 = alpha_soft[:, :, None]

        # Prepara o fundo: foto real da estante/esteira ou fundo escuro natural
        bg_bgr = None
        if bg_path is not None and Path(bg_path).exists():
            bg_src = cv2.imread(str(bg_path))
            if bg_src is not None and bg_src.size > 0:
                bh, bw = bg_src.shape[:2]
                # Escala proporcional cobrindo totalmente (w, h) e aplica recorte/flip leve para variar textura
                scale = max(w / bw, h / bh) * 1.15
                nw, nh = max(w, int(bw * scale)), max(h, int(bh * scale))
                bg_res = cv2.resize(bg_src, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                rng = np.random.default_rng(abs(hash(img_path.name)) % (2**32))
                x0 = int(rng.integers(0, max(1, nw - w + 1)))
                y0 = int(rng.integers(0, max(1, nh - h + 1)))
                bg_crop = bg_res[y0 : y0 + h, x0 : x0 + w]
                if bool(rng.integers(0, 2)):
                    bg_crop = cv2.flip(bg_crop, 1)
                bg_bgr = bg_crop.astype(np.float32)

        if bg_bgr is None:
            # Fallback: fundo escuro neutro (não preto absoluto 0,0,0) com ruído leve de sensor
            rng = np.random.default_rng(abs(hash(img_path.name)) % (2**32))
            bg_bgr = np.clip(rng.normal(24.0, 4.0, (h, w, 3)), 8, 45).astype(np.float32)

        comp = np.clip(fg_bgr * alpha_3 + bg_bgr * (1.0 - alpha_3), 0, 255).astype(np.uint8)
        cv2.imwrite(str(img_path), comp, [cv2.IMWRITE_JPEG_QUALITY, 95])

        mask_path = None
        if save_mask:
            mask_path = img_path.with_name(f"{img_path.stem}.rembg_mask.png")
            cv2.imwrite(str(mask_path), alpha_filled)

        return True, mask_path
    except Exception:
        return False, None


def enforce_pure_black_background(img_path: Path) -> bool:
    """Remove o fundo usando rembg (se disponível) e compõe sobre preto absoluto (#000000)."""
    if not HAS_REMBG:
        return False
    try:
        with open(img_path, "rb") as f:
            input_bytes = f.read()
        session = _get_rembg_session("isnet-general-use")
        output_bytes = rembg_remove(input_bytes, session=session)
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
    allow_any_bg: bool = False,
    custom_bg_path: Path | None = None,
    progress_cb=None,
) -> tuple[int, int, int]:
    """Remove imagens corrompidas, pequenas, fora do padrão ou duplicadas e aplica composição de fundo se configurada."""
    if not folder.exists():
        return 0, 0, 0

    if existing_md5s is None:
        existing_md5s = set()

    removed_quality = 0
    removed_dup = 0
    kept = 0
    staging_dir = folder.parent

    arquivos = [
        p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in VALID_EXTS and not p.name.endswith(".rembg_mask.png")
    ]
    total_arq = len(arquivos)

    for idx_arq, p in enumerate(arquivos, start=1):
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

            if not allow_any_bg:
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
            ja_processada = p.with_name(f"{p.stem}.rembg_mask.png").exists()
            if (custom_bg_path is not None or allow_any_bg) and not ja_processada:
                if HAS_REMBG:
                    if progress_cb:
                        progress_cb(f"[rembg {folder.name}] {idx_arq}/{total_arq} — {p.name}")
                    compose_on_custom_background(p, bg_path=custom_bg_path, feather_px=2, save_mask=True)
            elif enforce_black_bg and not ja_processada:
                if HAS_REMBG and progress_cb:
                    progress_cb(f"[rembg {folder.name}] {idx_arq}/{total_arq} — {p.name}")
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
    """Gera dataset/catalog.csv preservando colunas extras (origin, subclass, etc.) já existentes."""
    catalog_path = base_dir / "catalog.csv"
    antigos: dict[str, dict] = {}
    extra_cols: list[str] = []
    if catalog_path.exists():
        try:
            with open(catalog_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                base_cols = {"filepath", "class", "width", "height", "pure_black_border_ratio"}
                extra_cols = [c for c in (reader.fieldnames or []) if c not in base_cols]
                for r in reader:
                    antigos[r["filepath"]] = r
        except Exception:
            antigos, extra_cols = {}, []

    fieldnames = ["filepath", "class", "width", "height", "pure_black_border_ratio"] + extra_cols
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
            rel_fp = str(p.relative_to(base_dir))
            ant = antigos.get(rel_fp, {})
            row = {
                "filepath": rel_fp,
                "class": cls_name,
                "width": w,
                "height": h,
                "pure_black_border_ratio": f"{ratio:.3f}",
            }
            for col in extra_cols:
                row[col] = ant.get(col, "")
            rows.append(row)

    with open(catalog_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[*] Catálogo salvo em {catalog_path} ({len(rows)} registros).")
    return catalog_path


def download_batch(
    target: str = "ambas",
    custom_query: str = "",
    samples_per_query: int = 15,
    progress_cb=None,
    allow_any_bg: bool = False,
    custom_bg_path: Path | None = None,
) -> tuple[int, int]:
    """Baixa um lote de imagens para dataset_staging/ com deduplicação e filtro/composição de fundo."""
    base_dir = Path("dataset")
    staging_dir = Path("dataset_staging")
    org_staging = staging_dir / "organico"
    rec_staging = staging_dir / "reciclavel"

    org_staging.mkdir(parents=True, exist_ok=True)
    rec_staging.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("Indexando hashes existentes...")
    existing_hashes, existing_md5s = load_existing_hashes(base_dir, staging_dir)

    bg_suffix = "" if allow_any_bg else " on black background"

    queries_bananas_maduras = (
        [f"{custom_query.strip()} {_NO_PEOPLE_NO_WM}"]
        if custom_query.strip()
        else [
            f"single overripe brown spotted banana{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single rotten black brown banana{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single dark bruised old banana{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single spoiled brown banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single dark spotted banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"banana muito madura casca preta manchada {_NO_PEOPLE_NO_WM}",
            f"banana podre escura isolada {_NO_PEOPLE_NO_WM}",
        ]
    )

    queries_cascas = (
        [f"{custom_query.strip()} {_NO_PEOPLE_NO_WM}"]
        if custom_query.strip()
        else [
            f"single yellow banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single green banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single spotted overripe banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single rotten brown banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"empty banana peel isolated{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single discarded banana skin{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"casca de banana{' fundo preto' if not allow_any_bg else ''} {_NO_PEOPLE_NO_WM}",
        ]
    )

    queries_organico = (
        [f"{custom_query.strip()} {_NO_PEOPLE_NO_WM}"]
        if custom_query.strip()
        else [
            f"single ripe yellow banana{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single green unripe banana{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single spotted overripe banana{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single rotten brown black banana{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single bruised old banana isolated{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single yellow banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single spotted banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single rotten brown banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"single green banana peel{bg_suffix} {_NO_PEOPLE_NO_WM}",
            f"banana inteira{' fundo preto' if not allow_any_bg else ''} {_NO_PEOPLE_NO_WM}",
        ]
    )

    queries_reciclavel = (
        [f"{custom_query.strip()} {_BOTTLE_FILTER}"]
        if custom_query.strip()
        else [
            f"single clear disposable plastic pet water bottle{bg_suffix} {_BOTTLE_FILTER}",
            f"single empty crushed plastic pet bottle{bg_suffix} {_BOTTLE_FILTER}",
            f"single green disposable plastic pet soda bottle{bg_suffix} {_BOTTLE_FILTER}",
            f"single blue disposable plastic pet water bottle{bg_suffix} {_BOTTLE_FILTER}",
            f"single plastic pet bottle lying down{bg_suffix} {_BOTTLE_FILTER}",
            f"single empty plastic water bottle without label{bg_suffix} {_BOTTLE_FILTER}",
            f"single disposable plastic soda bottle without cap{bg_suffix} {_BOTTLE_FILTER}",
            f"single translucent plastic bottle isolated{bg_suffix} {_BOTTLE_FILTER}",
            f"single squeezed disposable water bottle{bg_suffix} {_BOTTLE_FILTER}",
            f"garrafa pet descartavel vazia{' fundo preto' if not allow_any_bg else ''} {_BOTTLE_FILTER}",
        ]
    )

    queries_garrafas_amassadas = (
        [f"{custom_query.strip()} {_SINGLE_CRUSHED_BOTTLE_FILTER}"]
        if custom_query.strip()
        else [
            f"single crushed plastic water bottle isolated{bg_suffix} {_SINGLE_CRUSHED_BOTTLE_FILTER}",
            f"one crumpled empty plastic pet bottle{bg_suffix} {_SINGLE_CRUSHED_BOTTLE_FILTER}",
            f"single flattened plastic soda bottle{bg_suffix} {_SINGLE_CRUSHED_BOTTLE_FILTER}",
            f"single squeezed clear plastic water bottle{bg_suffix} {_SINGLE_CRUSHED_BOTTLE_FILTER}",
            f"single dented empty plastic pet bottle{bg_suffix} {_SINGLE_CRUSHED_BOTTLE_FILTER}",
            f"single twisted crushed plastic bottle{bg_suffix} {_SINGLE_CRUSHED_BOTTLE_FILTER}",
            f"uma garrafa pet amassada isolada{' fundo preto' if not allow_any_bg else ''} {_SINGLE_CRUSHED_BOTTLE_FILTER}",
            f"garrafa plastica agua amassada vazia{' fundo preto' if not allow_any_bg else ''} {_SINGLE_CRUSHED_BOTTLE_FILTER}",
        ]
    )

    if not custom_query.strip():
        # Categorias gerais misturam aleatoriamente todas as subclasses para balancear o dataset
        queries_organico = (
            queries_organico[:4]
            + random.sample(queries_cascas, k=min(3, len(queries_cascas)))
            + random.sample(queries_bananas_maduras, k=min(3, len(queries_bananas_maduras)))
        )
        random.shuffle(queries_organico)

        queries_reciclavel = (
            queries_reciclavel[:6]
            + random.sample(queries_garrafas_amassadas, k=min(4, len(queries_garrafas_amassadas)))
        )
        random.shuffle(queries_reciclavel)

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

    if target == "bananas_maduras":
        _run_queries(queries_bananas_maduras, org_staging, "Bananas Maduras/Escuras")

    if target == "cascas":
        _run_queries(queries_cascas, org_staging, "Cascas de Banana")

    if target in ("ambas", "organico"):
        _run_queries(queries_organico, org_staging, "Bananas e Cascas")

    if target in ("ambas", "reciclavel"):
        _run_queries(queries_reciclavel, rec_staging, "Garrafas PET")

    if target == "garrafas_amassadas":
        _run_queries(queries_garrafas_amassadas, rec_staging, "Garrafas Amassadas (PET)")

    if progress_cb:
        if custom_bg_path is not None:
            progress_cb("Removendo fundo (rembg) e compondo sobre a foto de fundo...")
        elif allow_any_bg:
            progress_cb("Removendo fundo (rembg) e deduplicando...")
        else:
            progress_cb("Filtrando fundo escuro e removendo duplicatas...")

    org_kept = 0
    rec_kept = 0
    if target in ("ambas", "organico", "cascas", "bananas_maduras"):
        org_kept, _, _ = clean_and_deduplicate_folder(
            org_staging,
            existing_hashes,
            existing_md5s,
            allow_any_bg=allow_any_bg,
            custom_bg_path=custom_bg_path,
            progress_cb=progress_cb,
        )
    if target in ("ambas", "reciclavel", "garrafas_amassadas"):
        rec_kept, _, _ = clean_and_deduplicate_folder(
            rec_staging,
            existing_hashes,
            existing_md5s,
            allow_any_bg=allow_any_bg,
            custom_bg_path=custom_bg_path,
            progress_cb=progress_cb,
        )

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
