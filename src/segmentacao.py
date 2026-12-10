from pathlib import Path
import cv2
import numpy as np

_YOLO_MODEL = None


def _garantir_impar_minimo(valor, minimo=1):
    """Garante que o valor seja inteiro, ímpar e maior ou igual ao mínimo."""
    v = max(minimo, int(valor))
    if v % 2 == 0:
        v += 1
    return v


def _extrair_canal(img_bgr, canal):
    """Extrai o canal desejado ('GRAY', 'R', 'G', 'B', 'H', 'S' ou 'V') como matriz 2D."""
    if canal in ("R", "G", "B"):
        idx = {"B": 0, "G": 1, "R": 2}[canal]
        return img_bgr[:, :, idx]
    if canal in ("H", "S", "V"):
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        idx = {"H": 0, "S": 1, "V": 2}[canal]
        return hsv[:, :, idx]
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def redimensionar_proporcional(img, max_lado=256, eh_mascara=False):
    """
    Redimensiona imagem ou máscara mantendo a proporção (aspect ratio), fixando o maior lado em max_lado.
    - Para imagem (eh_mascara=False): usa INTER_AREA ao reduzir e INTER_LINEAR ao ampliar.
    - Para máscara binária (eh_mascara=True): usa obrigatoriamente INTER_NEAREST e garante valores 0/255.
    """
    if img is None or max_lado is None or int(max_lado) <= 0:
        return img
    h, w = img.shape[:2]
    maior = max(h, w)
    if maior <= 0:
        return img
    escala = float(max_lado) / float(maior)
    if abs(escala - 1.0) < 1e-6:
        return np.where(img > 0, 255, 0).astype(np.uint8) if eh_mascara else img.copy()

    nw = max(1, int(round(w * escala)))
    nh = max(1, int(round(h * escala)))
    if eh_mascara:
        interp = cv2.INTER_NEAREST
        out = cv2.resize(img, (nw, nh), interpolation=interp)
        return np.where(out > 0, 255, 0).astype(np.uint8)
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def aplicar_watershed(img_bgr, mask_otsu):
    """Aplica Watershed usando Distance Transform sobre a máscara de Otsu."""
    if img_bgr is None or mask_otsu is None:
        return None
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(mask_otsu, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    max_dist = float(dist_transform.max())
    if max_dist <= 0:
        return np.zeros_like(mask_otsu)

    _, sure_fg = cv2.threshold(dist_transform, 0.4 * max_dist, 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(img_bgr.copy(), markers)
    return np.where(markers > 1, 255, 0).astype(np.uint8)


def aplicar_segmentacao(
    img_objeto_bgr,
    canal="GRAY",
    usar_blur=True,
    blur_ksize=5,
    bloco_adaptativo=21,
    constante_c=5,
    inverter_limiar=True,
):
    """
    Aplica três métodos de segmentação na imagem do objeto:
      1. Limiarização de Otsu
      2. Limiarização Adaptativa (Gaussiana)
      3. Watershed (baseado em Distance Transform sobre Otsu)

    Retorna um dicionário com as máscaras binárias e o limiar de Otsu calculado.
    """
    if img_objeto_bgr is None:
        return None

    k = _garantir_impar_minimo(blur_ksize, minimo=1)
    bloco = _garantir_impar_minimo(bloco_adaptativo, minimo=3)
    tipo_thresh = cv2.THRESH_BINARY_INV if inverter_limiar else cv2.THRESH_BINARY

    objeto_gray = _extrair_canal(img_objeto_bgr, canal)
    objeto_blur = cv2.GaussianBlur(objeto_gray, (k, k), 0) if (usar_blur and k > 1) else objeto_gray

    # Método 1: Limiarização de Otsu
    limiar_otsu, mask_otsu = cv2.threshold(objeto_blur, 0, 255, tipo_thresh + cv2.THRESH_OTSU)

    # Método 2: Limiarização Adaptativa
    mask_adaptativa = cv2.adaptiveThreshold(
        objeto_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        tipo_thresh,
        bloco,
        int(constante_c),
    )

    # Método 3: Watershed
    mask_watershed = aplicar_watershed(img_objeto_bgr, mask_otsu)

    return {
        "objeto_gray": objeto_blur,
        "limiar_otsu": float(limiar_otsu),
        "mask_otsu": mask_otsu,
        "mask_adaptativa": mask_adaptativa,
        "mask_watershed": mask_watershed,
    }


def _obter_yolo():
    """Carrega preguiçosamente o modelo YOLO da raiz do repositório."""
    global _YOLO_MODEL
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL

    from ultralytics import YOLO

    raiz = Path(__file__).resolve().parents[1]
    for nome in ("yolo26n.pt", "yolo11n.pt"):
        caminho = raiz / nome
        if caminho.exists():
            _YOLO_MODEL = YOLO(str(caminho))
            return _YOLO_MODEL
    _YOLO_MODEL = YOLO("yolo26n.pt")
    return _YOLO_MODEL


def _fallback_roi_pdi(img_bgr):
    """
    Fallback clássico de baixo custo via Saliência CIELAB (contraste em relação à cor mediana das bordas):
    resize (320px) -> CIELAB ponderado (0.8*L, 1.6*a, 1.6*b) -> distância ao fundo -> Gaussiano
    -> Otsu relaxado (65% do limiar para preservar sombras/cabinhos) -> Morfologia -> maior contorno.
    """
    h_img, w_img = img_bgr.shape[:2]
    escala = min(1.0, 320.0 / max(w_img, 1))
    nw, nh = max(1, int(w_img * escala)), max(1, int(h_img * escala))
    peq = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(peq, cv2.COLOR_BGR2LAB).astype(np.float32)
    bordas = np.vstack([lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]])
    bg_med = np.median(bordas, axis=0)
    # Maior peso para cromaticidade (a, b) preserva regiões coloridas sob sombra
    diff = (lab - bg_med) * np.array([0.8, 1.6, 1.6], dtype=np.float32)
    dist = np.linalg.norm(diff, axis=2)
    dist_u8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    blur = cv2.GaussianBlur(dist_u8, (5, 5), 0)
    lim, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(blur, max(12, int(lim * 0.65)), 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        mx, my = int(w_img * 0.15), int(h_img * 0.15)
        return mx, my, w_img - mx, h_img - my

    maior = max(contornos, key=cv2.contourArea)
    area_rel = cv2.contourArea(maior) / max(nw * nh, 1)
    if area_rel < 0.01 or area_rel > 0.95:
        mx, my = int(w_img * 0.15), int(h_img * 0.15)
        return mx, my, w_img - mx, h_img - my

    rx, ry, rw, rh = cv2.boundingRect(maior)
    x1 = int(rx / escala)
    y1 = int(ry / escala)
    x2 = int((rx + rw) / escala)
    y2 = int((ry + rh) / escala)
    return x1, y1, x2, y2


def aplicar_grabcut(img_bgr, rect_xywh=None, iter_count=3):
    """Segmentação por GraphCut (GrabCut) usando retângulo inicial; retorna máscara binária 0/255."""
    if img_bgr is None:
        return None
    h, w = img_bgr.shape[:2]
    if rect_xywh is None:
        mx, my = max(1, int(w * 0.1)), max(1, int(h * 0.1))
        rect = (mx, my, max(2, w - 2 * mx), max(2, h - 2 * my))
    else:
        x, y, rw, rh = map(int, rect_xywh)
        x = max(1, min(x, w - 3))
        y = max(1, min(y, h - 3))
        rw = max(2, min(rw, w - x - 1))
        rh = max(2, min(rh, h - y - 1))
        rect = (x, y, rw, rh)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_RECT)
    mask_bin = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return mask_bin


def detectar_roi_pdi(img_bgr, padding_pct=10):
    """Detecta ROI usando apenas PDI clássico (Otsu + Fechamento + Maior Contorno). Retorna ((x, y, w, h), texto)."""
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = _fallback_roi_pdi(img_bgr)
    pad_frac = max(0.0, float(padding_pct)) / 100.0
    pad_x = int((x2 - x1) * pad_frac)
    pad_y = int((y2 - y1) * pad_frac)
    x1 = max(1, x1 - pad_x)
    y1 = max(1, y1 - pad_y)
    x2 = min(w_img - 1, x2 + pad_x)
    y2 = min(h_img - 1, y2 + pad_y)
    return (x1, y1, max(2, x2 - x1), max(2, y2 - y1)), "PDI Clássico (Otsu+Contorno)"


def corrigir_orientacao_mascara(mask, modo="Auto (Bordas)"):
    """
    Garante que o objeto fique branco (255) e o fundo preto (0).
    - 'Auto (Bordas)': se >50% dos pixels nas 4 bordas da máscara estiverem brancos, inverte.
    - 'Normal': mantém como está.
    - 'Inverter': inverte sempre.
    Retorna (mask_corrigida, foi_invertida, pct_borda_branca).
    """
    if mask is None or mask.size == 0:
        return mask, False, 0.0
    topo = mask[0, :] > 0
    base = mask[-1, :] > 0
    esq = mask[:, 0] > 0
    dir_ = mask[:, -1] > 0
    total_bordas = topo.size + base.size + esq.size + dir_.size
    brancos_bordas = int(topo.sum() + base.sum() + esq.sum() + dir_.sum())
    pct_borda = (brancos_bordas / max(total_bordas, 1)) * 100.0

    if modo == "Inverter":
        return cv2.bitwise_not(mask), True, pct_borda
    if modo == "Normal":
        return mask, False, pct_borda
    # Auto (Bordas)
    if pct_borda > 50.0:
        return cv2.bitwise_not(mask), True, pct_borda
    return mask, False, pct_borda


def executar_pipeline_unificado(
    img_bgr,
    modo_roi="Sem ROI",
    padding_roi=10,
    canal="GRAY",
    gamma=1.0,
    filtro="Gaussiano",
    filtro_ksize=5,
    metodo_seg="Otsu",
    orientacao="Auto (Bordas)",
    morfologia="Fechamento",
    morf_ksize=7,
    region_filling=False,
    resize_max_lado=None,
    resize_pos="nenhum",  # "nenhum", "antes_seg", "apos_morf"
    ordem_preproc="gamma_filtro",  # "gamma_filtro" ou "filtro_gamma"
    rect_roi_forcado=None,
    label_roi_forcado=None,
):
    """
    Motor unificado do Estúdio PDI:
      1. Entrada -> 2. ROI (Sem ROI / YOLO + Fallback / PDI Clássico)
      -> [Resize proporcional opcional 'antes_seg']
      -> 3. Canal + Gama + Filtro -> 4. Segmentação (Otsu / Adaptativa / Watershed / GrabCut) + Orientação
      -> 5. Morfologia Matemática (+ Region Filling)
      -> [Resize proporcional opcional 'apos_morf']
      -> 6. Entrada do Classificador (roi_bgr_feat, mask_feat + visualização full-res).
    Retorna imagens de todas as 6 etapas + métricas matemáticas detalhadas.
    """
    if img_bgr is None:
        return None

    h_img, w_img = img_bgr.shape[:2]

    # --- Etapa 2: ROI ---
    if rect_roi_forcado is not None:
        rect = rect_roi_forcado
        label_roi = label_roi_forcado or "ROI Cache"
    elif modo_roi == "YOLO + Fallback PDI":
        rect, label_roi = detectar_roi_yolo(img_bgr, padding_pct=padding_roi, espaco_yolo="BGR")
    elif modo_roi == "PDI Clássico":
        rect, label_roi = detectar_roi_pdi(img_bgr, padding_pct=padding_roi)
    else:
        rect = (0, 0, w_img, h_img)
        label_roi = "Imagem Inteira (Sem ROI)"

    x, y, rw, rh = rect
    x = max(0, min(x, w_img - 2))
    y = max(0, min(y, h_img - 2))
    rw = max(2, min(rw, w_img - x))
    rh = max(2, min(rh, h_img - y))

    roi_vis = img_bgr.copy()
    if modo_roi != "Sem ROI":
        cv2.rectangle(roi_vis, (x, y), (x + rw, y + rh), (40, 220, 80), max(2, min(w_img, h_img) // 180))

    roi_bgr_raw = img_bgr[y : y + rh, x : x + rw]
    usar_resize = resize_max_lado is not None and int(resize_max_lado) > 0 and resize_pos in ("antes_seg", "apos_morf")

    if usar_resize and resize_pos == "antes_seg":
        roi_bgr = redimensionar_proporcional(roi_bgr_raw, max_lado=resize_max_lado, eh_mascara=False)
    else:
        roi_bgr = roi_bgr_raw

    # --- Etapa 3: Canal + Gama + Filtro ---
    canal_raw = _extrair_canal(roi_bgr, canal)
    media_antes = float(canal_raw.mean())
    std_antes = float(canal_raw.std())

    if ordem_preproc == "filtro_gamma":
        apos_filt_tmp = _aplicar_prefiltro(canal_raw, tipo=filtro, ksize=filtro_ksize)
        apos_filtro = aplicar_correcao_gama(apos_filt_tmp, gamma=gamma)
        media_depois = float(apos_filtro.mean())
        std_depois = float(apos_filtro.std())
    else:
        apos_gama = aplicar_correcao_gama(canal_raw, gamma=gamma)
        media_depois = float(apos_gama.mean())
        std_depois = float(apos_gama.std())
        apos_filtro = _aplicar_prefiltro(apos_gama, tipo=filtro, ksize=filtro_ksize)

    # Prepara visualização do pré-processamento na resolução original (para os cards ficarem consistentes)
    preproc_full = np.zeros((h_img, w_img), dtype=np.uint8)
    if apos_filtro.shape[:2] != (rh, rw):
        preproc_full[y : y + rh, x : x + rw] = cv2.resize(apos_filtro, (rw, rh), interpolation=cv2.INTER_LINEAR)
    else:
        preproc_full[y : y + rh, x : x + rw] = apos_filtro

    # --- Etapa 4: Segmentação + Orientação (Auto-Bordas) ---
    limiar_otsu = None
    if metodo_seg == "GrabCut":
        if modo_roi != "Sem ROI" and not (usar_resize and resize_pos == "antes_seg"):
            mask_gc_full = aplicar_grabcut(img_bgr, rect_xywh=(x, y, rw, rh), iter_count=3)
            mask_roi_bruta = mask_gc_full[y : y + rh, x : x + rw]
        else:
            mask_roi_bruta = aplicar_grabcut(roi_bgr, rect_xywh=None, iter_count=3)
    elif metodo_seg == "Watershed":
        lim, mask_ot = cv2.threshold(apos_filtro, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        limiar_otsu = float(lim)
        mask_ot, _, _ = corrigir_orientacao_mascara(mask_ot, modo=orientacao)
        roi_bgr_filt = _aplicar_prefiltro(roi_bgr, tipo=filtro, ksize=filtro_ksize)
        mask_roi_bruta = aplicar_watershed(roi_bgr_filt, mask_ot)
    elif metodo_seg == "Adaptativa":
        mask_roi_bruta = cv2.adaptiveThreshold(
            apos_filtro, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5
        )
    else:  # Otsu
        lim, mask_roi_bruta = cv2.threshold(apos_filtro, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        limiar_otsu = float(lim)

    if metodo_seg in ("Otsu", "Adaptativa"):
        mask_roi_orient, foi_invertida, pct_borda = corrigir_orientacao_mascara(mask_roi_bruta, modo=orientacao)
    elif metodo_seg == "Watershed":
        _, foi_invertida, pct_borda = corrigir_orientacao_mascara(mask_roi_bruta, modo="Normal")
        mask_roi_orient = mask_roi_bruta
    else:  # GrabCut
        mask_roi_orient, foi_invertida, pct_borda = corrigir_orientacao_mascara(
            mask_roi_bruta, modo="Inverter" if orientacao == "Inverter" else "Normal"
        )

    # --- Etapa 5: Morfologia Matemática (+ Resize proporcional para extração) ---
    if usar_resize and resize_pos == "antes_seg":
        mask_roi_morf = aplicar_morfologia(
            mask_roi_orient, operacao=morfologia, ksize=morf_ksize, region_filling=region_filling
        )
        # Reprojeta com INTER_NEAREST para resolução original (visualização e IoU/Dice justo contra GT)
        mask_seg_full = np.zeros((h_img, w_img), dtype=np.uint8)
        mask_seg_full[y : y + rh, x : x + rw] = np.where(
            cv2.resize(mask_roi_orient, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0, 255, 0
        ).astype(np.uint8)

        mask_final = np.zeros((h_img, w_img), dtype=np.uint8)
        mask_final[y : y + rh, x : x + rw] = np.where(
            cv2.resize(mask_roi_morf, (rw, rh), interpolation=cv2.INTER_NEAREST) > 0, 255, 0
        ).astype(np.uint8)

        roi_bgr_feat = roi_bgr
        mask_feat = np.where(mask_roi_morf > 0, 255, 0).astype(np.uint8)
    else:
        mask_seg_full = np.zeros((h_img, w_img), dtype=np.uint8)
        mask_seg_full[y : y + rh, x : x + rw] = mask_roi_orient

        mask_final = aplicar_morfologia(
            mask_seg_full, operacao=morfologia, ksize=morf_ksize, region_filling=region_filling
        )

        if usar_resize and resize_pos == "apos_morf":
            mask_roi_morf = mask_final[y : y + rh, x : x + rw]
            roi_bgr_feat = redimensionar_proporcional(roi_bgr_raw, max_lado=resize_max_lado, eh_mascara=False)
            mask_feat = redimensionar_proporcional(mask_roi_morf, max_lado=resize_max_lado, eh_mascara=True)
        else:
            roi_bgr_feat = img_bgr
            mask_feat = mask_final

    px_antes_morf = int((mask_seg_full > 0).sum())
    px_depois_morf = int((mask_final > 0).sum())

    # --- Etapa 6: Entrada do Classificador ---
    entrada_rf = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_final)

    return {
        "img_entrada": img_bgr,
        "roi_vis": roi_vis,
        "preproc_full": preproc_full,
        "preproc_roi": apos_filtro,
        "mask_seg": mask_seg_full,
        "mask_final": mask_final,
        "entrada_rf": entrada_rf,
        "roi_bgr_feat": roi_bgr_feat,
        "mask_feat": mask_feat,
        "rect_roi": (x, y, rw, rh),
        "label_roi": label_roi,
        "limiar_otsu": limiar_otsu,
        "foi_invertida": foi_invertida,
        "pct_borda": pct_borda,
        "media_antes": media_antes,
        "std_antes": std_antes,
        "media_depois": media_depois,
        "std_depois": std_depois,
        "px_antes_morf": px_antes_morf,
        "px_depois_morf": px_depois_morf,
        "pct_cobertura": (px_depois_morf / max(h_img * w_img, 1)) * 100.0,
    }


def detectar_roi_yolo(img_bgr, padding_pct=10, espaco_yolo="BGR", conf_min=0.45, area_min_rel=0.03):
    """
    Detecta a ROI principal via YOLO aceitando apenas classes-alvo (garrafa=39, banana=46)
    com confiança >= conf_min e área relativa >= area_min_rel.
    Caso contrário (ex.: garrafa muito amassada, casca ou classe estranha), aciona o Fallback PDI Clássico.
    espaco_yolo: 'BGR' (padrão), 'HSV' ou 'GRAY'.
    Retorna ((x, y, w, h), texto_deteccao).
    """
    h_img, w_img = img_bgr.shape[:2]
    area_img = float(max(h_img * w_img, 1))
    if espaco_yolo == "HSV":
        img_yolo = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    elif espaco_yolo == "GRAY":
        img_yolo = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    else:
        img_yolo = img_bgr

    modelo = _obter_yolo()
    results = modelo(img_yolo, conf=0.20, verbose=False)
    boxes = results[0].boxes

    melhor = None
    origem = "YOLO"
    if boxes is not None and len(boxes) > 0:
        candidatos = []
        for b in boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            if cls_id not in (39, 46) or conf < float(conf_min):
                continue
            bx1, by1, bx2, by2 = map(float, b.xyxy[0])
            area_rel = max(0.0, bx2 - bx1) * max(0.0, by2 - by1) / area_img
            if area_rel >= float(area_min_rel):
                candidatos.append(b)
        if candidatos:
            melhor = max(candidatos, key=lambda b: float(b.conf[0]))

    if melhor is not None:
        x1, y1, x2, y2 = map(int, melhor.xyxy[0])
        cls_id = int(melhor.cls[0])
        nome_cls = results[0].names.get(cls_id, str(cls_id))
        conf = float(melhor.conf[0])
        texto = f"{origem}: {nome_cls} ({conf:.0%})"
    else:
        x1, y1, x2, y2 = _fallback_roi_pdi(img_bgr)
        texto = "FALLBACK_PDI (CIELAB)"

    pad_frac = max(0.0, float(padding_pct)) / 100.0
    pad_x = int((x2 - x1) * pad_frac)
    pad_y = int((y2 - y1) * pad_frac)
    x1 = max(1, x1 - pad_x)
    y1 = max(1, y1 - pad_y)
    x2 = min(w_img - 1, x2 + pad_x)
    y2 = min(h_img - 1, y2 + pad_y)

    w = max(2, x2 - x1)
    h = max(2, y2 - y1)
    return (x1, y1, w, h), texto


def aplicar_correcao_gama(img, gamma=1.0):
    """Aplica correção gama (LUT) na imagem uint8; gamma=1.0 retorna sem alteração."""
    if img is None or abs(float(gamma) - 1.0) < 1e-3:
        return img
    g = max(0.05, float(gamma))
    inv_gamma = 1.0 / g
    lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def aplicar_region_filling(mask):
    """Preenche buracos internos fechados dos contornos externos (Region Filling)."""
    if mask is None:
        return None
    mask_u8 = np.where(mask > 0, 255, 0).astype(np.uint8)
    contornos, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return mask_u8
    preenchida = np.zeros_like(mask_u8)
    cv2.drawContours(preenchida, contornos, -1, 255, thickness=cv2.FILLED)
    return preenchida


def aplicar_morfologia(mask, operacao="Nenhuma", ksize=5, region_filling=False):
    """Aplica pós-processamento morfológico ('Nenhuma', 'Fechamento', 'Abertura', 'Fechamento + Abertura') e Region Filling opcional."""
    if mask is None:
        return None
    resultado = mask
    if operacao != "Nenhuma":
        k = _garantir_impar_minimo(ksize, minimo=3)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        if operacao == "Fechamento":
            resultado = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        elif operacao == "Abertura":
            resultado = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        elif operacao == "Fechamento + Abertura":
            fechada = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            resultado = cv2.morphologyEx(fechada, cv2.MORPH_OPEN, kernel)

    if region_filling:
        resultado = aplicar_region_filling(resultado)
    return resultado


def executar_pipeline_otsu(
    img_bgr,
    canal="GRAY",
    gamma=1.0,
    gauss_ksize=5,
    inverter_otsu=True,
    morfologia="Fechamento",
    morf_ksize=5,
):
    """Executa o pipeline completo (Canal -> Gama -> Gaussiano -> Otsu -> Morfologia) retornando cada etapa."""
    if img_bgr is None:
        return None
    canal_raw = _extrair_canal(img_bgr, canal)
    apos_gama = aplicar_correcao_gama(canal_raw, gamma=gamma)
    apos_gauss = _aplicar_prefiltro(apos_gama, tipo="Gaussiano", ksize=gauss_ksize)
    tipo_otsu = cv2.THRESH_BINARY_INV if inverter_otsu else cv2.THRESH_BINARY
    limiar, mask_otsu = cv2.threshold(apos_gauss, 0, 255, tipo_otsu + cv2.THRESH_OTSU)
    mask_final = aplicar_morfologia(mask_otsu, operacao=morfologia, ksize=morf_ksize)
    return {
        "canal_raw": canal_raw,
        "apos_gama": apos_gama,
        "apos_gauss": apos_gauss,
        "limiar_otsu": float(limiar),
        "mask_otsu": mask_otsu,
        "mask_final": mask_final,
    }


def _aplicar_prefiltro(img, tipo="Gaussiano", ksize=5):
    """Aplica pré-filtro ('Nenhum', 'Gaussiano', 'Mediana' ou 'Bilateral') na imagem."""
    k = _garantir_impar_minimo(ksize, minimo=1)
    if tipo == "Nenhum" or k <= 1:
        return img
    if tipo == "Mediana":
        return cv2.medianBlur(img, k)
    if tipo == "Bilateral":
        return cv2.bilateralFilter(img, k, 75, 75)
    return cv2.GaussianBlur(img, (k, k), 0)


def segmentar_roi(
    img_bgr,
    rect_xywh,
    metodo="Otsu",
    canal="GRAY",
    usar_gauss=False,
    gauss_ksize=5,
    usar_mediana=False,
    usar_bilateral=False,
    inverter_otsu=False,
    label="ROI",
):
    """
    Aplica Otsu, Limiarização Adaptativa ou Watershed apenas dentro da ROI definida por rect_xywh.
    Permite combinar múltiplos pré-filtros (Gaussiano, Mediana, Bilateral) somente na ROI.
    """
    if img_bgr is None:
        return None

    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = map(int, rect_xywh)
    x = max(1, min(x, w_img - 3))
    y = max(1, min(y, h_img - 3))
    w = max(2, min(w, w_img - x - 1))
    h = max(2, min(h, h_img - y - 1))

    img_proc = img_bgr.copy()
    roi_sub = img_proc[y : y + h, x : x + w]
    if usar_gauss:
        roi_sub = _aplicar_prefiltro(roi_sub, tipo="Gaussiano", ksize=gauss_ksize)
    if usar_mediana:
        roi_sub = _aplicar_prefiltro(roi_sub, tipo="Mediana", ksize=5)
    if usar_bilateral:
        roi_sub = _aplicar_prefiltro(roi_sub, tipo="Bilateral", ksize=9)
    img_proc[y : y + h, x : x + w] = roi_sub

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    bbox_vis = img_rgb.copy()
    cv2.rectangle(bbox_vis, (x, y), (x + w, y + h), (40, 220, 80), 2)

    roi_bgr = img_proc[y : y + h, x : x + w]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    roi_gray = _extrair_canal(roi_bgr, canal)

    tipo_otsu = cv2.THRESH_BINARY_INV if inverter_otsu else cv2.THRESH_BINARY
    if metodo == "Otsu":
        _, mask_roi = cv2.threshold(roi_gray, 0, 255, tipo_otsu + cv2.THRESH_OTSU)
    elif metodo == "Watershed":
        _, mask_otsu_roi = cv2.threshold(roi_gray, 0, 255, tipo_otsu + cv2.THRESH_OTSU)
        mask_roi = aplicar_watershed(roi_bgr, mask_otsu_roi)
    elif metodo == "GrabCut":
        mask_gc = aplicar_grabcut(img_proc, rect_xywh=(x, y, w, h), iter_count=3)
        mask_roi = mask_gc[y : y + h, x : x + w]
    else:
        mask_roi = cv2.adaptiveThreshold(
            roi_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, tipo_otsu, 21, 5
        )

    mask_full = np.zeros((h_img, w_img), dtype=np.uint8)
    mask_full[y : y + h, x : x + w] = mask_roi
    objeto_isolado = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_full)

    return {
        "bbox_vis": bbox_vis,
        "roi_crop": roi_rgb,
        "mask_resultado": mask_full,
        "objeto_isolado": objeto_isolado,
    }


if __name__ == "__main__":
    from processamento import gerar_histograma_canal, processar_imagem

    img_teste = Path(__file__).resolve().parents[1] / "testes" / "banana2.png"
    res = processar_imagem(str(img_teste))
    assert res is not None and "bgr" in res
    assert gerar_histograma_canal(res["h"], "Canal H", (200, 20, 200), 180).shape == (480, 800, 3)

    img_bgr = res["bgr"]
    for canal in ("GRAY", "R", "G", "B", "H", "S", "V"):
        seg = aplicar_segmentacao(img_bgr, canal=canal)
        assert seg["mask_otsu"].shape == img_bgr.shape[:2]
        assert seg["mask_adaptativa"].shape == img_bgr.shape[:2]
        assert seg["mask_watershed"].shape == img_bgr.shape[:2]

    rect, label = detectar_roi_yolo(img_bgr, padding_pct=10)
    roi_res = segmentar_roi(img_bgr, rect, metodo="Watershed", label=label)
    assert roi_res["mask_resultado"].shape == img_bgr.shape[:2] and np.any(roi_res["mask_resultado"] > 0)
    assert roi_res["roi_crop"].size > 0
    print(f"Self-check OK | {label} | ROI={rect}")
