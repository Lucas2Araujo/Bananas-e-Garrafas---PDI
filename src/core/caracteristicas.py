import cv2
import numpy as np
from skimage.feature import hog as skimage_hog


_FREEMAN_DIRS = {
    (1, 0): 0,
    (1, -1): 1,
    (0, -1): 2,
    (-1, -1): 3,
    (-1, 0): 4,
    (-1, 1): 5,
    (0, 1): 6,
    (1, 1): 7,
}


def aplicar_bifurcacao(img_bgr, mask_binaria):
    """
    Bifurcação crucial do pipeline:
      - Forma: usa diretamente a máscara binária.
      - Textura: aplica bitwise_and sobre a imagem em escala de cinza.
    """
    if img_bgr is None or mask_binaria is None:
        return None

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_u8 = np.where(mask_binaria > 0, 255, 0).astype(np.uint8)
    textura_gray = cv2.bitwise_and(img_gray, img_gray, mask=mask_u8)

    return {
        "img_gray": img_gray,
        "entrada_forma": mask_u8,
        "entrada_textura": textura_gray,
    }


def extrair_momentos_hu(mask_binaria):
    """Calcula os 7 Momentos invariantes de Hu (brutos e em escala logarítmica)."""
    mask_u8 = np.where(mask_binaria > 0, 255, 0).astype(np.uint8)
    momentos = cv2.moments(mask_u8)
    hu = cv2.HuMoments(momentos).flatten()
    hu_log = [float(-np.sign(h) * np.log10(abs(h))) if h != 0 else 0.0 for h in hu]
    return {
        "brutos": [float(h) for h in hu],
        "log": hu_log,
    }


def _desenhar_histograma_barras(valores, labels, titulo, cor=(50, 140, 220), largura=640, altura=320):
    """Desenha um gráfico de barras simples em RGB."""
    canvas = np.full((altura, largura, 3), 250, dtype=np.uint8)
    m_esq, m_dir, m_sup, m_inf = 50, 20, 45, 40
    pw = largura - m_esq - m_dir
    ph = altura - m_sup - m_inf

    cv2.rectangle(canvas, (m_esq, m_sup), (m_esq + pw, m_sup + ph), (240, 243, 247), -1)
    cv2.putText(canvas, titulo, (m_esq, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)

    n = len(valores)
    if n == 0:
        return canvas

    max_v = float(max(valores)) if max(valores) > 0 else 1.0
    step = pw / n
    bar_w = max(2, int(step * 0.7))

    for i, val in enumerate(valores):
        x1 = int(m_esq + i * step + (step - bar_w) / 2)
        x2 = x1 + bar_w
        h_bar = int((val / max_v) * (ph - 10))
        y1 = m_sup + ph - h_bar
        y2 = m_sup + ph
        cv2.rectangle(canvas, (x1, y1), (x2, y2), cor, -1)
        if labels and i < len(labels):
            cv2.putText(canvas, str(labels[i]), (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)

    return canvas


def extrair_codigo_cadeia(mask_binaria):
    """Extrai o Código de Cadeia de Freeman (8 direções) do maior contorno externo."""
    mask_u8 = np.where(mask_binaria > 0, 255, 0).astype(np.uint8)
    contornos, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    h, w = mask_u8.shape
    img_contorno = np.zeros((h, w, 3), dtype=np.uint8)

    if not contornos:
        img_hist = _desenhar_histograma_barras([0] * 8, list(range(8)), "Codigo de Cadeia (8 direcoes)")
        return {
            "sequencia": [],
            "histograma": [0] * 8,
            "img_contorno": img_contorno,
            "img_histograma": img_hist,
        }

    maior = max(contornos, key=cv2.contourArea)
    pts = maior.reshape(-1, 2)
    cv2.drawContours(img_contorno, [maior], -1, (40, 220, 120), 2)
    if len(pts) > 0:
        cv2.circle(img_contorno, tuple(pts[0]), 5, (255, 80, 80), -1)

    sequencia = []
    hist = [0] * 8
    for i in range(len(pts)):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        dx = int(np.clip(p2[0] - p1[0], -1, 1))
        dy = int(np.clip(p2[1] - p1[1], -1, 1))
        codigo = _FREEMAN_DIRS.get((dx, dy))
        if codigo is not None:
            sequencia.append(codigo)
            hist[codigo] += 1

    img_hist = _desenhar_histograma_barras(hist, [f"D{i}" for i in range(8)], "Histograma - Codigo de Cadeia (Freeman 8-dir)")
    return {
        "sequencia": sequencia,
        "histograma": hist,
        "img_contorno": img_contorno,
        "img_histograma": img_hist,
    }


def extrair_lbp(img_gray_mascarada, mask_binaria):
    """Calcula Local Binary Patterns (P=8, R=1) vetorizado sobre os pixels da máscara."""
    img = img_gray_mascarada.astype(np.int16)
    padded = np.pad(img, 1, mode="edge")
    centro = padded[1:-1, 1:-1]

    vizinhos = [
        padded[0:-2, 0:-2],  # NW
        padded[0:-2, 1:-1],  # N
        padded[0:-2, 2:],    # NE
        padded[1:-1, 2:],    # E
        padded[2:, 2:],      # SE
        padded[2:, 1:-1],    # S
        padded[2:, 0:-2],    # SW
        padded[1:-1, 0:-2],  # W
    ]

    lbp = np.zeros_like(centro, dtype=np.uint8)
    for bit, viz in enumerate(vizinhos):
        lbp |= ((viz >= centro).astype(np.uint8) << bit)

    mask_bool = mask_binaria > 0
    lbp_mascarado = np.where(mask_bool, lbp, 0).astype(np.uint8)

    if np.any(mask_bool):
        hist, _ = np.histogram(lbp_mascarado[mask_bool], bins=256, range=(0, 256))
        hist_norm = hist.astype(np.float64) / float(hist.sum())
    else:
        hist_norm = np.zeros(256, dtype=np.float64)

    # Agrupa em 16 bins para visualização limpa no gráfico de barras
    hist_16 = hist_norm.reshape(16, 16).sum(axis=1).tolist()
    img_hist = _desenhar_histograma_barras(
        hist_16,
        [f"{i*16}" for i in range(16)],
        "Histograma LBP (16 faixas de 0-255)",
        cor=(180, 90, 220),
    )

    mapa_rgb = cv2.cvtColor(cv2.applyColorMap(lbp_mascarado, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    mapa_rgb[~mask_bool] = 0

    return {
        "mapa_lbp": mapa_rgb,
        "histograma": hist_norm.tolist(),
        "img_histograma": img_hist,
    }


def _metricas_haralick_de_matriz(glcm, i_idx, j_idx, diff):
    """Calcula os 6 descritores clássicos de Haralick a partir de uma matriz GLCM normalizada."""
    contraste = float(np.sum(glcm * (diff ** 2)))
    dissimilaridade = float(np.sum(glcm * np.abs(diff)))
    homogeneidade = float(np.sum(glcm / (1.0 + diff ** 2)))
    asm = float(np.sum(glcm ** 2))
    energia = float(np.sqrt(asm))

    mu_i = float(np.sum(i_idx * glcm))
    mu_j = float(np.sum(j_idx * glcm))
    sigma_i = float(np.sqrt(np.sum(glcm * ((i_idx - mu_i) ** 2))))
    sigma_j = float(np.sqrt(np.sum(glcm * ((j_idx - mu_j) ** 2))))
    if sigma_i > 1e-12 and sigma_j > 1e-12:
        correlacao = float(np.sum(glcm * (i_idx - mu_i) * (j_idx - mu_j)) / (sigma_i * sigma_j))
    else:
        correlacao = 0.0

    return {
        "Contraste": contraste,
        "Dissimilaridade": dissimilaridade,
        "Homogeneidade": homogeneidade,
        "Energia": energia,
        "ASM": asm,
        "Correlacao": correlacao,
    }


def extrair_haralick_glcm(img_gray_mascarada, mask_binaria, niveis=16):
    """
    Calcula a matriz GLCM simétrica (d=1, quantizada em `niveis` níveis, filtrando apenas
    pares onde `mask > 0`) nas 4 direções principais (0°, 45°, 90° e 135°) para invariância
    à rotação. As métricas de Haralick e o heatmap são obtidos pela média entre as 4 direções.
    """
    mask_bool = mask_binaria > 0
    q = (img_gray_mascarada.astype(np.int32) * niveis) // 256
    q = np.clip(q, 0, niveis - 1)

    # 4 direções principais (d=1): 0° (E), 45° (NE), 90° (S), 135° (SE)
    direcoes = [
        (mask_bool[:, :-1], mask_bool[:, 1:], q[:, :-1], q[:, 1:]),       # 0°
        (mask_bool[1:, :-1], mask_bool[:-1, 1:], q[1:, :-1], q[:-1, 1:]), # 45°
        (mask_bool[:-1, :], mask_bool[1:, :], q[:-1, :], q[1:, :]),       # 90°
        (mask_bool[:-1, :-1], mask_bool[1:, 1:], q[:-1, :-1], q[1:, 1:]), # 135°
    ]

    i_idx, j_idx = np.indices((niveis, niveis))
    diff = i_idx - j_idx

    glcms_dirs = []
    metricas_dirs = []

    for m1, m2, q1, q2 in direcoes:
        glcm_dir = np.zeros((niveis, niveis), dtype=np.float64)
        validos = m1 & m2
        if np.any(validos):
            p1 = q1[validos]
            p2 = q2[validos]
            np.add.at(glcm_dir, (p1, p2), 1.0)
            np.add.at(glcm_dir, (p2, p1), 1.0)
            total = glcm_dir.sum()
            if total > 0:
                glcm_dir /= total
        glcms_dirs.append(glcm_dir)
        metricas_dirs.append(_metricas_haralick_de_matriz(glcm_dir, i_idx, j_idx, diff))

    glcm_media = np.mean(glcms_dirs, axis=0)
    chaves = ("Contraste", "Dissimilaridade", "Homogeneidade", "Energia", "ASM", "Correlacao")
    metricas_media = {
        k: float(np.mean([md[k] for md in metricas_dirs]))
        for k in chaves
    }

    # Renderiza heatmap a partir da matriz GLCM média (4 direções)
    glcm_max = float(glcm_media.max())
    if glcm_max > 0:
        norm_img = np.uint8((glcm_media / glcm_max) * 255)
    else:
        norm_img = np.zeros((niveis, niveis), dtype=np.uint8)
    heatmap = cv2.resize(norm_img, (320, 320), interpolation=cv2.INTER_NEAREST)
    heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(heatmap, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)

    return {
        "glcm": glcm_media,
        "metricas": metricas_media,
        "img_heatmap": heatmap_rgb,
    }


def extrair_todas_caracteristicas(img_bgr, mask_binaria):
    """Executa o pipeline completo de bifurcação e extração de forma e textura."""
    bif = aplicar_bifurcacao(img_bgr, mask_binaria)
    if bif is None:
        return None

    hu = extrair_momentos_hu(bif["entrada_forma"])
    cadeia = extrair_codigo_cadeia(bif["entrada_forma"])
    lbp = extrair_lbp(bif["entrada_textura"], bif["entrada_forma"])
    haralick = extrair_haralick_glcm(bif["entrada_textura"], bif["entrada_forma"])

    return {
        "bifurcacao": bif,
        "hu": hu,
        "cadeia": cadeia,
        "lbp": lbp,
        "haralick": haralick,
    }


def _lbp_uniforme_10bins(img_gray_mascarada, mask_binaria):
    """Calcula histograma LBP uniforme invariante à rotação (P=8, R=1 -> 10 bins), soma = 1."""
    h, w = img_gray_mascarada.shape
    if h < 3 or w < 3:
        return np.zeros(10, dtype=np.float32)

    centro = img_gray_mascarada[1:-1, 1:-1]
    deslocamentos = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    ]
    bits = np.stack(
        [(img_gray_mascarada[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx] >= centro).astype(np.uint8)
         for dy, dx in deslocamentos],
        axis=-1,
    )
    transicoes = np.sum(bits != np.roll(bits, -1, axis=-1), axis=-1)
    codigos = np.where(transicoes <= 2, np.sum(bits, axis=-1), 9)

    mask_bool = mask_binaria[1:-1, 1:-1] > 0
    if not np.any(mask_bool):
        return np.zeros(10, dtype=np.float32)

    hist, _ = np.histogram(codigos[mask_bool], bins=10, range=(0, 10))
    hist = hist.astype(np.float32)
    soma = hist.sum()
    return hist / soma if soma > 0 else hist


def extrair_forma_invariante(mask_binaria):
    """
    Descritores de forma invariantes à escala e rotação (Pipeline C):
      - ChainDiff_0..7: histograma normalizado da 1ª diferença do Código de Cadeia (8 bins, soma = 1)
      - Compacidade: P^2 / A (usando perímetro e área do maior contorno)
      - Solidez: Area / Area_ConvexHull (via cv2.convexHull)
      - AspectRatio_MinRect: min(w, h) / max(w, h) do retângulo mínimo rotacionado (cv2.minAreaRect)
    Retorna vetor float32 de 11 dimensões e dicionário detalhado.
    """
    mask_u8 = np.where(mask_binaria > 0, 255, 0).astype(np.uint8)
    contornos, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:
        zeros = np.zeros(11, dtype=np.float32)
        return {
            "vetor": zeros,
            "hist_diff": np.zeros(8, dtype=np.float32),
            "compacidade": 0.0,
            "solidez": 0.0,
            "aspect_ratio": 0.0,
        }

    maior = max(contornos, key=cv2.contourArea)
    pts = maior.reshape(-1, 2)

    seq = []
    for i in range(len(pts)):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        dx = int(np.clip(p2[0] - p1[0], -1, 1))
        dy = int(np.clip(p2[1] - p1[1], -1, 1))
        codigo = _FREEMAN_DIRS.get((dx, dy))
        if codigo is not None:
            seq.append(codigo)

    if len(seq) > 1:
        seq_arr = np.asarray(seq, dtype=np.int32)
        diff1 = (np.roll(seq_arr, -1) - seq_arr) % 8
        hist_diff, _ = np.histogram(diff1, bins=8, range=(0, 8))
        hist_diff = hist_diff.astype(np.float32)
        soma = hist_diff.sum()
        if soma > 0:
            hist_diff /= soma
    else:
        hist_diff = np.zeros(8, dtype=np.float32)

    area = float(cv2.contourArea(maior))
    perimetro = float(cv2.arcLength(maior, True))
    compacidade = (perimetro ** 2) / area if area > 0 else 0.0

    hull = cv2.convexHull(maior)
    area_hull = float(cv2.contourArea(hull))
    solidez = area / area_hull if area_hull > 0 else 0.0

    _, (rw, rh), _ = cv2.minAreaRect(maior)
    maior_lado = max(float(rw), float(rh))
    menor_lado = min(float(rw), float(rh))
    aspect_ratio = menor_lado / maior_lado if maior_lado > 0 else 0.0

    vetor = np.concatenate([
        hist_diff,
        np.array([compacidade, solidez, aspect_ratio], dtype=np.float32),
    ]).astype(np.float32)

    return {
        "vetor": vetor,
        "hist_diff": hist_diff,
        "compacidade": compacidade,
        "solidez": solidez,
        "aspect_ratio": aspect_ratio,
        "perimetro": perimetro,
        "area": area,
        "area_hull": area_hull,
        "contorno": maior,
        "hull": hull,
        "min_rect": cv2.minAreaRect(maior),
    }


def gerar_visualizacao_forma_invariante(mask_binaria):
    """
    Gera imagem didática (BGR) sobre a máscara binária destacando:
      - Máscara preenchida (cinza claro)
      - Região vazia do Casco Convexo (vermelho translúcido) -> explica Solidez
      - Contorno externo (verde) -> explica Perímetro / Compacidade / ChainDiff
      - Casco Convexo / convexHull (vermelho)
      - Retângulo mínimo rotacionado / minAreaRect (azul) -> explica Aspect Ratio
    Retorna (img_bgr, dict_metricas, img_hist_diff_rgb).
    """
    info = extrair_forma_invariante(mask_binaria)
    mask_u8 = np.where(mask_binaria > 0, 255, 0).astype(np.uint8)
    h, w = mask_u8.shape

    # Garante canvas legível (min ~360px no maior lado) para desenho limpo de linhas e legenda
    escala = max(1.0, 360.0 / max(h, w, 1))
    nh, nw = int(round(h * escala)), int(round(w * escala))
    mask_vis = cv2.resize(mask_u8, (nw, nh), interpolation=cv2.INTER_NEAREST)

    canvas = np.full((nh, nw, 3), 24, dtype=np.uint8)
    canvas[mask_vis > 0] = (210, 218, 226)

    if "contorno" in info and info["contorno"] is not None:
        cont_s = np.round(info["contorno"].astype(np.float32) * escala).astype(np.int32)
        hull_s = np.round(info["hull"].astype(np.float32) * escala).astype(np.int32)

        # Destaca a concavidade (área do hull que NÃO é objeto) em vermelho translúcido
        hull_mask = np.zeros((nh, nw), dtype=np.uint8)
        cv2.drawContours(hull_mask, [hull_s], -1, 255, thickness=cv2.FILLED)
        concav = (hull_mask > 0) & (mask_vis == 0)
        overlay = canvas.copy()
        overlay[concav] = (60, 60, 235)  # BGR vermelho
        cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)

        # Retângulo mínimo rotacionado (azul)
        (cx, cy), (rw, rh), ang = info["min_rect"]
        rect_s = ((cx * escala, cy * escala), (rw * escala, rh * escala), ang)
        box = np.int32(np.round(cv2.boxPoints(rect_s)))
        cv2.drawContours(canvas, [box], 0, (235, 130, 30), 2, cv2.LINE_AA)

        # Casco Convexo (vermelho) e Contorno Externo (verde)
        cv2.drawContours(canvas, [hull_s], -1, (50, 65, 240), 2, cv2.LINE_AA)
        cv2.drawContours(canvas, [cont_s], -1, (60, 210, 80), 2, cv2.LINE_AA)

    # Barra superior de legenda
    barra = np.full((34, nw, 3), 15, dtype=np.uint8)
    cv2.putText(barra, "Verde: Contorno  |  Vermelho: ConvexHull (Solidez)  |  Azul: minAreaRect (Aspect)",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 235, 240), 1, cv2.LINE_AA)
    canvas_final = np.vstack([barra, canvas])

    img_hist_diff = _desenhar_histograma_barras(
        info["hist_diff"].tolist(),
        [f"d{i}" for i in range(8)],
        "ChainDiff (1a Diferenca Invariante - 8 bins)",
        cor=(37, 99, 235),
    )
    return canvas_final, info, img_hist_diff


def gerar_histograma_lbp_10bins(img_bgr, mask_binaria, sem_bitwise_previo=True):
    """Gera gráfico de barras (RGB) do LBP uniforme invariante à rotação (10 bins)."""
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_u8 = np.where(mask_binaria > 0, 255, 0).astype(np.uint8)
    src = img_gray if sem_bitwise_previo else cv2.bitwise_and(img_gray, img_gray, mask=mask_u8)
    hist10 = _lbp_uniforme_10bins(src, mask_u8)
    titulo = "LBP Uniforme 10 bins (ROI intacta, mask > 0)" if sem_bitwise_previo else "LBP Uniforme 10 bins (legado bitwise_and)"
    img_hist = _desenhar_histograma_barras(
        hist10.tolist(),
        [f"B{i}" for i in range(10)],
        titulo,
        cor=(147, 51, 234),
    )
    return hist10, img_hist


def extrair_excentricidade(mask_binaria) -> float:
    """
    Calcula a excentricidade [0, 1] do maior contorno externo via cv2.fitEllipse
    (com fallback para momentos centrais quando há menos de 5 pontos).
    """
    mask_u8 = np.where(mask_binaria > 0, 255, 0).astype(np.uint8)
    contornos, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:
        return 0.0
    maior = max(contornos, key=cv2.contourArea)
    if len(maior) >= 5:
        try:
            _, (d1, d2), _ = cv2.fitEllipse(maior)
            a = max(float(d1), float(d2)) / 2.0
            b = min(float(d1), float(d2)) / 2.0
            if a > 1e-6:
                ratio_sq = min(1.0, (b / a) ** 2)
                return float(np.sqrt(max(0.0, 1.0 - ratio_sq)))
        except cv2.error:
            pass

    m = cv2.moments(maior)
    if m["m00"] <= 1e-6:
        return 0.0
    mu20, mu02, mu11 = m["mu20"], m["mu02"], m["mu11"]
    comum = np.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * (mu11 ** 2)))
    lam1 = (mu20 + mu02 + comum) / 2.0
    lam2 = max(0.0, (mu20 + mu02 - comum) / 2.0)
    if lam1 <= 1e-8:
        return 0.0
    return float(np.clip(np.sqrt(max(0.0, 1.0 - lam2 / lam1)), 0.0, 1.0))


def extrair_descritores_fourier(mask_binaria, n_descritores: int = 12) -> np.ndarray:
    """
    Extrai Descritores de Fourier invariantes à translação (DC=0), rotação (|F_k|)
    e escala (divisão por |F_1|) a partir do contorno externo z = x + jy.
    Retorna as primeiras `n_descritores` frequências não-triviais (k = 2 .. n_descritores + 1).
    """
    mask_u8 = np.where(mask_binaria > 0, 255, 0).astype(np.uint8)
    contornos, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contornos:
        return np.zeros(n_descritores, dtype=np.float32)

    maior = max(contornos, key=cv2.contourArea)
    pts = maior.reshape(-1, 2).astype(np.float64)
    if len(pts) < 4:
        return np.zeros(n_descritores, dtype=np.float32)

    z = pts[:, 0] + 1j * pts[:, 1]
    F = np.fft.fft(z)
    F[0] = 0.0  # Invariância à translação
    mag = np.abs(F)

    denom = float(mag[1]) if len(mag) > 1 and mag[1] > 1e-8 else float(np.max(mag[1:]))
    if denom <= 1e-8:
        return np.zeros(n_descritores, dtype=np.float32)

    mag_norm = mag / denom
    # k=0 é 0 e k=1 é 1.0; seleciona frequências de baixa ordem k=2..n_descritores+1
    # (combinando harmônicas positivas k e negativas N-k para capturar simetria/curvatura)
    vetor = np.zeros(n_descritores, dtype=np.float32)
    n_pts = len(mag_norm)
    for idx in range(n_descritores):
        k = idx + 2
        if k < n_pts:
            vetor[idx] = float(mag_norm[k])
    return vetor


def extrair_hog(
    img_gray: np.ndarray,
    resize_shape: tuple[int, int] = (64, 64),
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (16, 16),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """
    Calcula Histogram of Oriented Gradients (HOG) sobre a ROI em tons de cinza redimensionada.
    Para 64x64, cell=16x16, block=2x2, orientations=9 -> 324 dimensões.
    """
    if img_gray is None or img_gray.size == 0:
        return np.zeros(324, dtype=np.float32)
    h, w = img_gray.shape[:2]
    interp = cv2.INTER_AREA if (h > resize_shape[0] or w > resize_shape[1]) else cv2.INTER_LINEAR
    roi_res = cv2.resize(img_gray, resize_shape, interpolation=interp)
    feat = skimage_hog(
        roi_res,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return np.asarray(feat, dtype=np.float32)


def extrair_gabor(
    img_gray: np.ndarray,
    mask_binaria: np.ndarray,
    orientacoes_graus: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0),
    frequencias: tuple[float, ...] = (0.10, 0.25),
) -> np.ndarray:
    """
    Aplica banco leve de filtros de Gabor (4 orientações x 2 frequências = 8 filtros em quadratura)
    sobre a ROI em cinza e extrai média e desvio padrão da magnitude apenas onde mask > 0 (16 dims).
    """
    n_filtros = len(orientacoes_graus) * len(frequencias)
    if img_gray is None or mask_binaria is None or img_gray.size == 0:
        return np.zeros(n_filtros * 2, dtype=np.float32)

    mask_bool = mask_binaria > 0
    if not np.any(mask_bool):
        return np.zeros(n_filtros * 2, dtype=np.float32)

    gray_f = img_gray.astype(np.float32) / 255.0
    feats = []
    for freq in frequencias:
        lambd = 1.0 / max(freq, 1e-4)
        sigma = 0.56 * lambd
        ksize = max(7, int(round(sigma * 3.0)) * 2 + 1)
        ksize = min(ksize, 31)
        for ang in orientacoes_graus:
            theta = np.deg2rad(ang)
            k_real = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, 0.5, 0.0, ktype=cv2.CV_32F)
            k_imag = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, 0.5, np.pi / 2.0, ktype=cv2.CV_32F)
            r_real = cv2.filter2D(gray_f, cv2.CV_32F, k_real)
            r_imag = cv2.filter2D(gray_f, cv2.CV_32F, k_imag)
            mag = np.sqrt(r_real * r_real + r_imag * r_imag)
            vals = mag[mask_bool]
            feats.append(float(np.mean(vals)))
            feats.append(float(np.std(vals)))
    return np.array(feats, dtype=np.float32)


def extrair_hu_invariante(mask_binaria) -> dict:
    """
    Versão enriquecida dos Momentos de Hu (11 dimensões invariantes à escala e rotação):
      - 7 Momentos de Hu em escala logarítmica
      - Compacidade (P² / A)
      - Solidez (Área / Área ConvexHull)
      - AspectRatio do minAreaRect (min/max)
      - Excentricidade [0, 1]
    """
    hu_log = extrair_momentos_hu(mask_binaria)["log"]
    forma = extrair_forma_invariante(mask_binaria)
    exc = extrair_excentricidade(mask_binaria)
    vetor = np.array(
        list(hu_log) + [forma["compacidade"], forma["solidez"], forma["aspect_ratio"], exc],
        dtype=np.float32,
    )
    return {
        "vetor": vetor,
        "hu_log": hu_log,
        "compacidade": forma["compacidade"],
        "solidez": forma["solidez"],
        "aspect_ratio": forma["aspect_ratio"],
        "excentricidade": exc,
    }


def extrair_chain_invariante(mask_binaria) -> np.ndarray:
    """Extrai somente o histograma normalizado (8 dims) da 1ª diferença do Código de Cadeia de Freeman."""
    return extrair_forma_invariante(mask_binaria)["hist_diff"].astype(np.float32)


def extrair_metricas_geometricas(mask_binaria) -> dict:
    """Extrai métricas geométricas escalares invariantes individuais: compacidade, solidez, aspect_ratio e excentricidade."""
    forma = extrair_forma_invariante(mask_binaria)
    return {
        "compacidade": float(forma["compacidade"]),
        "solidez": float(forma["solidez"]),
        "aspect_ratio": float(forma["aspect_ratio"]),
        "excentricidade": float(extrair_excentricidade(mask_binaria)),
    }


def extrair_vetor_caracteristicas(img_bgr, mask_binaria, extratores=("chain", "lbp")):
    """
    Retorna vetor fixo concatenando os extratores selecionados:
      - "chain": 8 dirs + 8 diff1 + 3 escalares (19 dims) — legado/controle
      - "forma_inv": 8 diff1 + Compacidade (P²/A) + Solidez + AspectRatio minAreaRect (11 dims) — Pipeline C
      - "excentricidade": Excentricidade da elipse/momentos do maior contorno (1 dim)
      - "fourier": 12 Descritores de Fourier invariantes à translação/escala/rotação (12 dims)
      - "lbp": LBP uniforme 10 bins sobre imagem já mascarada com bitwise_and (10 dims) — legado/controle
      - "lbp_roi": LBP uniforme 10 bins sobre ROI cinza intacta filtrando mask > 0 no histograma (10 dims) — Pipeline C
      - "hu": 7 Momentos de Hu em escala log (7 dims)
      - "haralick": 4 propriedades GLCM (4 dims)
      - "hog": Histogram of Oriented Gradients sobre ROI cinza 64x64 (324 dims)
      - "gabor": Banco de 8 filtros de Gabor (4 orientações x 2 frequências), média+dp em mask > 0 (16 dims)
    """
    bif = aplicar_bifurcacao(img_bgr, mask_binaria)
    partes = []
    if bif is None:
        dims = {
            "chain": 19,
            "chain_inv": 8,
            "compacidade": 1,
            "solidez": 1,
            "aspect_ratio": 1,
            "forma_inv": 11,
            "excentricidade": 1,
            "fourier": 12,
            "lbp": 10,
            "lbp_roi": 10,
            "hu": 7,
            "hu_inv": 11,
            "haralick": 4,
            "hog": 324,
            "gabor": 16,
        }
        return np.zeros(sum(dims[e] for e in extratores), dtype=np.float32)

    if "chain" in extratores:
        cadeia = extrair_codigo_cadeia(bif["entrada_forma"])
        seq = cadeia["sequencia"]

        hist_dir = np.array(cadeia["histograma"], dtype=np.float32)
        if hist_dir.sum() > 0:
            hist_dir /= hist_dir.sum()

        if len(seq) > 1:
            seq_arr = np.asarray(seq, dtype=np.int32)
            diff1 = (np.roll(seq_arr, -1) - seq_arr) % 8
            hist_diff, _ = np.histogram(diff1, bins=8, range=(0, 8))
            hist_diff = hist_diff.astype(np.float32)
            if hist_diff.sum() > 0:
                hist_diff /= hist_diff.sum()
        else:
            hist_diff = np.zeros(8, dtype=np.float32)

        comprimento = float(len(seq))
        area = float(np.count_nonzero(bif["entrada_forma"]))
        razao_pa = comprimento / area if area > 0 else 0.0
        compacidade = (comprimento ** 2) / (4.0 * np.pi * area) if area > 0 else 0.0
        partes.extend([hist_dir, hist_diff, np.array([comprimento, razao_pa, compacidade], dtype=np.float32)])

    forma_cache = None
    if any(e in extratores for e in ("forma_inv", "chain_inv", "compacidade", "solidez", "aspect_ratio")):
        forma_cache = extrair_forma_invariante(bif["entrada_forma"])

    if "forma_inv" in extratores:
        partes.append(forma_cache["vetor"])

    if "chain_inv" in extratores:
        partes.append(forma_cache["hist_diff"].astype(np.float32))

    if "compacidade" in extratores:
        partes.append(np.array([forma_cache["compacidade"]], dtype=np.float32))

    if "solidez" in extratores:
        partes.append(np.array([forma_cache["solidez"]], dtype=np.float32))

    if "aspect_ratio" in extratores:
        partes.append(np.array([forma_cache["aspect_ratio"]], dtype=np.float32))

    if "excentricidade" in extratores:
        partes.append(np.array([extrair_excentricidade(bif["entrada_forma"])], dtype=np.float32))

    if "fourier" in extratores:
        partes.append(extrair_descritores_fourier(bif["entrada_forma"], n_descritores=12))

    if "lbp" in extratores:
        partes.append(_lbp_uniforme_10bins(bif["entrada_textura"], bif["entrada_forma"]))

    if "lbp_roi" in extratores:
        partes.append(_lbp_uniforme_10bins(bif["img_gray"], bif["entrada_forma"]))

    if "hu" in extratores:
        hu_log = extrair_momentos_hu(bif["entrada_forma"])["log"]
        partes.append(np.array(hu_log, dtype=np.float32))

    if "hu_inv" in extratores:
        partes.append(extrair_hu_invariante(bif["entrada_forma"])["vetor"])

    if "haralick" in extratores:
        m = extrair_haralick_glcm(bif["entrada_textura"], bif["entrada_forma"])["metricas"]
        partes.append(np.array([m["Contraste"], m["Homogeneidade"], m["Energia"], m["Correlacao"]], dtype=np.float32))

    if "hog" in extratores:
        partes.append(extrair_hog(bif["img_gray"]))

    if "gabor" in extratores:
        partes.append(extrair_gabor(bif["img_gray"], bif["entrada_forma"]))

    return np.concatenate(partes).astype(np.float32) if partes else np.zeros(0, dtype=np.float32)
