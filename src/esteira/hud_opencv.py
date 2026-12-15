"""HUD leve e responsivo em OpenCV para o modo Plano B / Intel Atom (sem PySide6)."""

from __future__ import annotations

import unicodedata
import cv2
import numpy as np

LARGURA_HUD = 880
ALTURA_HUD = 560
LARGURA_SIDEBAR = 276
ALTURA_BANNER = 84


def texto_ascii_cv2(texto: str) -> str:
    """Converte texto UTF-8 para ASCII limpo para evitar '???' no cv2.putText."""
    t = texto.replace("—", "-").replace("–", "-").replace("➜", "->").replace("→", "->")
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii").strip()


def _ajustar_texto(
    texto: str,
    largura_max: int,
    escala: float = 0.50,
    espessura: int = 1,
    fonte: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> str:
    """Trunca texto com '...' caso ultrapasse largura_max em pixels."""
    limpo = texto_ascii_cv2(texto)
    if not limpo:
        return ""
    (tw, _), _ = cv2.getTextSize(limpo, fonte, escala, espessura)
    if tw <= largura_max:
        return limpo
    sufixo = "..."
    while len(limpo) > 1:
        limpo = limpo[:-1]
        (tw, _), _ = cv2.getTextSize(limpo + sufixo, fonte, escala, espessura)
        if tw <= largura_max:
            return limpo + sufixo
    return limpo


def _desenhar_botao_sidebar(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    titulo: str,
    subtitulo: str,
    cor_acento: tuple[int, int, int],
    hover: bool = False,
    ativo: bool = False,
) -> None:
    if ativo:
        cor_fundo = tuple(min(255, int(c * 0.55 + 35)) for c in cor_acento)
    elif hover:
        cor_fundo = (56, 68, 88)
    else:
        cor_fundo = (38, 47, 63)

    cor_borda = (180, 195, 215) if hover else (66, 78, 98)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), cor_fundo, -1)
    cv2.rectangle(canvas, (x1, y1), (x1 + 6, y2), cor_acento, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), cor_borda, 1)

    larg_txt = max(20, (x2 - x1) - 22)
    t1 = _ajustar_texto(titulo, larg_txt, escala=0.50, espessura=1)
    t2 = _ajustar_texto(subtitulo, larg_txt, escala=0.42, espessura=1)

    if t2:
        cv2.putText(canvas, t1, (x1 + 14, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 248, 252), 1, cv2.LINE_AA)
        cv2.putText(canvas, t2, (x1 + 14, y1 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (186, 200, 220), 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, t1, (x1 + 14, y1 + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 248, 252), 1, cv2.LINE_AA)


def desenhar_painel(
    frame_bgr: np.ndarray,
    res: dict,
    cmd_atual: str,
    texto_status: str,
    cor_banner: tuple[int, int, int],
    fps: float,
    esp_ok: bool,
    botoes_topo: list[tuple] | None = None,
    esp_canal: str | None = None,
    mouse_pos: tuple[int, int] = (-1, -1),
    acao_flash: str | None = None,
    info_extra: str = "",
) -> tuple[np.ndarray, list[tuple[str, int, int, int, int]]]:
    """
    Monta painel fixo 880x560 (vídeo à esquerda, controles espaçados à direita e status embaixo).
    Retorna (imagem_bgr, hitboxes) onde cada hitbox é (acao, x1, y1, x2, y2) em coordenadas 1:1.
    """
    area_vid_w = LARGURA_HUD - LARGURA_SIDEBAR
    area_vid_h = ALTURA_HUD - ALTURA_BANNER

    canvas = np.full((ALTURA_HUD, LARGURA_HUD, 3), (18, 23, 32), dtype=np.uint8)

    # 1) Área de vídeo (letterbox mantendo proporção dentro de 604x476)
    vis = res["roi_vis"]
    vh, vw = vis.shape[:2]
    pad = 10
    disp_max_w = area_vid_w - 2 * pad
    disp_max_h = area_vid_h - 2 * pad
    escala = min(disp_max_w / max(vw, 1), disp_max_h / max(vh, 1))
    nw = max(1, int(round(vw * escala)))
    nh = max(1, int(round(vh * escala)))
    interp = cv2.INTER_NEAREST if escala >= 1.5 else cv2.INTER_AREA
    vis_red = cv2.resize(vis, (nw, nh), interpolation=interp)

    ox = (area_vid_w - nw) // 2
    oy = (area_vid_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = vis_red
    cv2.rectangle(canvas, (ox - 1, oy - 1), (ox + nw, oy + nh), (55, 68, 88), 1)

    # Mini-máscara segmentada no canto superior direito do vídeo
    mask_bgr = cv2.cvtColor(res["mask_final"], cv2.COLOR_GRAY2BGR)
    mw = 132
    mh = max(60, min(110, int(round(mw * (vh / max(vw, 1))))))
    mini = cv2.resize(mask_bgr, (mw, mh), interpolation=cv2.INTER_NEAREST)
    mx1 = ox + nw - mw - 10
    my1 = oy + 10
    if mx1 > ox and my1 + mh < oy + nh:
        canvas[my1 : my1 + mh, mx1 : mx1 + mw] = mini
        cv2.rectangle(canvas, (mx1, my1), (mx1 + mw, my1 + mh), (235, 240, 248), 2)
        cv2.rectangle(canvas, (mx1, my1), (mx1 + 74, my1 + 17), (18, 23, 32), -1)
        cv2.putText(canvas, "MASCARA", (mx1 + 5, my1 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 230, 245), 1, cv2.LINE_AA)

    # Pill de FPS no canto superior esquerdo do vídeo
    fps_txt = f"{fps:4.1f} FPS"
    cv2.rectangle(canvas, (ox + 8, oy + 8), (ox + 104, oy + 32), (18, 23, 32), -1)
    cv2.rectangle(canvas, (ox + 8, oy + 8), (ox + 104, oy + 32), (66, 78, 98), 1)
    cv2.putText(canvas, fps_txt, (ox + 16, oy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (134, 239, 172), 1, cv2.LINE_AA)

    # 2) Sidebar direita com botões espaçados (zero sobreposição de texto)
    sx = area_vid_w
    canvas[0:area_vid_h, sx:LARGURA_HUD] = (26, 33, 46)
    cv2.line(canvas, (sx, 0), (sx, area_vid_h), (55, 68, 88), 1)

    cv2.putText(canvas, "ESTEIRA PDI - CONTROLES", (sx + 14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Clique nos botoes ou use atalhos", (sx + 14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (148, 163, 184), 1, cv2.LINE_AA)

    hitboxes: list[tuple[str, int, int, int, int]] = []
    if botoes_topo:
        y_cur = 56
        n_btn = len(botoes_topo)
        if n_btn >= 7:
            btn_h = 46
            gap = 7
        else:
            btn_h = 48
            gap = 10
        bx1 = sx + 14
        bx2 = LARGURA_HUD - 14
        mx, my = mouse_pos
        for item in botoes_topo:
            if len(item) == 4:
                acao, titulo, subtitulo, cor_b = item
            else:
                acao, titulo, cor_b = item
                subtitulo = ""
            by1 = y_cur
            by2 = min(area_vid_h - 32, by1 + btn_h)
            em_hover = bx1 <= mx <= bx2 and by1 <= my <= by2
            _desenhar_botao_sidebar(
                canvas,
                bx1,
                by1,
                bx2,
                by2,
                titulo=titulo,
                subtitulo=subtitulo,
                cor_acento=cor_b,
                hover=em_hover,
                ativo=(acao == acao_flash),
            )
            hitboxes.append((acao, bx1, by1, bx2, by2))
            y_cur = by2 + gap

    if info_extra:
        rodape = _ajustar_texto(info_extra, LARGURA_SIDEBAR - 28, escala=0.38, espessura=1)
        cv2.putText(canvas, rodape, (sx + 14, area_vid_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (148, 163, 184), 1, cv2.LINE_AA)

    # 3) Banner inferior de status
    by = area_vid_h
    canvas[by:ALTURA_HUD, 0:LARGURA_HUD] = cor_banner
    cv2.line(canvas, (0, by), (LARGURA_HUD, by), (220, 228, 240), 1)

    status_limpo = _ajustar_texto(texto_status, LARGURA_HUD - 32, escala=0.78, espessura=2)
    cv2.putText(canvas, status_limpo, (16, by + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)

    esp_txt = f"ESP: {esp_canal}" if esp_canal else ("ESP: CONECTADA" if esp_ok else "ESP: SIMULADOR")
    sub = _ajustar_texto(
        f"CMD: {cmd_atual:<6}  |  ROI: {res['label_roi']}  |  {esp_txt}",
        LARGURA_HUD - 32,
        escala=0.46,
        espessura=1,
    )
    cv2.putText(canvas, sub, (16, by + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (238, 242, 248), 1, cv2.LINE_AA)

    return canvas, hitboxes
