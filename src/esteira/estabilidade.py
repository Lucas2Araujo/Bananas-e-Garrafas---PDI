"""Inferência frame-a-frame e controlador de estabilidade temporal para a Esteira PDI."""

from collections import deque
import cv2
import numpy as np

from src.core.caracteristicas import extrair_vetor_caracteristicas
from src.core.segmentacao import executar_pipeline_unificado
from src.esteira.yolo_onnx import detectar_roi_yolo_onnx


def _roi_caixa_fixa(frame_bgr: np.ndarray, margem_frac: float = 0.15) -> tuple[int, int, int, int]:
    h, w = frame_bgr.shape[:2]
    x = int(w * margem_frac)
    y = int(h * margem_frac)
    rw = max(4, w - 2 * x)
    rh = max(4, h - 2 * y)
    return (x, y, rw, rh)


def validar_objeto_esteira(
    res: dict,
    modo_roi: str,
    std_min: float = 18.0,
    area_min_rel: float = 0.03,
    area_max_rel: float = 0.80,
    borda_frac_min: float = 0.15,
    max_bordas_tocadas: int = 2,
) -> tuple[bool, str]:
    """
    Gate pré-classificação para diferenciar objeto real de esteira vazia / ruído de fundo.
    Retorna (eh_valido, motivo_rejeicao).
    """
    if modo_roi == "yolo" and not str(res.get("label_roi", "")).startswith("YOLO:"):
        return False, "SEM DETECCAO YOLO"
    if modo_roi == "onnx" and not str(res.get("label_roi", "")).startswith("ONNX-INT8:"):
        # Se ONNX não detectou, permite fallback PDI apenas se houver contraste forte
        pass

    mask_f = res["mask_feat"]
    roi_f = res["roi_bgr_feat"]
    if mask_f is None or mask_f.size == 0 or roi_f is None or roi_f.size == 0:
        return False, "ESTEIRA VAZIA"

    gray_roi = cv2.cvtColor(roi_f, cv2.COLOR_BGR2GRAY) if roi_f.ndim == 3 else roi_f
    if float(gray_roi.std()) < std_min:
        return False, "SEM CONTRASTE"

    mask_u8 = np.where(mask_f > 0, 255, 0).astype(np.uint8)
    contornos, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return False, "ESTEIRA VAZIA"
    maior = max(contornos, key=cv2.contourArea)
    area_rel = float(cv2.contourArea(maior)) / float(max(mask_u8.size, 1))
    if area_rel < area_min_rel:
        return False, "OBJETO PEQUENO"
    if area_rel > area_max_rel:
        return False, "FUNDO/AREA EXCESSIVA"

    if modo_roi != "yolo":
        mask_cam = res.get("mask_final", mask_u8)
        bordas = [
            float((mask_cam[0, :] > 0).mean()),
            float((mask_cam[-1, :] > 0).mean()),
            float((mask_cam[:, 0] > 0).mean()),
            float((mask_cam[:, -1] > 0).mean()),
        ]
        tocadas = sum(1 for frac in bordas if frac >= borda_frac_min)
        if tocadas > max_bordas_tocadas:
            return False, "FUNDO/BORDAS"

    return True, "OK"


def processar_frame(
    frame_bgr: np.ndarray,
    modelo,
    extratores: tuple[str, ...],
    cfg_base: dict,
    modo_roi: str,
):
    cfg = {
        "modo_roi": "PDI Clássico",
        "padding_roi": 10,
        "canal": "V",
        "gamma": 1.5,
        "filtro": "Gaussiano",
        "filtro_ksize": 5,
        "ordem_preproc": "filtro_gamma",
        "metodo_seg": "Otsu",
        "orientacao": "Auto (Bordas)",
        "morfologia": "Fechamento",
        "morf_ksize": 5,
        "region_filling": True,
        "resize_max_lado": 256,
        "resize_pos": "antes_seg",
    }
    cfg.update({k: v for k, v in cfg_base.items() if k in cfg})

    if modo_roi == "yolo":
        cfg["modo_roi"] = "YOLO + Fallback PDI"
    elif modo_roi == "onnx":
        det = detectar_roi_yolo_onnx(frame_bgr, padding_pct=int(cfg.get("padding_roi", 10)))
        if det is not None:
            rect_o, lbl_o = det
            cfg["modo_roi"] = "PDI Clássico"
            cfg["rect_roi_forcado"] = rect_o
            cfg["label_roi_forcado"] = lbl_o
        else:
            cfg["modo_roi"] = "PDI Clássico"
    elif modo_roi == "sem_roi":
        cfg["modo_roi"] = "Sem ROI"
    elif modo_roi == "caixa_fixa":
        cfg["modo_roi"] = "PDI Clássico"
        cfg["rect_roi_forcado"] = _roi_caixa_fixa(frame_bgr)
        cfg["label_roi_forcado"] = "Caixa Fixa (Esteira)"
    else:  # "pdi"
        cfg["modo_roi"] = "PDI Clássico"

    res = executar_pipeline_unificado(frame_bgr, **cfg)
    valido, motivo = validar_objeto_esteira(res, modo_roi)
    if not valido:
        return res, None, motivo

    x = extrair_vetor_caracteristicas(res["roi_bgr_feat"], res["mask_feat"], extratores=extratores).reshape(1, -1)
    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(x)[0]
    else:
        pred = int(modelo.predict(x)[0])
        probs = np.array([1.0, 0.0]) if pred == 0 else np.array([0.0, 1.0])
    return res, probs, "OK"


class ControladorEstabilidadeEsteira:
    """
    Controlador temporal compartilhado entre o Plano B OpenCV, a Aba Esteira e o Modo Apresentação:
      - Gate de movimento entre frames consecutivos (evita falsos positivos ao mexer câmera/mão)
      - Gate espacial (validar_objeto_esteira)
      - Votação temporal (mínimo 4 de 5 frames na mesma classe) + confiança >= 70% + margem >= 25%
    """

    def __init__(
        self,
        janela: int = 5,
        votos_min: int = 4,
        conf_min: float = 0.70,
        margem_min: float = 0.25,
        limiar_movimento: float = 10.0,
    ):
        self.janela = max(1, int(janela))
        self.votos_min = min(self.janela, max(1, int(votos_min)))
        self.conf_min = float(conf_min)
        self.margem_min = float(margem_min)
        self.limiar_movimento = float(limiar_movimento)
        self.historico: deque[np.ndarray] = deque(maxlen=self.janela)
        self._frame_gray_ant: np.ndarray | None = None

    def reset(self):
        self.historico.clear()
        self._frame_gray_ant = None

    def _detectar_movimento(self, frame_bgr: np.ndarray) -> bool:
        peq = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._frame_gray_ant is None:
            self._frame_gray_ant = gray
            return False
        diff = float(np.mean(np.abs(gray - self._frame_gray_ant)))
        self._frame_gray_ant = gray
        return diff > self.limiar_movimento

    def atualizar(
        self,
        frame_bgr: np.ndarray,
        modelo,
        extratores: tuple[str, ...],
        cfg_base: dict,
        modo_roi: str,
    ) -> tuple[dict, str, str, tuple[int, int, int]]:
        em_movimento = self._detectar_movimento(frame_bgr)
        res, probs, motivo = processar_frame(frame_bgr, modelo, extratores, cfg_base, modo_roi)

        if em_movimento:
            self.historico.clear()
            return res, "WAIT", "AGUARDANDO - MOVIMENTO DETECTADO", (60, 70, 85)

        if probs is None:
            self.historico.clear()
            return res, "WAIT", f"ESTEIRA PRONTA - {motivo}", (60, 70, 85)

        self.historico.append(probs)
        if len(self.historico) < self.votos_min:
            return res, "WAIT", f"ESTABILIZANDO ({len(self.historico)}/{self.votos_min})...", (90, 90, 90)

        p_med = np.mean(self.historico, axis=0)
        pred = int(np.argmax(p_med))
        conf_val = float(p_med[pred])
        conf_pct = int(round(conf_val * 100.0))
        margem = float(abs(p_med[1] - p_med[0]))
        votos = sum(1 for p in self.historico if int(np.argmax(p)) == pred)

        if votos < self.votos_min or conf_val < self.conf_min or margem < self.margem_min:
            return res, "WAIT", f"BAIXA CONFIANCA ({conf_pct}% | margem {int(margem*100)}%)", (90, 90, 90)

        if pred == 1:
            return res, f"B:{conf_pct}", f"BANANA (ORGANICO) - {conf_pct}%  |  PROXIMA ->", (20, 130, 210)
        return res, f"G:{conf_pct}", f"GARRAFA (RECICLAVEL) - {conf_pct}%  |  PROXIMA ->", (185, 95, 25)
