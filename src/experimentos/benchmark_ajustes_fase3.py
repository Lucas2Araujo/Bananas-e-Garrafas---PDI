"""
Rodada de Ajustes da Fase 3:
  A. YOLO sozinho (sem fallback -> imagem inteira quando falha) vs. YOLO + Fallback PDI (IoU, F1, Recall)
  B. Varredura de Resize: 256, 384, 512, 768 px (antes_seg) no dataset limpo (n=569)
  C. Seleção enxuta Top 15 features (100% clássicas) na melhor resolução
  D. Figuras 14 (Gama bimodal estilo livro-texto) e 15 (Morfologia 21x21 vs 5x5 + Region Filling com ganho visual claro)
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.caracteristicas import extrair_forma_invariante
from src.core.segmentacao import detectar_roi_yolo, executar_pipeline_unificado
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.core.validar_segmentacao import calcular_iou_dice
from src.esteira.presets import PRESETS_DEMO, _cfg_canal_v
from src.experimentos.benchmark_apresentacao_enxuto import (
    EXTS_CLASSICOS,
    _avaliar_cv_completo,
    _indices_para_extratores,
)

OUT_JSON = RAIZ / "resultados" / "benchmark_ajustes_fase3.json"
OUT_GRAF = RAIZ / "resultados" / "graficos"


def _construir_caches_roi():
    """Roda YOLO uma vez por imagem e monta 2 caches: com fallback e sem fallback (imagem inteira)."""
    cache_com_fb = {}
    cache_sem_fb = {}
    for sub in ("reciclavel", "organico"):
        img_dir = RAIZ / "dataset" / sub
        mask_dir = RAIZ / "dataset" / "masks" / sub
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            if not (mask_dir / f"{img_path.stem}.png").exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            rect, lbl = detectar_roi_yolo(img, padding_pct=10, espaco_yolo="BGR")
            chave = f"{img_path}|YOLO + Fallback PDI|10"
            cache_com_fb[chave] = (rect, lbl)
            if "fallback" in lbl.lower():
                cache_sem_fb[chave] = ((0, 0, w, h), "Sem ROI (YOLO falhou)")
            else:
                cache_sem_fb[chave] = (rect, lbl)
    return cache_com_fb, cache_sem_fb


def _gerar_figura_14_bimodal():
    """Busca imagem onde gamma=2.0 cria histograma mais bimodal e melhora claramente o IoU."""
    melhor = None
    melhor_score = -1.0
    for sub in ("reciclavel", "organico"):
        for p_img in sorted((RAIZ / "dataset" / sub).glob("*.jpg"))[:90]:
            p_gt = RAIZ / "dataset" / "masks" / sub / f"{p_img.stem}.png"
            if not p_gt.exists():
                continue
            im = cv2.imread(str(p_img))
            gt = cv2.imread(str(p_gt), cv2.IMREAD_GRAYSCALE)
            if im is None or gt is None:
                continue
            r1 = executar_pipeline_unificado(im, **_cfg_canal_v("Mediana", 1.0))
            r2 = executar_pipeline_unificado(im, **_cfg_canal_v("Mediana", 2.0))
            i1, _ = calcular_iou_dice(r1["mask_final"], gt)
            i2, _ = calcular_iou_dice(r2["mask_final"], gt)
            ganho = i2 - i1
            if i2 < 0.85 or ganho < 0.08:
                continue
            # Mede quão bimodal é o histograma pós-gama (dois picos separados de cada lado do Otsu)
            v2 = r2["preproc_roi"]
            t2, _ = cv2.threshold(v2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            hist, _ = np.histogram(v2.ravel(), bins=64, range=(0, 256))
            b_t = int(np.clip(t2 / 4, 4, 60))
            pico_esq = hist[:b_t].max()
            pico_dir = hist[b_t:].max()
            vale = max(1, hist[max(0, b_t - 2) : min(64, b_t + 3)].min())
            bimodal = min(pico_esq, pico_dir) / (max(pico_esq, pico_dir) + 1e-6) * (min(pico_esq, pico_dir) / vale)
            score = ganho * 2.0 + min(bimodal, 5.0) * 0.15
            if score > melhor_score:
                melhor_score = score
                melhor = (f"{sub}/{p_img.name}", r1, r2, i1, i2, t2)

    if melhor is None:
        return None
    nome, r1, r2, i1, i2, t2 = melhor
    v1 = r1["preproc_roi"]
    v2 = r2["preproc_roi"]
    t1, _ = cv2.threshold(v1, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), dpi=210)
    plt.subplots_adjust(top=0.88, bottom=0.08, left=0.04, right=0.98, hspace=0.34, wspace=0.18)
    for row, (lbl, v_ch, t_o, m_f, iou, cor) in enumerate(
        [
            ("Sem Gama (γ = 1.0)", v1, t1, r1["mask_final"], i1, "#64748b"),
            ("Com Expansão Gama (γ = 2.0)", v2, t2, r2["mask_final"], i2, "#2563eb"),
        ]
    ):
        axes[row, 0].imshow(v_ch, cmap="gray")
        axes[row, 0].set_title(f"{lbl} — Canal V (ROI)", fontsize=10, fontweight="bold", color=cor)
        axes[row, 0].set_xticks([]); axes[row, 0].set_yticks([])

        axes[row, 1].hist(v_ch.ravel(), bins=64, range=(0, 255), color=cor, alpha=0.78)
        axes[row, 1].axvline(t_o, color="#dc2626", ls="--", lw=2.2, label=f"Limiar Otsu = {t_o:.0f}")
        axes[row, 1].set_title(f"Histograma + Otsu ({lbl})", fontsize=10, fontweight="bold")
        axes[row, 1].legend(fontsize=8.5)
        axes[row, 1].grid(alpha=0.25)

        axes[row, 2].imshow(m_f, cmap="gray")
        axes[row, 2].set_title(f"Máscara Final | IoU = {iou:.3f}", fontsize=10, fontweight="bold", color=cor)
        axes[row, 2].set_xticks([]); axes[row, 2].set_yticks([])

    fig.suptitle(f"Justificativa Visual: Expansão Gama Criando Separação Bimodal ({nome})", fontsize=13, fontweight="bold", y=0.96)
    plt.savefig(OUT_GRAF / "14_efeito_gama_histograma.png", dpi=210)
    plt.close(fig)
    return {"imagem": nome, "iou_g1": round(i1, 3), "iou_g2": round(i2, 3)}


def _gerar_figura_15_morfologia_clara():
    """Busca exemplo onde 5x5 + Region Filling vence claramente 21x21 (sem Fill) visualmente e em IoU."""
    melhor = None
    melhor_ganho = -1.0
    for sub in ("organico", "reciclavel"):
        for p_img in sorted((RAIZ / "dataset" / sub).glob("*.jpg"))[:120]:
            p_gt = RAIZ / "dataset" / "masks" / sub / f"{p_img.stem}.png"
            if not p_gt.exists():
                continue
            im = cv2.imread(str(p_img))
            gt = cv2.imread(str(p_gt), cv2.IMREAD_GRAYSCALE)
            if im is None or gt is None:
                continue
            c_old = _cfg_canal_v("Mediana", 2.0)
            c_old["morf_ksize"] = 21
            c_old["region_filling"] = False
            r_old = executar_pipeline_unificado(im, **c_old)

            c_new = _cfg_canal_v("Mediana", 2.0)
            c_new["morf_ksize"] = 5
            c_new["region_filling"] = True
            r_new = executar_pipeline_unificado(im, **c_new)

            i_old, _ = calcular_iou_dice(r_old["mask_final"], gt)
            i_new, _ = calcular_iou_dice(r_new["mask_final"], gt)
            ganho = i_new - i_old
            if i_new > 0.85 and ganho > melhor_ganho:
                melhor_ganho = ganho
                melhor = (f"{sub}/{p_img.name}", r_old, r_new, i_old, i_new)
                if ganho > 0.08:
                    break

    if melhor is None:
        return None
    nome, r_old, r_new, i_old, i_new = melhor
    f_old = extrair_forma_invariante(r_old["mask_feat"])
    f_new = extrair_forma_invariante(r_new["mask_feat"])

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), dpi=210)
    plt.subplots_adjust(top=0.80, bottom=0.16, left=0.04, right=0.98, wspace=0.18)

    axes[0].imshow(cv2.cvtColor(r_new["roi_bgr_feat"], cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"ROI Original ({nome})", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks([]); axes[0].set_yticks([])

    axes[1].imshow(r_old["mask_feat"], cmap="gray")
    axes[1].set_title(f"Antigo: Fechamento 21×21 (sem Fill)\nIoU = {i_old:.3f}", fontsize=10.5, fontweight="bold", color="#dc2626")
    axes[1].set_xlabel(f"Solidez={f_old['solidez']:.3f} | Comp={f_old['compacidade']:.1f}\n(deforma silhueta / deixa buracos grandes)", fontsize=8.8)
    axes[1].set_xticks([]); axes[1].set_yticks([])

    axes[2].imshow(r_new["mask_feat"], cmap="gray")
    axes[2].set_title(f"Novo: Fechamento 5×5 + Region Filling\nIoU = {i_new:.3f}", fontsize=10.5, fontweight="bold", color="#15803d")
    axes[2].set_xlabel(f"Solidez={f_new['solidez']:.3f} | Comp={f_new['compacidade']:.1f}\n(silhueta fiel + buracos internos preenchidos!)", fontsize=8.8)
    axes[2].set_xticks([]); axes[2].set_yticks([])

    fig.suptitle("Justificativa Visual: Fechamento Pesado (21×21) vs. Fechamento Leve (5×5) + Region Filling", fontsize=13, fontweight="bold", y=0.95)
    plt.savefig(OUT_GRAF / "15_morfologia_21_vs_5_regionfill.png", dpi=210)
    plt.close(fig)
    return {"imagem": nome, "iou_21": round(i_old, 3), "iou_5_fill": round(i_new, 3)}


def main():
    t0 = time.perf_counter()
    print("=== RODADA DE AJUSTES DA FASE 3 (Dataset Limpo: sem 002146 e 000611 de reciclavel) ===")
    cache_com_fb, cache_sem_fb = _construir_caches_roi()
    print(f"ROIs cacheadas: {len(cache_com_fb)} imagens.")

    # A) YOLO sozinho (sem fallback) vs YOLO + Fallback PDI (usando Clássico 1 e Clássico 2, n_aug=0 rápido)
    print("\n[A] Duelo: YOLO Sozinho (Sem Fallback) vs. YOLO + Fallback PDI (IoU, F1, Recall)...")
    res_yolo_duelo = []
    for modo_nome, cache_use in (("YOLO + Fallback PDI", cache_com_fb), ("YOLO Sozinho (Sem Fallback)", cache_sem_fb)):
        ds_med = extrair_dataset_pipeline(_cfg_canal_v("Mediana", 2.0), extratores=EXTS_CLASSICOS, roi_cache=cache_use, n_aug=0)
        y = ds_med["y"]
        ious = np.array(ds_med["ious"], dtype=np.float32)

        # Clássico 1 (GLCM+Hu+Forma, SVM)
        exts_c1 = tuple(PRESETS_DEMO["classico_glcm_hu_svm"]["extratores"])
        id1 = _indices_para_extratores(exts_c1, EXTS_CLASSICOS)
        ev1 = _avaliar_cv_completo(ds_med["X_pipe"][:, id1], y, ious, "svm", nomes_features(exts_c1))
        ev1.pop("oof_pred"); ev1.pop("oof_prob_true")

        # Clássico 2 (Forma+LBP, RF)
        exts_c2 = tuple(PRESETS_DEMO["classico_forma_lbp_rf"]["extratores"])
        id2 = _indices_para_extratores(exts_c2, EXTS_CLASSICOS)
        ev2 = _avaliar_cv_completo(ds_med["X_pipe"][:, id2], y, ious, "rf", nomes_features(exts_c2))
        ev2.pop("oof_pred"); ev2.pop("oof_prob_true")

        item = {
            "modo": modo_nome,
            "iou_global": round(float(ious.mean()), 4),
            "iou_garrafa": round(float(ious[y == 0].mean()), 4),
            "iou_banana": round(float(ious[y == 1].mean()), 4),
            "classico1_svm": ev1,
            "classico2_rf": ev2,
        }
        res_yolo_duelo.append(item)
        print(
            f"  {modo_nome:28s} | IoU={item['iou_global']:.4f} (G:{item['iou_garrafa']:.3f}/B:{item['iou_banana']:.3f}) | "
            f"Cláss.1 SVM F1={ev1['f1_mean']:.2f}% (Err={ev1['erros']}) | Cláss.2 RF F1={ev2['f1_mean']:.2f}% (Err={ev2['erros']})"
        )

    # B) Varredura de Resize: 256, 384, 512, 768 px (antes_seg) no dataset limpo
    print("\n[B] Varredura de Resize (256, 384, 512, 768 px, antes_seg)...")
    res_resize = []
    ds_por_lado = {}
    for lado in (256, 384, 512, 768):
        cfg = _cfg_canal_v("Mediana", 2.0)
        cfg["resize_max_lado"] = lado
        cfg["resize_pos"] = "antes_seg"
        ds = extrair_dataset_pipeline(cfg, extratores=EXTS_CLASSICOS, roi_cache=cache_com_fb, n_aug=0)
        ds_por_lado[lado] = ds
        y = ds["y"]
        ious = np.array(ds["ious"], dtype=np.float32)

        exts_c1 = tuple(PRESETS_DEMO["classico_glcm_hu_svm"]["extratores"])
        exts_c2 = tuple(PRESETS_DEMO["classico_forma_lbp_rf"]["extratores"])
        ev1 = _avaliar_cv_completo(ds["X_pipe"][:, _indices_para_extratores(exts_c1, EXTS_CLASSICOS)], y, ious, "svm", nomes_features(exts_c1))
        ev2 = _avaliar_cv_completo(ds["X_pipe"][:, _indices_para_extratores(exts_c2, EXTS_CLASSICOS)], y, ious, "rf", nomes_features(exts_c2))
        ev1.pop("oof_pred"); ev1.pop("oof_prob_true")
        ev2.pop("oof_pred"); ev2.pop("oof_prob_true")

        item = {
            "resize_px": lado,
            "iou_global": round(float(ious.mean()), 4),
            "tempo_ms": round(float(np.mean(ds["tempos_ms"])), 2),
            "classico1_svm_f1": ev1["f1_mean"],
            "classico1_svm_err": ev1["erros"],
            "classico2_rf_f1": ev2["f1_mean"],
            "classico2_rf_err": ev2["erros"],
        }
        res_resize.append(item)
        print(
            f"  {lado:3d} px | IoU={item['iou_global']:.4f} | {item['tempo_ms']:5.1f} ms/img | "
            f"Cláss.1 SVM={ev1['f1_mean']:.2f}% (Err={ev1['erros']}) | Cláss.2 RF={ev2['f1_mean']:.2f}% (Err={ev2['erros']})"
        )

    # C) Top 15 features 100% clássicas em 512 px (SVM e RF)
    print("\n[C] Seleção Top 15 features 100% clássicas em 512 px (dataset limpo, n=569)...")
    ds_512 = ds_por_lado[512]
    nomes_cls = nomes_features(EXTS_CLASSICOS)
    ious_512 = np.array(ds_512["ious"], dtype=np.float32)
    top15_svm = _avaliar_cv_completo(ds_512["X_pipe"], ds_512["y"], ious_512, "svm", nomes_cls, top_k=15)
    top15_rf = _avaliar_cv_completo(ds_512["X_pipe"], ds_512["y"], ious_512, "rf", nomes_cls, top_k=15)
    top15_svm.pop("oof_pred"); top15_svm.pop("oof_prob_true")
    top15_rf.pop("oof_pred"); top15_rf.pop("oof_prob_true")
    print(f"  Top 15 (512px) SVM: F1={top15_svm['f1_mean']:.2f}% ± {top15_svm['f1_std']:.2f} | Rec={top15_svm['recall_macro']:.2f}% | Err={top15_svm['erros']}")
    print(f"  Top 15 (512px) RF : F1={top15_rf['f1_mean']:.2f}% ± {top15_rf['f1_std']:.2f} | Rec={top15_rf['recall_macro']:.2f}% | Err={top15_rf['erros']}")
    print("  15 features consenso:", [f"{n}({c}/5)" for n, c in top15_svm["top_feats_consenso"]])

    # D) Figuras 14 e 15 aprimoradas
    print("\n[D] Gerando Figuras 14 (Gama bimodal) e 15 (Morfologia 21x21 vs 5x5+Fill clara)...")
    info_14 = _gerar_figura_14_bimodal()
    info_15 = _gerar_figura_15_morfologia_clara()
    print("  Fig 14:", info_14)
    print("  Fig 15:", info_15)

    payload = {
        "n_imagens_limpo": int(len(ds_512["y"])),
        "tempo_s": round(time.perf_counter() - t0, 1),
        "duelo_yolo_fallback": res_yolo_duelo,
        "varredura_resize": res_resize,
        "top15_512px_svm": top15_svm,
        "top15_512px_rf": top15_rf,
        "fig14": info_14,
        "fig15": info_15,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nConcluído em {payload['tempo_s']}s! Salvo em {OUT_JSON}")


if __name__ == "__main__":
    main()
