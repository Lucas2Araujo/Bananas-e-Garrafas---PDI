"""
Sincronização Final 100% em Fechamento 5x5 + Region Filling:
1. Retreina dataset/modelos_demo/enxuto_13d_svm.pkl e dataset/modelo_pdi.pkl com morf_ksize=5
2. Valida carregamento e predição real
3. Calcula Anexo A (Duelo ROI em 5x5) e Anexo B (Ablação ChainDiff_7 em 5x5) -> resultados/anexos_5x5.json
4. Regera slide_bifurcacao_exemplos.png (Slide 13, sem watermark, máscara pós-5x5+Fill)
   e slide_chain_pratico.png (Slide 17, par onde garrafa tem mais passos retos 0° que banana curva)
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
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.core.caracteristicas import extrair_vetor_caracteristicas
from src.core.segmentacao import executar_pipeline_unificado
from src.core.validacao_metricas import extrair_dataset_pipeline, nomes_features
from src.esteira.presets import MODELO_PADRAO, _cfg_canal_v, carregar_modelo, treinar_presets_demo

OUT_JSON = RAIZ / "resultados" / "anexos_5x5.json"
GRAF_DIR = RAIZ / "resultados" / "graficos"

EXTRATORES_FULL = ("solidez", "compacidade", "aspect_ratio", "excentricidade", "chain_inv", "haralick", "lbp_roi", "hu")
FEATURES_13D = (
    "Solidez", "Har_Correl", "ChainDiff_2", "ChainDiff_1", "ChainDiff_0",
    "Compacidade", "LBP_2", "Hu_4", "Har_Contraste", "ChainDiff_7",
    "Hu_5", "LBP_6", "Hu_1",
)
FEATURES_12D = tuple(f for f in FEATURES_13D if f != "ChainDiff_7")

PET_BLUE = "#1E4E79"
BANANA_AMBER = "#C98A1A"
EMERALD = "#2E6F5E"
INK = "#1E242B"
MUTED = "#5A6572"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans"],
    "figure.facecolor": "#FAF8F2",
    "axes.facecolor": "#FFFFFF",
})


def _cfg(modo_roi: str = "YOLO + Fallback PDI") -> dict:
    c = _cfg_canal_v(filtro="Mediana", gamma=2.0, resize_max_lado=512, morf_ksize=5)
    c["modo_roi"] = modo_roi
    c["morfologia"] = "Fechamento"
    c["region_filling"] = True
    c["resize_pos"] = "antes_seg"
    return c


def _avaliar_svm(
    X: np.ndarray,
    y: np.ndarray,
    ious: np.ndarray,
    X_aug: np.ndarray | None = None,
    y_aug: np.ndarray | None = None,
    orig_idx: np.ndarray | None = None,
) -> dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, precs, rec_g, rec_b = [], [], [], []
    erros_total = 0
    for tr, va in skf.split(X, y):
        tr_ok = tr[ious[tr] >= 0.25]
        if len(tr_ok) < 20:
            tr_ok = tr
        X_tr, y_tr = X[tr_ok], y[tr_ok]
        if X_aug is not None and y_aug is not None and orig_idx is not None:
            m = np.isin(orig_idx, tr_ok)
            if np.any(m):
                X_tr = np.vstack([X_tr, X_aug[m]])
                y_tr = np.concatenate([y_tr, y_aug[m]])
        clf = Pipeline([("sc", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42))])
        clf.fit(X_tr, y_tr)
        p = clf.predict(X[va])
        erros_total += int((p != y[va]).sum())
        accs.append(accuracy_score(y[va], p) * 100.0)
        precs.append(precision_score(y[va], p, average="macro") * 100.0)
        rec_g.append(recall_score(y[va], p, pos_label=0) * 100.0)
        rec_b.append(recall_score(y[va], p, pos_label=1) * 100.0)

    return {
        "acc": round(float(np.mean(accs)), 2),
        "acc_std": round(float(np.std(accs)), 2),
        "prec": round(float(np.mean(precs)), 2),
        "rec_pet": round(float(np.mean(rec_g)), 2),
        "rec_ban": round(float(np.mean(rec_b)), 2),
        "erros_n": erros_total,
        "erros_pct": round(100.0 * erros_total / len(y), 2),
        "iou_all": round(float(np.mean(ious)), 4),
        "iou_pet": round(float(np.mean(ious[y == 0])), 4),
        "iou_ban": round(float(np.mean(ious[y == 1])), 4),
    }


def _pad_black(im: np.ndarray, size: int = 300) -> np.ndarray:
    h, w = im.shape[:2]
    sc = size / max(h, w)
    nh, nw = int(round(h * sc)), int(round(w * sc))
    r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    t = (size - nh) // 2
    b = size - nh - t
    l = (size - nw) // 2
    ri = size - nw - l
    val = (0, 0, 0) if r.ndim == 3 else 0
    return cv2.copyMakeBorder(r, t, b, l, ri, cv2.BORDER_CONSTANT, value=val)


def _pad_orig(im: np.ndarray, size: int = 300) -> np.ndarray:
    h, w = im.shape[:2]
    sc = size / max(h, w)
    nh, nw = int(round(h * sc)), int(round(w * sc))
    r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    t = (size - nh) // 2
    b = size - nh - t
    l = (size - nw) // 2
    ri = size - nw - l
    return cv2.copyMakeBorder(r, t, b, l, ri, cv2.BORDER_REPLICATE)


def regenerar_slide_13_bifurcacao():
    """Par limpo (000608.jpg PET + 002110.jpg Banana) com máscara pós-5x5+Fill preenchida (sem furinhos!)."""
    pet_p = RAIZ / "dataset" / "reciclavel" / "000608.jpg"
    ban_p = RAIZ / "dataset" / "organico" / "002110.jpg"
    cfg = _cfg()

    fig, axes = plt.subplots(2, 3, figsize=(9.8, 5.9), dpi=300)
    col_titles = ["1. Entrada (ROI Original)", "2. Ramo Forma (Máscara pós-5×5 + Fill)", "3. Ramo Textura (Cinza Mascarada)"]
    row_colors = [PET_BLUE, BANANA_AMBER]

    for row, (nome, cor, p) in enumerate([("Garrafa PET", PET_BLUE, pet_p), ("Banana", BANANA_AMBER, ban_p)]):
        img = cv2.imread(str(p))
        res = executar_pipeline_unificado(img, cfg)
        roi_rgb = cv2.cvtColor(res["roi_bgr_feat"], cv2.COLOR_BGR2RGB)
        mask = res["mask_feat"]
        # Usa preproc_roi mascarada ou gray mascarada alinhada à máscara
        gray = cv2.cvtColor(res["roi_bgr_feat"], cv2.COLOR_BGR2GRAY)
        tex = np.where(mask > 127, gray, 0).astype(np.uint8)
        ys, xs = np.where(mask > 127)
        y0, y1 = max(0, int(ys.min()) - 8), min(mask.shape[0], int(ys.max()) + 9)
        x0, x1 = max(0, int(xs.min()) - 8), min(mask.shape[1], int(xs.max()) + 9)

        panels = [
            (_pad_orig(roi_rgb, 300), False),
            (_pad_black(mask[y0:y1, x0:x1], 300), True),
            (_pad_black(tex[y0:y1, x0:x1], 300), True),
        ]
        for col, (im, is_gray) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray" if is_gray else None)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(cor)
                sp.set_linewidth(1.8)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9.8, color=INK, fontweight="bold", pad=7)
            if col == 0:
                ax.set_ylabel(nome, fontsize=10.2, color=cor, fontweight="bold", labelpad=8)

    plt.tight_layout(pad=0.8)
    out = GRAF_DIR / "slide_bifurcacao_exemplos.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} (PET={pet_p.name}, Ban={ban_p.name})")


def regenerar_slide_17_chain():
    """Escolhe uma garrafa bem alinhada (com ChainDiff_0 alto > banana curva) para comparação intuitiva no Slide 17."""
    cfg = _cfg()
    ban_p = RAIZ / "dataset" / "organico" / "002110.jpg"
    res_b = executar_pipeline_unificado(cv2.imread(str(ban_p)), cfg)
    vec_b = extrair_vetor_caracteristicas(res_b["roi_bgr_feat"], res_b["mask_feat"], extratores=("chain_inv",))

    best_pet = None
    for p in sorted((RAIZ / "dataset" / "reciclavel").glob("*.jpg"))[:60]:
        im = cv2.imread(str(p))
        if im is None:
            continue
        r = executar_pipeline_unificado(im, cfg)
        v = extrair_vetor_caracteristicas(r["roi_bgr_feat"], r["mask_feat"], extratores=("chain_inv",))
        # Queremos PET com passos retos ChainDiff_0 > Banana + boa separação
        diff0 = float(v[0] - vec_b[0])
        if diff0 > 0.03:
            if best_pet is None or diff0 > best_pet[0]:
                best_pet = (diff0, p, r, v)

    _, pet_p, res_p, vec_p = best_pet

    fig = plt.figure(figsize=(11.8, 5.1), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.45], wspace=0.26)

    for col, (tit, cor, res) in enumerate([
        (f"Garrafa PET ({pet_p.name})\nContorno pós-5×5 + Fill", PET_BLUE, res_p),
        (f"Banana ({ban_p.name})\nContorno pós-5×5 + Fill", BANANA_AMBER, res_b),
    ]):
        ax = fig.add_subplot(gs[0, col])
        mask = res["mask_feat"]
        rgb = cv2.cvtColor(res["roi_bgr_feat"], cv2.COLOR_BGR2RGB).copy()
        cnts, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cmax = max(cnts, key=cv2.contourArea)
        cv2.drawContours(rgb, [cmax], -1, (46, 111, 94), 4)
        ax.imshow(_pad_orig(rgb, 320))
        ax.set_title(tit, fontsize=9.6, color=cor, fontweight="bold", pad=6)
        ax.axis("off")

    # Gráfico de barras dos bins úteis (0°, +45°, -45°, +90°, -90°) para o par exibido
    ax_b = fig.add_subplot(gs[0, 2])
    bins_idx = [0, 1, 7, 2, 6]
    labels = ["0°\n(Reto)", "+45°\n(Suave)", "−45°\n(Suave)", "+90°\n(Quina)", "−90°\n(Quina)"]
    x = np.arange(len(labels))
    w = 0.36
    vp = [float(vec_p[i]) * 100.0 for i in bins_idx]
    vb = [float(vec_b[i]) * 100.0 for i in bins_idx]

    b1 = ax_b.bar(x - w / 2, vp, width=w, color=PET_BLUE, alpha=0.90, label=f"PET ({pet_p.name})")
    b2 = ax_b.bar(x + w / 2, vb, width=w, color=BANANA_AMBER, alpha=0.90, label=f"Banana ({ban_p.name})")
    ymax = max(max(vp), max(vb)) * 1.24
    ax_b.set_ylim(0, ymax)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if h >= 0.4:
                ax_b.text(b.get_x() + b.get_width() / 2, h + ymax * 0.02, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, color=INK, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=8.4)
    ax_b.set_ylabel("% dos giros no contorno", fontsize=9.0, color=INK)
    ax_b.set_title("Assinatura Chain Code Diferencial do Par Exibido", fontsize=9.8, color=INK, fontweight="bold", pad=8)
    ax_b.legend(loc="upper right", fontsize=8.4, frameon=True)
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.8)
    out = GRAF_DIR / "slide_chain_pratico.png"
    plt.savefig(out, dpi=300, facecolor="#FAF8F2", bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {out.name} (PET={pet_p.name}: 0°={vp[0]:.1f}% vs Ban={vb[0]:.1f}%)")


def main():
    t0 = time.perf_counter()

    # 1. Retreinar modelo oficial enxuto_13d_svm (atualiza ambos os .pkl!)
    print("=== 1/4 Retreinando enxuto_13d_svm + modelo_pdi.pkl com Fechamento 5x5 ===")
    resumo_treino = treinar_presets_demo(chaves=("enxuto_13d_svm",))
    print("Resumo treino:", resumo_treino["enxuto_13d_svm"])

    # Valida carga e inferência em uma imagem real
    modelo, extrs, cfg_loaded = carregar_modelo(MODELO_PADRAO)
    assert cfg_loaded["morf_ksize"] == 5, f"Esperado morf_ksize=5, veio {cfg_loaded['morf_ksize']}"
    im_test = cv2.imread(str(RAIZ / "dataset" / "reciclavel" / "002133.jpg"))
    r_test = executar_pipeline_unificado(im_test, cfg_loaded)
    feat_test = extrair_vetor_caracteristicas(r_test["roi_bgr_feat"], r_test["mask_feat"], extratores=extrs).reshape(1, -1)
    pred_test = int(modelo.predict(feat_test)[0])
    print(f"Validação modelo_pdi.pkl: morf_ksize={cfg_loaded['morf_ksize']}, pred(002133.jpg)={pred_test}")

    # 2. Anexo B (ablação ChainDiff_7 em 5x5) usando cache_base_5x5.npz
    print("\n=== 2/4 Calculando Anexo B (Ablação ChainDiff_7 em 5x5) ===")
    z = np.load("/tmp/cache_base_5x5.npz")
    X_all, y, ious = z["X_all"], z["y"], z["ious"]
    X_aug_all, y_aug, orig_idx = z["X_aug_all"], z["y_aug"], z["orig_idx"]
    fnames = nomes_features(EXTRATORES_FULL)
    idx_13 = [fnames.index(f) for f in FEATURES_13D]
    idx_12 = [fnames.index(f) for f in FEATURES_12D]

    anexo_b = {
        "13d_com_chain7_sem_aug": _avaliar_svm(X_all[:, idx_13], y, ious),
        "12d_sem_chain7_sem_aug": _avaliar_svm(X_all[:, idx_12], y, ious),
        "13d_com_chain7_com_aug": _avaliar_svm(X_all[:, idx_13], y, ious, X_aug_all[:, idx_13], y_aug, orig_idx),
        "12d_sem_chain7_com_aug": _avaliar_svm(X_all[:, idx_12], y, ious, X_aug_all[:, idx_12], y_aug, orig_idx),
    }
    for k, v in anexo_b.items():
        print(f"  {k}: Acc={v['acc']}% | Prec={v['prec']}% | Rec={v['rec_pet']}/{v['rec_ban']} | Err={v['erros_pct']}%")

    # 3. Anexo A (Duelo ROI em 5x5, c/ aug)
    print("\n=== 3/4 Calculando Anexo A (Duelo ROI em 5x5, c/ aug) ===")
    metas = json.loads(Path("/tmp/cache_base_5x5_meta.json").read_text(encoding="utf-8"))
    sample_imgs = [cv2.imread(m["caminho"]) for m in metas[::22][:24]]

    def _bench(modo_roi: str) -> float:
        cfg_m = _cfg(modo_roi)
        ts = time.perf_counter()
        for im in sample_imgs:
            executar_pipeline_unificado(im, cfg_m)
        return round((time.perf_counter() - ts) * 1000.0 / len(sample_imgs), 1)

    r_yolo = dict(anexo_b["13d_com_chain7_com_aug"])
    r_yolo["tempo_ms"] = _bench("YOLO + Fallback PDI")

    ds_pdi = extrair_dataset_pipeline(cfg_pipeline=_cfg("PDI Clássico"), extratores=EXTRATORES_FULL, n_aug=3)
    r_pdi = _avaliar_svm(
        np.asarray(ds_pdi["X_pipe"], float)[:, idx_13],
        np.asarray(ds_pdi["y"], int),
        np.asarray(ds_pdi["ious"], float),
        np.asarray(ds_pdi["X_pipe_aug"], float)[:, idx_13],
        np.asarray(ds_pdi["y_aug"], int),
        np.asarray(ds_pdi["orig_idx_aug"], int),
    )
    r_pdi["tempo_ms"] = _bench("PDI Clássico")

    ds_sem = extrair_dataset_pipeline(cfg_pipeline=_cfg("Sem ROI"), extratores=EXTRATORES_FULL, n_aug=3)
    r_sem = _avaliar_svm(
        np.asarray(ds_sem["X_pipe"], float)[:, idx_13],
        np.asarray(ds_sem["y"], int),
        np.asarray(ds_sem["ious"], float),
        np.asarray(ds_sem["X_pipe_aug"], float)[:, idx_13],
        np.asarray(ds_sem["y_aug"], int),
        np.asarray(ds_sem["orig_idx_aug"], int),
    )
    r_sem["tempo_ms"] = _bench("Sem ROI")

    anexo_a = {
        "YOLO + Fallback Clássico": r_yolo,
        "100% Fallback PDI Clássico": r_pdi,
        "Sem ROI (Imagem Inteira)": r_sem,
    }
    for k, v in anexo_a.items():
        print(f"  {k}: IoU={v['iou_all']} (PET={v['iou_pet']}, Ban={v['iou_ban']}) | Acc={v['acc']}% | Tempo={v['tempo_ms']} ms")

    # 4. Polimentos visuais Slides 13 e 17
    print("\n=== 4/4 Regerando figuras polidas (Slides 13 e 17) ===")
    regenerar_slide_13_bifurcacao()
    regenerar_slide_17_chain()

    out = {"modelo_5x5_validado": resumo_treino["enxuto_13d_svm"], "anexo_a_5x5": anexo_a, "anexo_b_5x5": anexo_b}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nCONCLUÍDO em {time.perf_counter() - t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
