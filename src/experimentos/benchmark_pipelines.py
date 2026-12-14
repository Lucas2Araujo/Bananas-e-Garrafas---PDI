"""
Bancada CLI reprodutível para comparar Pipelines A1, A2, B (antes/depois) e C (antes/depois)
usando Random Forest e SVM (kernel RBF com StandardScaler dentro de cada fold) sob Stratified 5-Fold CV.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.core.validacao_metricas import (
    avaliar_modelo_cv,
    extrair_dataset_pipeline,
    nomes_features,
)

PRESETS_PIPELINES: dict[str, dict] = {
    "A1_controle_S_morf21": {
        "descricao": "Controle A1: Canal S (HSV), Gamma 2.0, Gaussiano 5x5, Otsu, Fechamento 21x21, sem Resize, features legado",
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "S",
            "gamma": 2.0,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "gamma_filtro",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 21,
            "region_filling": False,
            "resize_max_lado": None,
            "resize_pos": "nenhum",
        },
        "extratores": ("chain", "lbp"),
    },
    "A2_controle_GRAY_morf7": {
        "descricao": "Controle A2: Canal GRAY, Gamma 2.0, Gaussiano 5x5, Otsu, Fechamento 7x7, sem Resize, features legado",
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "gamma_filtro",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 7,
            "region_filling": False,
            "resize_max_lado": None,
            "resize_pos": "nenhum",
        },
        "extratores": ("chain", "lbp"),
    },
    "B_antes_256_morf5": {
        "descricao": "Pipeline B (Resize 256px ANTES seg): GRAY, Gaussiano 5x5 -> Gamma 2.0, Otsu, Fechamento 5x5 + Fill, features legado",
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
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
        },
        "extratores": ("chain", "lbp"),
    },
    "B_depois_256_morf5": {
        "descricao": "Pipeline B (Resize 256px APÓS morf): GRAY, Gaussiano 5x5 -> Gamma 2.0, Otsu, Fechamento 5x5 + Fill, features legado",
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "filtro_gamma",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 5,
            "region_filling": True,
            "resize_max_lado": 256,
            "resize_pos": "apos_morf",
        },
        "extratores": ("chain", "lbp"),
    },
    "C_antes_256_morf5": {
        "descricao": "Pipeline C (Resize 256px ANTES seg): Pipeline B + Descritores Invariantes (forma_inv + lbp_roi)",
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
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
        },
        "extratores": ("forma_inv", "lbp_roi"),
    },
    "C_depois_256_morf5": {
        "descricao": "Pipeline C (Resize 256px APÓS morf): Pipeline B + Descritores Invariantes (forma_inv + lbp_roi)",
        "cfg": {
            "modo_roi": "YOLO + Fallback PDI",
            "padding_roi": 10,
            "canal": "GRAY",
            "gamma": 2.0,
            "filtro": "Gaussiano",
            "filtro_ksize": 5,
            "ordem_preproc": "filtro_gamma",
            "metodo_seg": "Otsu",
            "orientacao": "Auto (Bordas)",
            "morfologia": "Fechamento",
            "morf_ksize": 5,
            "region_filling": True,
            "resize_max_lado": 256,
            "resize_pos": "apos_morf",
        },
        "extratores": ("forma_inv", "lbp_roi"),
    },
}

REGIMES_PADRAO = [
    "pipeline_para_pipeline",
    "gt_mais_pipeline_para_pipeline",
    "gt_para_pipeline",
    "gt_para_gt",
]


def _exportar_csv_features(caminho_csv: Path, metadados: list[dict], X: np.ndarray, extratores: tuple[str, ...]):
    nomes = nomes_features(extratores)
    cabecalho = ["arquivo", "classe", "classe_id", "subclasse", "iou", "dice"] + nomes
    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cabecalho)
        for meta, row in zip(metadados, X):
            writer.writerow(
                [
                    meta["nome"],
                    meta["classe_pasta"],
                    meta["classe_id"],
                    meta.get("subclasse", ""),
                    f"{meta['iou']:.4f}",
                    f"{meta['dice']:.4f}",
                ]
                + [f"{float(v):.6f}" for v in row]
            )


def executar_bateria(
    nomes_presets: list[str],
    regimes: list[str],
    extras: list[str],
    saida_dir: Path,
    exportar_features: bool = False,
    n_aug: int = 0,
    k_subclusters: int = 0,
    usar_subclasses_csv: bool = False,
):
    saida_dir.mkdir(parents=True, exist_ok=True)
    roi_cache: dict = {}
    linhas_resumo: list[dict] = []
    detalhes_json: list[dict] = []

    incluir_grabcut = "grabcut_para_pipeline" in regimes

    for nome_preset in nomes_presets:
        if nome_preset not in PRESETS_PIPELINES:
            raise ValueError(f"Preset desconhecido: {nome_preset}. Disponíveis: {list(PRESETS_PIPELINES)}")

        spec = PRESETS_PIPELINES[nome_preset]
        cfg = dict(spec["cfg"])
        extratores = tuple(list(spec["extratores"]) + [e for e in extras if e not in spec["extratores"]])

        print(f"\n▶ Extraindo {nome_preset} | extratores={extratores} | n_aug={n_aug} ...")
        dados = extrair_dataset_pipeline(
            cfg_pipeline=cfg,
            extratores=extratores,
            incluir_grabcut=incluir_grabcut,
            roi_cache=roi_cache,
            n_aug=n_aug,
        )
        if "erro" in dados:
            raise RuntimeError(dados["erro"])

        iou_m = float(np.mean(dados["ious"]))
        dice_m = float(np.mean(dados["dices"]))
        tempo_ms = float(np.mean(dados["tempos_ms"]))
        y_arr = dados["y"]
        n_splits = min(5, int(np.bincount(y_arr).min()))

        subclasses_arr = None
        if usar_subclasses_csv:
            subs = [m.get("subclasse", "") for m in dados["metadados"]]
            if all(bool(s) for s in subs):
                subclasses_arr = np.array(subs)
            else:
                print("⚠️  Aviso: --usar-subclasses-csv ativo, mas há imagens sem 'subclass' no catalog.csv.")

        if exportar_features:
            _exportar_csv_features(
                saida_dir / f"features_{nome_preset}.csv",
                dados["metadados"],
                dados["X_pipe"],
                extratores,
            )

        for regime in regimes:
            for tipo_modelo in ("rf", "svm"):
                res_m = avaliar_modelo_cv(
                    X_gt_arr=dados["X_gt"],
                    X_pipe_arr=dados["X_pipe"],
                    y_arr=y_arr,
                    extratores=extratores,
                    modo_experimento=regime,
                    tipo_modelo=tipo_modelo,
                    X_grab_arr=dados["X_grab"],
                    n_splits=n_splits,
                    X_aug_arr=dados.get("X_pipe_aug"),
                    y_aug_arr=dados.get("y_aug"),
                    orig_idx_aug=dados.get("orig_idx_aug"),
                    k_subclusters=k_subclusters,
                    subclasses_arr=subclasses_arr,
                )
                cm = res_m["matriz_confusao"]
                tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
                top3 = "; ".join(f"{n}={v*100:.1f}%" for n, v in res_m["importancias"][:3]) if res_m["importancias"] else "-"

                linha = {
                    "pipeline": nome_preset,
                    "extratores": "+".join(extratores),
                    "n_features": int(dados["X_pipe"].shape[1]),
                    "regime": regime,
                    "modelo": tipo_modelo.upper(),
                    "n_amostras": int(len(y_arr)),
                    "iou_medio": round(iou_m, 4),
                    "dice_medio": round(dice_m, 4),
                    "tempo_ms": round(tempo_ms, 2),
                    "acc_mean": round(res_m["acc_mean"] * 100.0, 2),
                    "acc_std": round(res_m["acc_std"] * 100.0, 2),
                    "f1_mean": round(res_m["f1_mean"] * 100.0, 2),
                    "f1_std": round(res_m["f1_std"] * 100.0, 2),
                    "prec_mean": round(res_m["prec_mean"] * 100.0, 2),
                    "prec_std": round(res_m["prec_std"] * 100.0, 2),
                    "rec_mean": round(res_m["rec_mean"] * 100.0, 2),
                    "rec_std": round(res_m["rec_std"] * 100.0, 2),
                    "rec_gar_mean": round(res_m["rec_gar_mean"] * 100.0, 2),
                    "rec_gar_std": round(res_m["rec_gar_std"] * 100.0, 2),
                    "rec_ban_mean": round(res_m["rec_ban_mean"] * 100.0, 2),
                    "rec_ban_std": round(res_m["rec_ban_std"] * 100.0, 2),
                    "cm_garrafa_ok": tn,
                    "cm_garrafa_err": fp,
                    "cm_banana_err": fn,
                    "cm_banana_ok": tp,
                    "peso_forma_pct": round(res_m["peso_forma"] * 100.0, 1) if tipo_modelo == "rf" else "",
                    "peso_textura_pct": round(res_m["peso_textura"] * 100.0, 1) if tipo_modelo == "rf" else "",
                    "top3_features": top3,
                }
                linhas_resumo.append(linha)

                detalhes_json.append({
                    **linha,
                    "descricao": spec["descricao"],
                    "cfg": cfg,
                    "acc_folds": [round(x * 100.0, 2) for x in res_m["acc_folds"]],
                    "f1_folds": [round(x * 100.0, 2) for x in res_m["f1_folds"]],
                    "matriz_confusao": cm.tolist(),
                    "importancias": [(n, round(v, 5)) for n, v in res_m["importancias"]],
                })

    csv_path = saida_dir / "benchmark_resumo.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas_resumo[0].keys()))
        writer.writeheader()
        writer.writerows(linhas_resumo)

    json_path = saida_dir / "benchmark_detalhado.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detalhes_json, f, indent=2, ensure_ascii=False)

    n_total = linhas_resumo[0]["n_amostras"] if linhas_resumo else 0
    print("\n" + "=" * 110)
    print(f"RESUMO COMPARATIVO (Stratified 5-Fold CV | {n_total} imagens pareadas com GT)")
    print("=" * 110)
    for regime in regimes:
        print(f"\n### Regime: `{regime}`")
        print("| Pipeline | Modelo | IoU | Dice | Acurácia (%) | F1-Macro (%) | CM [GG,GB / BG,BB] | Forma/Textura (RF) | Top-3 RF |")
        print("|---|---|---:|---:|---:|---:|---|---|---|")
        for r in linhas_resumo:
            if r["regime"] != regime:
                continue
            ft = f"{r['peso_forma_pct']}% / {r['peso_textura_pct']}%" if r["peso_forma_pct"] != "" else "—"
            cm_str = f"[{r['cm_garrafa_ok']},{r['cm_garrafa_err']} / {r['cm_banana_err']},{r['cm_banana_ok']}]"
            print(
                f"| {r['pipeline']} | {r['modelo']} | {r['iou_medio']:.4f} | {r['dice_medio']:.4f} | "
                f"{r['acc_mean']:.2f} ± {r['acc_std']:.2f} | {r['f1_mean']:.2f} ± {r['f1_std']:.2f} | "
                f"{cm_str} | {ft} | {r['top3_features']} |"
            )

    print(f"\n✅ Arquivos salvos em:\n  - {csv_path}\n  - {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark comparativo de pipelines PDI (A1, A2, B, C).")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=list(PRESETS_PIPELINES.keys()),
        help="Lista de presets a executar.",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=REGIMES_PADRAO,
        choices=[
            "pipeline_para_pipeline",
            "gt_mais_pipeline_para_pipeline",
            "gt_para_pipeline",
            "gt_para_gt",
            "grabcut_para_pipeline",
        ],
        help="Regimes de treino/validação.",
    )
    parser.add_argument(
        "--extras",
        nargs="*",
        default=[],
        choices=["hu", "haralick"],
        help="Extratores extras para somar aos presets.",
    )
    parser.add_argument(
        "--exportar-features",
        action="store_true",
        help="Exporta CSV com os vetores extraídos (incluindo coluna 'subclasse') para cada pipeline.",
    )
    parser.add_argument(
        "--n-aug",
        type=int,
        default=0,
        help="Número de variantes fotométricas (brilho/contraste/gama/ruído) por imagem no treino de cada fold.",
    )
    parser.add_argument(
        "--subclusters",
        type=int,
        default=0,
        help="Se >= 2, descobre K sub-clusters por classe via KMeans no treino e mapeia a predição para binário.",
    )
    parser.add_argument(
        "--usar-subclasses-csv",
        action="store_true",
        help="Usa a coluna 'subclass' do dataset/catalog.csv para treinar multiclasse e mapear de volta para binário.",
    )
    parser.add_argument(
        "--saida-dir",
        type=Path,
        default=RAIZ / "resultados",
        help="Pasta de saída para CSV e JSON.",
    )
    args = parser.parse_args()
    executar_bateria(
        nomes_presets=args.pipelines,
        regimes=args.regimes,
        extras=args.extras,
        saida_dir=args.saida_dir,
        exportar_features=args.exportar_features,
        n_aug=args.n_aug,
        k_subclusters=args.subclusters,
        usar_subclasses_csv=args.usar_subclasses_csv,
    )


if __name__ == "__main__":
    main()
