"""
Auditoria visual e rotulador automático (Zero-Shot via CLIP) para o dataset.

Realiza em um único passe (CPU ~30-60s ou GPU ~10s):
  1. Rotulagem zero-shot de subclasses dentro de cada classe pai:
       - reciclavel -> garrafa_inteira | garrafa_amassada
       - organico   -> banana_inteira  | casca_banana
  2. Detecção de quase-duplicatas visuais via similaridade de cosseno dos embeddings CLIP.
  3. Detecção de outliers (menor similaridade com o centróide da classe + checagem cruzada
     se a foto parece mais com a classe oposta ou outro objeto).

Atualiza dataset/catalog.csv (colunas: origin, subclass, subclass_conf, centroid_sim)
e salva relatório detalhado em resultados/auditoria_clip.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

PROMPTS_SUBCLASSE: dict[str, list[tuple[str, str]]] = {
    "reciclavel": [
        ("garrafa_inteira", "a photo of an intact whole plastic bottle in normal shape"),
        ("garrafa_amassada", "a photo of a crushed crumpled squashed plastic bottle"),
    ],
    "organico": [
        ("banana_inteira", "a photo of a whole fresh yellow or green unpeeled banana fruit"),
        ("banana_madura", "a photo of an overripe brown spotted dark bruised banana"),
        ("casca_banana", "a photo of an empty discarded banana peel skin"),
    ],
}

PROMPTS_SANIDADE = [
    ("reciclavel", "a photo of a plastic bottle or water bottle"),
    ("organico", "a photo of a banana or banana peel"),
    ("outro", "a photo of something that is neither a bottle nor a banana"),
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _extrair_text_embeds(
    model: CLIPModel,
    processor: CLIPProcessor,
    textos: list[str],
    device: str,
) -> torch.Tensor:
    inputs = processor(text=textos, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


def _extrair_image_embeds_batch(
    model: CLIPModel,
    processor: CLIPProcessor,
    caminhos: list[Path],
    device: str,
    batch_size: int = 16,
) -> np.ndarray:
    embeds_list: list[np.ndarray] = []
    for i in range(0, len(caminhos), batch_size):
        lote_paths = caminhos[i : i + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in lote_paths]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True)
        embeds_list.append(feats.cpu().numpy())
    return np.vstack(embeds_list).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoria visual e rotulagem de subclasses via CLIP.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Diretório do dataset.")
    parser.add_argument("--modelo", default="openai/clip-vit-base-patch32", help="Checkpoint CLIP.")
    parser.add_argument("--batch-size", type=int, default=16, help="Tamanho do lote na inferência.")
    parser.add_argument("--limiar-dup", type=float, default=0.95, help="Limiar de cosseno para quase-duplicatas.")
    parser.add_argument(
        "--saida-json",
        type=Path,
        default=Path("resultados/auditoria_clip.json"),
        help="Caminho do relatório JSON.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Carregando {args.modelo} em {device} ...")
    model = CLIPModel.from_pretrained(args.modelo).to(device)
    model.eval()
    processor = CLIPProcessor.from_pretrained(args.modelo)
    logit_scale = float(model.logit_scale.exp().item())

    # Coleta todas as imagens do dataset
    itens: list[tuple[str, str, Path]] = []  # (rel_fp, cls_name, full_path)
    for cls_name in ("organico", "reciclavel"):
        cls_dir = args.dataset / cls_name
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMG_EXTS:
                itens.append((f"{cls_name}/{img_path.name}", cls_name, img_path))

    print(f"[*] Extraindo embeddings CLIP de {len(itens)} imagens (batch={args.batch_size}) ...")
    img_embeds = _extrair_image_embeds_batch(
        model, processor, [it[2] for it in itens], device=device, batch_size=args.batch_size
    )

    # Embeddings de texto para subclasses e checagem de sanidade
    text_embeds_sub = {
        cls_name: _extrair_text_embeds(model, processor, [p[1] for p in ops], device).cpu().numpy()
        for cls_name, ops in PROMPTS_SUBCLASSE.items()
    }
    text_embeds_san = _extrair_text_embeds(
        model, processor, [p[1] for p in PROMPTS_SANIDADE], device
    ).cpu().numpy()

    # Carrega catalog.csv existente para preservar width/height/pure_black_border_ratio
    catalog_path = args.dataset / "catalog.csv"
    antigos: dict[str, dict] = {}
    if catalog_path.exists():
        with open(catalog_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                antigos[row["filepath"]] = row

    # Centróides por classe para detectar outliers
    centroides: dict[str, np.ndarray] = {}
    for cls_name in ("organico", "reciclavel"):
        idxs = [i for i, it in enumerate(itens) if it[1] == cls_name]
        if idxs:
            c = img_embeds[idxs].mean(axis=0)
            c = c / (np.linalg.norm(c) + 1e-8)
            centroides[cls_name] = c

    linhas_csv = []
    contagem_sub: dict[str, int] = {}
    alertas_sanidade = []
    scores_outlier: dict[str, list[dict]] = {"organico": [], "reciclavel": []}

    for i, (rel_fp, cls_name, img_path) in enumerate(itens):
        emb = img_embeds[i]

        # 1. Subclasse zero-shot
        logits_sub = logit_scale * (emb @ text_embeds_sub[cls_name].T)
        probs_sub = np.exp(logits_sub - logits_sub.max())
        probs_sub = probs_sub / probs_sub.sum()
        best_idx = int(np.argmax(probs_sub))
        sub_nome = PROMPTS_SUBCLASSE[cls_name][best_idx][0]
        sub_conf = float(probs_sub[best_idx])
        contagem_sub[sub_nome] = contagem_sub.get(sub_nome, 0) + 1

        # 2. Sanidade da classe pai (garrafa vs banana vs outro)
        logits_san = logit_scale * (emb @ text_embeds_san.T)
        probs_san = np.exp(logits_san - logits_san.max())
        probs_san = probs_san / probs_san.sum()
        san_idx = int(np.argmax(probs_san))
        san_pred = PROMPTS_SANIDADE[san_idx][0]
        san_conf = float(probs_san[san_idx])
        if san_pred != cls_name:
            alertas_sanidade.append({
                "filepath": rel_fp,
                "classe_pasta": cls_name,
                "clip_pred": san_pred,
                "clip_conf": round(san_conf, 4),
                "subclass": sub_nome,
            })

        # 3. Similaridade com o centróide da classe
        cent_sim = float(emb @ centroides[cls_name])
        scores_outlier[cls_name].append({
            "filepath": rel_fp,
            "centroid_sim": round(cent_sim, 4),
            "subclass": sub_nome,
            "subclass_conf": round(sub_conf, 4),
            "clip_sanidade": san_pred,
        })

        origin = "propria" if img_path.name.startswith("2026") else "web"
        ant = antigos.get(rel_fp, {})
        w = ant.get("width", "")
        h = ant.get("height", "")
        if not w or not h:
            with Image.open(img_path) as im:
                w, h = im.size

        linhas_csv.append({
            "filepath": rel_fp,
            "class": cls_name,
            "width": w,
            "height": h,
            "pure_black_border_ratio": ant.get("pure_black_border_ratio", ""),
            "origin": origin,
            "subclass": sub_nome,
            "subclass_conf": f"{sub_conf:.4f}",
            "centroid_sim": f"{cent_sim:.4f}",
        })

    # 4. Quase-duplicatas visuais (similaridade de cosseno >= limiar_dup)
    sim_matrix = img_embeds @ img_embeds.T
    quase_duplicatas = []
    n = len(itens)
    for i in range(n):
        for j in range(i + 1, n):
            s = float(sim_matrix[i, j])
            if s >= args.limiar_dup:
                quase_duplicatas.append({
                    "img_a": itens[i][0],
                    "img_b": itens[j][0],
                    "mesma_classe": itens[i][1] == itens[j][1],
                    "similaridade": round(s, 4),
                })
    quase_duplicatas.sort(key=lambda x: x["similaridade"], reverse=True)

    # Ordena outliers (menor similaridade com centróide primeiro)
    for cls_name in scores_outlier:
        scores_outlier[cls_name].sort(key=lambda x: x["centroid_sim"])

    # Salva catalog.csv atualizado
    fieldnames = [
        "filepath",
        "class",
        "width",
        "height",
        "pure_black_border_ratio",
        "origin",
        "subclass",
        "subclass_conf",
        "centroid_sim",
    ]
    with open(catalog_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(linhas_csv)

    # Salva relatório JSON
    args.saida_json.parent.mkdir(parents=True, exist_ok=True)
    relatorio = {
        "n_imagens": len(itens),
        "modelo": args.modelo,
        "tempo_s": round(time.perf_counter() - t0, 2),
        "subclasses": contagem_sub,
        "n_quase_duplicatas": len(quase_duplicatas),
        "quase_duplicatas": quase_duplicatas,
        "alertas_sanidade": alertas_sanidade,
        "top10_outliers_por_classe": {
            cls_name: scores_outlier[cls_name][:10] for cls_name in scores_outlier
        },
    }
    with open(args.saida_json, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Concluído em {relatorio['tempo_s']}s | Catálogo atualizado: {catalog_path}")
    print("\n=== 1. Distribuição de Subclasses (CLIP Zero-Shot) ===")
    for k, v in sorted(contagem_sub.items()):
        print(f"  - {k}: {v}")

    print(f"\n=== 2. Quase-duplicatas visuais (cos >= {args.limiar_dup}) : {len(quase_duplicatas)} pares ===")
    for d in quase_duplicatas[:20]:
        flag = "" if d["mesma_classe"] else " [CLASSES DIFERENTES!]"
        print(f"  - {d['similaridade']:.4f}: {d['img_a']}  <->  {d['img_b']}{flag}")

    print(f"\n=== 3. Alertas de Sanidade (CLIP discordou da pasta) : {len(alertas_sanidade)} ===")
    for a in alertas_sanidade:
        print(f"  - {a['filepath']} -> CLIP disse '{a['clip_pred']}' ({a['clip_conf']*100:.1f}%)")

    print("\n=== 4. Top-8 Outliers por classe (menor similaridade com o centróide) ===")
    for cls_name in ("organico", "reciclavel"):
        print(f"  [{cls_name}]")
        for o in scores_outlier[cls_name][:8]:
            print(
                f"    - sim={o['centroid_sim']:.4f} | {o['filepath']} "
                f"(sub={o['subclass']} {o['subclass_conf']*100:.0f}%, san={o['clip_sanidade']})"
            )


if __name__ == "__main__":
    main()
