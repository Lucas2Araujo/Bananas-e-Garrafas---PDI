import tkinter as tk
from tkinter import messagebox, ttk
import cv2
from PIL import Image, ImageTk

from caracteristicas import extrair_vetor_caracteristicas
from segmentacao import aplicar_grabcut, aplicar_morfologia, executar_pipeline_otsu
from validacao_metricas import calcular_iou_dice, executar_validacao_completa, nomes_features


def _cv2_para_tk(img_gray_ou_bgr, max_w=190, max_h=160):
    """Converte imagem OpenCV (Gray ou BGR) para ImageTk.PhotoImage redimensionada."""
    if img_gray_ou_bgr.ndim == 2:
        rgb = cv2.cvtColor(img_gray_ou_bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img_gray_ou_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    escala = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    nw, nh = max(1, int(w * escala)), max(1, int(h * escala))
    pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(pil_img)


def construir_aba_validacao(parent: tk.Frame, app) -> None:
    """Constrói a aba 6: Validação & Explicabilidade do Pipeline PDI."""
    container = tk.Frame(parent, bg="#f5f5f5", padx=15, pady=12)
    container.pack(fill=tk.BOTH, expand=True)

    # --- Controles do Pipeline ---
    ctrl = tk.LabelFrame(container, text="Pipeline Interativo (Pré-processamento → Otsu → Morfologia → Classificador)", bg="white", padx=10, pady=8)
    ctrl.pack(fill=tk.X, pady=(0, 10))

    var_canal = tk.StringVar(value="GRAY")
    var_gamma = tk.DoubleVar(value=1.0)
    var_gauss = tk.IntVar(value=5)
    var_inv = tk.BooleanVar(value=True)
    var_morf = tk.StringVar(value="Fechamento")
    var_morf_k = tk.IntVar(value=5)
    var_seg = tk.StringVar(value="Otsu")
    var_modo = tk.StringVar(value="otsu")

    var_chain = tk.BooleanVar(value=True)
    var_hu = tk.BooleanVar(value=False)
    var_lbp = tk.BooleanVar(value=True)

    row1 = tk.Frame(ctrl, bg="white")
    row1.pack(fill=tk.X, pady=3)
    tk.Label(row1, text="Canal:", bg="white").pack(side=tk.LEFT)
    ttk.Combobox(row1, textvariable=var_canal, values=["GRAY", "S", "V", "H", "R", "G", "B"], width=7, state="readonly").pack(side=tk.LEFT, padx=(4, 12))

    tk.Label(row1, text="Gama:", bg="white").pack(side=tk.LEFT)
    tk.Scale(row1, variable=var_gamma, from_=0.2, to=3.0, resolution=0.1, orient=tk.HORIZONTAL, length=120, bg="white").pack(side=tk.LEFT, padx=(4, 12))

    tk.Label(row1, text="Gauss ksize:", bg="white").pack(side=tk.LEFT)
    tk.Scale(row1, variable=var_gauss, from_=1, to=15, resolution=2, orient=tk.HORIZONTAL, length=100, bg="white").pack(side=tk.LEFT, padx=(4, 12))

    tk.Checkbutton(row1, text="Inverter Otsu", variable=var_inv, bg="white").pack(side=tk.LEFT, padx=6)

    row2 = tk.Frame(ctrl, bg="white")
    row2.pack(fill=tk.X, pady=3)
    tk.Label(row2, text="Morfologia:", bg="white").pack(side=tk.LEFT)
    ttk.Combobox(row2, textvariable=var_morf, values=["Nenhuma", "Fechamento", "Abertura", "Fechamento + Abertura"], width=20, state="readonly").pack(side=tk.LEFT, padx=(4, 12))

    tk.Label(row2, text="Morf ksize:", bg="white").pack(side=tk.LEFT)
    tk.Scale(row2, variable=var_morf_k, from_=3, to=15, resolution=2, orient=tk.HORIZONTAL, length=100, bg="white").pack(side=tk.LEFT, padx=(4, 12))

    tk.Label(row2, text="Features:", bg="white").pack(side=tk.LEFT, padx=(6, 2))
    tk.Checkbutton(row2, text="Chain", variable=var_chain, bg="white").pack(side=tk.LEFT)
    tk.Checkbutton(row2, text="Hu", variable=var_hu, bg="white").pack(side=tk.LEFT)
    tk.Checkbutton(row2, text="LBP", variable=var_lbp, bg="white").pack(side=tk.LEFT, padx=(0, 10))

    tk.Label(row2, text="Seg:", bg="white").pack(side=tk.LEFT)
    ttk.Combobox(row2, textvariable=var_seg, values=["Otsu", "GrabCut"], width=8, state="readonly").pack(side=tk.LEFT, padx=(2, 8))

    tk.Label(row2, text="Validação:", bg="white").pack(side=tk.LEFT)
    ttk.Combobox(row2, textvariable=var_modo, values=["otsu", "gt", "grabcut_treino"], width=13, state="readonly").pack(side=tk.LEFT, padx=4)

    # --- Botões ---
    btns = tk.Frame(container, bg="#f5f5f5")
    btns.pack(fill=tk.X, pady=(0, 8))

    # --- Área de Visualização Passo a Passo ---
    vis_frame = tk.LabelFrame(container, text="Etapas do Pipeline na Imagem Atual", bg="white", padx=8, pady=8)
    vis_frame.pack(fill=tk.X, pady=(0, 10))
    etapas_labels = {}
    etapas_mats = {}

    def _abrir_zoom(titulo):
        mat = etapas_mats.get(titulo)
        if mat is None:
            return
        top = tk.Toplevel(parent)
        top.title(f"Zoom — {titulo}")
        tk_big = _cv2_para_tk(mat, max_w=720, max_h=540)
        lbl_big = tk.Label(top, image=tk_big)
        lbl_big.image = tk_big
        lbl_big.pack(padx=10, pady=10)

    for col, titulo in enumerate(["1. Canal", "2. Gama", "3. Gaussiano", "4. Seg (Otsu/GC)", "5. Morfologia", "6. Entrada RF"]):
        box = tk.Frame(vis_frame, bg="white")
        box.grid(row=0, column=col, padx=5)
        tk.Label(box, text=titulo, bg="white", font=("Arial", 9, "bold")).pack()
        lbl = tk.Label(box, bg="#eeeeee", width=20, height=9, text="Sem imagem", cursor="hand2")
        lbl.pack(pady=4)
        lbl.bind("<Button-1>", lambda _e, t=titulo: _abrir_zoom(t))
        etapas_labels[titulo] = lbl

    # --- Área de Métricas ---
    txt_metricas = tk.Text(container, height=11, font=("Consolas", 10), bg="#1e1e1e", fg="#dcdcdc", padx=10, pady=8)
    txt_metricas.pack(fill=tk.BOTH, expand=True)
    txt_metricas.insert(tk.END, "Clique em 'Visualizar Pipeline' (clique nas miniaturas para zoom), 'Classificar Imagem Atual' ou 'Executar Validação Completa'.\n")

    ultimo_limiar = {"T": None}

    def _visualizar_pipeline():
        img = getattr(app, "seg_img_objeto_bgr", None)
        if img is None and hasattr(app, "dados_imagens") and app.dados_imagens.get("ind"):
            img = app.dados_imagens["ind"]["variacoes"]["bgr"]
        if img is None:
            messagebox.showwarning("Aviso", "Carregue uma imagem primeiro para visualizar o pipeline.")
            return
        res = executar_pipeline_otsu(
            img,
            canal=var_canal.get(),
            gamma=var_gamma.get(),
            gauss_ksize=var_gauss.get(),
            inverter_otsu=var_inv.get(),
            morfologia=var_morf.get(),
            morf_ksize=var_morf_k.get(),
        )
        ultimo_limiar["T"] = res["limiar_otsu"]
        if var_seg.get() == "GrabCut":
            mask_seg = aplicar_grabcut(img)
            mask_final = aplicar_morfologia(mask_seg, operacao=var_morf.get(), ksize=var_morf_k.get())
            desc_pipe = f"Aba 6 (GrabCut) | Morf={var_morf.get()}({var_morf_k.get()})"
        else:
            mask_seg = res["mask_otsu"]
            mask_final = res["mask_final"]
            desc_pipe = (
                f"Aba 6 (Otsu) | Canal={var_canal.get()} | Gama={var_gamma.get():.1f} | "
                f"Gauss={var_gauss.get()} | Inv={var_inv.get()} | Morf={var_morf.get()}({var_morf_k.get()})"
            )

        app.pipeline_mask_atual = mask_final
        app.pipeline_desc_atual = desc_pipe

        entrada_rf = cv2.bitwise_and(img, img, mask=mask_final)
        mapa = {
            "1. Canal": res["canal_raw"],
            "2. Gama": res["apos_gama"],
            "3. Gaussiano": res["apos_gauss"],
            "4. Seg (Otsu/GC)": mask_seg,
            "5. Morfologia": mask_final,
            "6. Entrada RF": entrada_rf,
        }
        for titulo, mat in mapa.items():
            etapas_mats[titulo] = mat
            tk_img = _cv2_para_tk(mat, max_w=160, max_h=140)
            lbl = etapas_labels[titulo]
            lbl.configure(image=tk_img, text="", width=0, height=0)
            lbl.image = tk_img

    def _rodar_validacao():
        extratores = tuple(
            nome for nome, var in [("chain", var_chain), ("hu", var_hu), ("lbp", var_lbp)] if var.get()
        )
        if not extratores:
            messagebox.showwarning("Aviso", "Selecione pelo menos um extrator de características.")
            return
        res = executar_validacao_completa(
            canal=var_canal.get(),
            gamma=var_gamma.get(),
            gauss_ksize=var_gauss.get(),
            inverter_otsu=var_inv.get(),
            morfologia=var_morf.get(),
            morf_ksize=var_morf_k.get(),
            extratores=extratores,
            segmentador=var_seg.get(),
            modo_validacao=var_modo.get(),
        )
        txt_metricas.delete("1.0", tk.END)
        if "erro" in res:
            txt_metricas.insert(tk.END, f"Erro: {res['erro']}\n")
            return

        cm = res["matriz_confusao"]
        desc_modo = {
            "gt": "Treino = GT manual  |  Validação = GT manual (teto teórico do classificador)",
            "otsu": "Treino = GT manual  |  Validação = Otsu + Morfologia (cenário real de inferência)",
            "grabcut_treino": "Treino = GrabCut  |  Validação = Otsu + Morfologia",
        }.get(res["modo_validacao"], res["modo_validacao"])

        linhas = [
            f"=== VALIDAÇÃO DO PIPELINE ({res['n_amostras']} imagens rotuladas) ===",
            f"Experimento: {desc_modo}",
            f"Pipeline: Seg={var_seg.get()} | Canal={var_canal.get()} | Gama={var_gamma.get():.1f} | Gauss={var_gauss.get()} | Inv={var_inv.get()} | Morf={var_morf.get()}({var_morf_k.get()})",
            f"Extratores: {', '.join(extratores)}",
            "",
            f"[Qualidade da Máscara vs GT] IoU médio: {res['iou_medio']:.4f}  |  Dice médio: {res['dice_medio']:.4f}",
            f"[Qualidade do Classificador] Acurácia: {res['acuracia']:.4f}  |  F1-macro: {res['f1_macro']:.4f}",
            "",
            "Matriz de Confusão (linhas=Real, colunas=Predito):",
            f"               Garrafa(0)   Banana(1)",
            f"  Garrafa(0)     {cm[0, 0]:5d}        {cm[0, 1]:5d}",
            f"  Banana (1)     {cm[1, 0]:5d}        {cm[1, 1]:5d}",
            "",
            "Top 8 Features mais importantes (Random Forest):",
        ]
        for nome, imp in res["importancias"][:8]:
            linhas.append(f"  {nome:10s}: {imp:.4f}")
        txt_metricas.insert(tk.END, "\n".join(linhas) + "\n")

    def _classificar_pipeline():
        modelo = getattr(app, "rf_modelo", None)
        if modelo is None:
            messagebox.showwarning("Aviso", "Treine o Random Forest na Aba 5 primeiro.")
            return
        img = getattr(app, "seg_img_objeto_bgr", None)
        if img is None and hasattr(app, "dados_imagens") and app.dados_imagens.get("ind"):
            img = app.dados_imagens["ind"]["variacoes"]["bgr"]
        if img is None:
            messagebox.showwarning("Aviso", "Carregue uma imagem primeiro.")
            return
        extratores = tuple(
            nome for nome, var in [("chain", var_chain), ("hu", var_hu), ("lbp", var_lbp)] if var.get()
        )
        if not extratores:
            messagebox.showwarning("Aviso", "Selecione pelo menos um extrator de características.")
            return

        _visualizar_pipeline()
        mask = etapas_mats.get("5. Morfologia")
        x = extrair_vetor_caracteristicas(img, mask, extratores=extratores).reshape(1, -1)
        if x.shape[1] != modelo.n_features_in_:
            messagebox.showwarning(
                "Aviso",
                f"Os extratores atuais geram {x.shape[1]} features, mas o modelo espera {modelo.n_features_in_}.",
            )
            return

        probs = modelo.predict_proba(x)[0]
        pred = int(probs.argmax())
        classe = "Banana (1)" if pred == 1 else "Garrafa (0)"

        import os

        ind_info = getattr(app, "dados_imagens", {}).get("ind") or {}
        nome_raw = ind_info.get("nome_base") or ind_info.get("nome") or ""
        nome_img = os.path.basename(nome_raw) if nome_raw else "Imagem atual"
        h_img, w_img = img.shape[:2]
        px_ativos = int((mask > 0).sum())
        pct_area = (px_ativos / max(h_img * w_img, 1)) * 100.0

        gt_txt = ""
        gt_mask = getattr(app, "seg_gt_mask", None)
        if gt_mask is not None and gt_mask.shape == mask.shape:
            iou, dice = calcular_iou_dice(mask, gt_mask)
            gt_txt = f"  |  IoU vs GT: {iou:.4f} (Dice: {dice:.4f})"

        nomes = nomes_features(extratores)
        feats_fmt = ", ".join(f"{n}={val:.3f}" for n, val in zip(nomes, x[0]))

        bloco = [
            "=== CLASSIFICAÇÃO DA IMAGEM ATUAL (VIA PIPELINE ABA 6) ===",
            f"Imagem: {nome_img} ({w_img}x{h_img}px)  ->  Veja '6. Entrada RF' acima (o que o modelo enxergou)",
            f"Pipeline: Canal={var_canal.get()} | Gama={var_gamma.get():.1f} | Gauss={var_gauss.get()} | Otsu(T={ultimo_limiar['T']:.0f}, Inv={var_inv.get()}) | Morf={var_morf.get()}({var_morf_k.get()})",
            f"Máscara Final: {px_ativos} px ativos ({pct_area:.1f}% da imagem){gt_txt}",
            f"Probabilidades: Garrafa (0) = {probs[0]*100:.1f}%  |  Banana (1) = {probs[1]*100:.1f}%  =>  Predição: {classe}",
            f"Vetor de features ({len(nomes)}): {feats_fmt}",
        ]
        txt_metricas.delete("1.0", tk.END)
        txt_metricas.insert(tk.END, "\n".join(bloco) + "\n")

    tk.Button(btns, text="Visualizar Pipeline na Imagem Atual", command=_visualizar_pipeline, bg="#1976d2", fg="white", padx=10, pady=5).pack(side=tk.LEFT, padx=(0, 10))
    tk.Button(btns, text="Classificar Imagem Atual (Pipeline)", command=_classificar_pipeline, bg="#6a1b9a", fg="white", padx=10, pady=5).pack(side=tk.LEFT, padx=(0, 10))
    tk.Button(btns, text="Executar Validação Completa (Dataset)", command=_rodar_validacao, bg="#2e7d32", fg="white", padx=10, pady=5).pack(side=tk.LEFT)
