"""Aba 2 do Estúdio PDI: Benchmark completo 5-Fold CV, Matriz de Confusão, Lista de Erros e Treino."""

import pickle
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.core.validacao_metricas import (
    DATASET_DIR,
    _criar_classificador,
    avaliar_modelo_cv,
    extrair_dataset_pipeline,
    nomes_features,
)
from src.esteira.presets import _construir_preprocessador
from src.ui.renderizadores import construir_dados_pca_svm, renderizar_figura_pca_svm
from src.ui.tema import cv2_to_qpixmap
from src.ui.workers import BenchmarkWorker


class AbaBenchmarkMixin:
    """Constrói e controla a Aba 2 (Benchmark & Métricas do Dataset) e o treino do modelo atual."""

    def _construir_aba_benchmark(self):
        lay = QVBoxLayout(self.tab_benchmark)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(12)

        topo_box = QGroupBox("Execução do Benchmark (usa os mesmos parâmetros configurados na Aba 1)")
        topo_lay = QHBoxLayout(topo_box)

        self.lbl_cfg_herdado = QLabel("Configuração atual: —")
        self.lbl_cfg_herdado.setWordWrap(True)
        self.lbl_cfg_herdado.setStyleSheet("font-weight: 600; color: #334155;")
        topo_lay.addWidget(self.lbl_cfg_herdado, stretch=1)

        topo_lay.addWidget(QLabel("Modelo:"))
        self.cmb_modelo_bench = QComboBox()
        self.cmb_modelo_bench.addItems(["Random Forest", "SVM (RBF + Scaler)"])
        topo_lay.addWidget(self.cmb_modelo_bench)

        topo_lay.addWidget(QLabel("Regime:"))
        self.cmb_exp = QComboBox()
        self.cmb_exp.addItems([
            "Pipeline → Pipeline (Sem Domain Shift)",
            "GT + Pipeline → Pipeline (Aumentação Treino)",
            "GT → Pipeline (Medir Domain Shift)",
            "GT → GT (Teto Teórico)",
            "GrabCut → Pipeline (Treino Automático)",
        ])
        topo_lay.addWidget(self.cmb_exp)

        self.chk_bench_aug = QCheckBox("Data Aug (3×) + IoU ≥ 0,25")
        self.chk_bench_aug.setChecked(True)
        self.chk_bench_aug.setToolTip("Aplica aumento fotométrico 3× e filtra máscaras com IoU < 0,25 apenas no treino (sem vazamento)")
        topo_lay.addWidget(self.chk_bench_aug)

        self.btn_bench = QPushButton("▶ Executar Benchmark Completo")
        self.btn_bench.setProperty("variant", "success")
        self.btn_bench.clicked.connect(self._rodar_benchmark)
        topo_lay.addWidget(self.btn_bench)
        lay.addWidget(topo_box)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_widgets = {}
        self.kpi_descs = {}
        kpi_specs = [
            ("iou", "IoU Médio", "Sobreposição vs GT (ideal > 0.80)", "#0284c7"),
            ("dice", "Dice Médio", "F1 de pixels vs GT", "#0d9488"),
            ("acc", "Acurácia (5-Fold)", "Média ± dp nos 5 folds", "#16a34a"),
            ("f1", "F1-Macro (5-Fold)", "Equilíbrio Garrafa vs Banana", "#7c3aed"),
            ("recall", "Recall Macro", "Garrafa: — | Banana: —", "#ea580c"),
            ("prec", "Precisão Macro", "Média ± dp nos 5 folds", "#2563eb"),
        ]
        for chave, titulo, desc, cor in kpi_specs:
            card = QFrame()
            card.setStyleSheet(f"QFrame {{ background: white; border: 1px solid #cbd5e1; border-top: 4px solid {cor}; border-radius: 10px; }}")
            cl = QVBoxLayout(card)
            t = QLabel(titulo)
            t.setStyleSheet("font-weight: 700; color: #475569; border: none; font-size: 12px;")
            v = QLabel("—")
            v.setStyleSheet(f"font-size: 20px; font-weight: 800; color: {cor}; border: none;")
            d = QLabel(desc)
            d.setWordWrap(True)
            d.setStyleSheet("font-size: 11px; color: #64748b; border: none;")
            cl.addWidget(t)
            cl.addWidget(v)
            cl.addWidget(d)
            kpi_row.addWidget(card)
            self.kpi_widgets[chave] = v
            self.kpi_descs[chave] = d
        lay.addLayout(kpi_row)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(12)

        cm_box = QGroupBox("Matriz de Confusão (Diagonal Verde = Acertos | Fora = Erros)")
        cm_lay = QVBoxLayout(cm_box)
        grid_cm = QGridLayout()
        grid_cm.setSpacing(8)

        grid_cm.addWidget(QLabel("Real \\ Predito"), 0, 0, alignment=Qt.AlignmentFlag.AlignCenter)
        h0 = QLabel("Chutou Garrafa (0)")
        h0.setStyleSheet("font-weight: 700; color: #1d4ed8;")
        h1 = QLabel("Chutou Banana (1)")
        h1.setStyleSheet("font-weight: 700; color: #b45309;")
        r0 = QLabel("Era Garrafa (0)")
        r0.setStyleSheet("font-weight: 700; color: #1d4ed8;")
        r1 = QLabel("Era Banana (1)")
        r1.setStyleSheet("font-weight: 700; color: #b45309;")
        grid_cm.addWidget(h0, 0, 1, alignment=Qt.AlignmentFlag.AlignCenter)
        grid_cm.addWidget(h1, 0, 2, alignment=Qt.AlignmentFlag.AlignCenter)
        grid_cm.addWidget(r0, 1, 0, alignment=Qt.AlignmentFlag.AlignCenter)
        grid_cm.addWidget(r1, 2, 0, alignment=Qt.AlignmentFlag.AlignCenter)

        self.cm_cells = {}
        cell_styles = {
            (0, 0): ("background: #dcfce7; border: 2px solid #16a34a; color: #14532d;", "Acertou Garrafa ✅"),
            (0, 1): ("background: #fee2e2; border: 2px solid #dc2626; color: #7f1d1d;", "Confundiu c/ Banana ❌"),
            (1, 0): ("background: #fee2e2; border: 2px solid #dc2626; color: #7f1d1d;", "Confundiu c/ Garrafa ❌"),
            (1, 1): ("background: #dcfce7; border: 2px solid #16a34a; color: #14532d;", "Acertou Banana ✅"),
        }
        for (ri, ci), (st, legenda) in cell_styles.items():
            lbl = QLabel(f"—\n{legenda}")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(170, 95)
            lbl.setStyleSheet(f"{st} border-radius: 10px; font-size: 16px; font-weight: 800; padding: 8px;")
            grid_cm.addWidget(lbl, ri + 1, ci + 1)
            self.cm_cells[(ri, ci)] = (lbl, legenda)

        cm_lay.addLayout(grid_cm)
        self.lbl_cm_resumo = QLabel("Execute o benchmark para ver a distribuição de acertos e erros.")
        self.lbl_cm_resumo.setStyleSheet("color: #475569; padding-top: 6px; font-weight: 600;")
        cm_lay.addWidget(self.lbl_cm_resumo)

        lbl_err_tit = QLabel("🔎 Imagens erradas (clique em uma linha para abrir na Aba 1):")
        lbl_err_tit.setStyleSheet("color: #991b1b; font-weight: 700; padding-top: 8px;")
        cm_lay.addWidget(lbl_err_tit)

        self.lst_erros = QListWidget()
        self.lst_erros.setMinimumHeight(135)
        self.lst_erros.setStyleSheet(
            "QListWidget { background: #fff5f5; border: 1px solid #fecaca; border-radius: 6px; font-family: Consolas, monospace; font-size: 12px; }"
            "QListWidget::item { padding: 4px 6px; }"
            "QListWidget::item:selected { background: #fee2e2; color: #7f1d1d; }"
        )
        self.lst_erros.itemClicked.connect(self._abrir_erro_no_estudio)
        cm_lay.addWidget(self.lst_erros, stretch=1)
        bottom_row.addWidget(cm_box, stretch=1)

        feat_box = QGroupBox("Peso Forma vs. Textura / Nuvem PCA 2D + Fronteira SVM")
        feat_outer = QVBoxLayout(feat_box)
        feat_outer.setSpacing(6)

        self.lbl_forma_tex = QLabel("Execute o benchmark em SVM (Nuvem PCA 2D) ou Random Forest (Ranking de Features).")
        self.lbl_forma_tex.setStyleSheet(
            "background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px 8px; font-weight: 700; color: #1e293b;"
        )
        feat_outer.addWidget(self.lbl_forma_tex)

        self.bar_forma_tex = QProgressBar()
        self.bar_forma_tex.setRange(0, 100)
        self.bar_forma_tex.setValue(0)
        self.bar_forma_tex.setFormat("—")
        self.bar_forma_tex.setStyleSheet(
            "QProgressBar { background-color: #c084fc; border-radius: 6px; color: white; font-weight: 800; }"
            "QProgressBar::chunk { background-color: #2563eb; border-radius: 6px; }"
        )
        feat_outer.addWidget(self.bar_forma_tex)

        self.lbl_bench_pca = QLabel()
        self.lbl_bench_pca.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_bench_pca.setMinimumHeight(290)
        self.lbl_bench_pca.setStyleSheet("background: #faf8f2; border: 1px solid #cbd5e1; border-radius: 8px;")
        self.lbl_bench_pca.setVisible(False)
        feat_outer.addWidget(self.lbl_bench_pca, stretch=1)

        self.feat_bars_lay = QVBoxLayout()
        self.feat_bars_lay.setSpacing(5)
        self.lbl_feat_placeholder = QLabel("Execute o benchmark para ver o ranking das características.")
        self.lbl_feat_placeholder.setStyleSheet("color: #64748b;")
        self.feat_bars_lay.addWidget(self.lbl_feat_placeholder)
        self.feat_bars_lay.addStretch()
        feat_outer.addLayout(self.feat_bars_lay, stretch=1)
        bottom_row.addWidget(feat_box, stretch=1)

        lay.addLayout(bottom_row, stretch=1)

    def _treinar_rf_ui(self):
        ativos = self._extratores_ativos()
        feats_sel = getattr(self, "features_selecionadas_ativas", None)
        cfg = self._cfg_pipeline_atual()
        tipo_modelo = "svm" if self.cmb_modelo_topo.currentIndex() == 1 else "rf"
        nome_mod = "SVM (RBF)" if tipo_modelo == "svm" else "Random Forest"
        usar_aug = self.chk_bench_aug.isChecked()
        n_aug = 3 if usar_aug else 0
        filtro_iou = 0.25 if usar_aug else 0.0

        self.btn_treinar.setEnabled(False)
        self.btn_treinar.setText(f"⏳ Treinando {nome_mod}...")
        QApplication.processEvents()
        try:
            dados = extrair_dataset_pipeline(cfg_pipeline=cfg, extratores=ativos, n_aug=n_aug, aug_seed=42)
            if "erro" in dados:
                raise RuntimeError(dados["erro"])

            X_pipe, y_arr = dados["X_pipe"], dados["y"]
            ious = np.asarray(dados["ious"], dtype=np.float32)
            res_cv = avaliar_modelo_cv(
                X_gt_arr=dados["X_gt"],
                X_pipe_arr=X_pipe,
                y_arr=y_arr,
                extratores=ativos,
                modo_experimento="pipeline_para_pipeline",
                tipo_modelo=tipo_modelo,
                X_aug_arr=dados.get("X_pipe_aug"),
                y_aug_arr=dados.get("y_aug"),
                orig_idx_aug=dados.get("orig_idx_aug"),
                features_selecionadas=feats_sel,
                ious_arr=ious,
                filtro_iou_treino=filtro_iou,
            )

            all_ok = np.where(ious >= filtro_iou)[0] if filtro_iou > 0 else np.arange(len(y_arr))
            X_final, y_final = X_pipe[all_ok], y_arr[all_ok]
            X_aug, y_aug, orig_idx = dados.get("X_pipe_aug"), dados.get("y_aug"), dados.get("orig_idx_aug")
            if X_aug is not None and y_aug is not None and orig_idx is not None:
                m_all = np.isin(orig_idx, all_ok)
                if np.any(m_all):
                    X_final = np.vstack([X_final, X_aug[m_all]])
                    y_final = np.concatenate([y_final, y_aug[m_all]])

            prep = _construir_preprocessador(ativos, hog_pca_n=None, features_selecionadas=feats_sel)
            if tipo_modelo == "svm":
                clf_final = Pipeline([
                    ("prep", prep),
                    ("svm", CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=42), cv=5)),
                ])
            elif feats_sel:
                clf_final = Pipeline([("prep", prep), ("rf", _criar_classificador("rf"))])
            else:
                clf_final = _criar_classificador("rf")
            clf_final.fit(X_final, y_final)

            pca_viz = construir_dados_pca_svm(
                X_pipe, y_arr, features_selecionadas=feats_sel, nomes_todos=nomes_features(ativos)
            )

            pacote = {
                "modelo": clf_final,
                "tipo_modelo": tipo_modelo,
                "extratores": ativos,
                "features_selecionadas": feats_sel,
                "cfg": cfg,
                "pca_viz": pca_viz,
                "acc_mean": round(res_cv["acc_mean"] * 100.0, 2),
                "acc_std": round(res_cv["acc_std"] * 100.0, 2),
                "iou_medio": round(float(np.mean(ious)), 4),
            }
            with open(DATASET_DIR / "modelo_pdi.pkl", "wb") as f:
                pickle.dump(pacote, f)

            self.rf_modelo = clf_final
            self.modelo_meta = pacote
            self.pca_viz_atual = pca_viz
            n_dims = pca_viz["n_dims"]
            QMessageBox.information(
                self,
                "Treino Concluído",
                f"{nome_mod} ({n_dims} features) treinado em {len(y_final)} amostras!\n"
                f"Regime: Pipeline → Pipeline (5-Fold | Aug={'Sim' if usar_aug else 'Não'})\n"
                f"Acurácia: {res_cv['acc_mean']*100:.2f} ± {res_cv['acc_std']*100:.2f}%\n"
                f"Precisão: {res_cv['prec_mean']*100:.2f}% | IoU: {float(np.mean(ious)):.4f}",
            )
            self._executar_e_renderizar()
        except Exception as exc:
            QMessageBox.critical(self, "Erro no Treino", str(exc))
        finally:
            self.btn_treinar.setEnabled(True)
            self.btn_treinar.setText("🧠 Treinar Modelo Atual")

    def _rodar_benchmark(self):
        mapa_exp = {
            0: "pipeline_para_pipeline",
            1: "gt_mais_pipeline_para_pipeline",
            2: "gt_para_pipeline",
            3: "gt_para_gt",
            4: "grabcut_para_pipeline",
        }
        modo = mapa_exp.get(self.cmb_exp.currentIndex(), "pipeline_para_pipeline")
        tipo_modelo = "svm" if self.cmb_modelo_bench.currentIndex() == 1 else "rf"
        cfg = self._cfg_pipeline_atual()
        ativos = self._extratores_ativos()
        feats_sel = getattr(self, "features_selecionadas_ativas", None)
        usar_aug = self.chk_bench_aug.isChecked()

        self.btn_bench.setEnabled(False)
        self.btn_bench.setText("⏳ Avaliando dataset...")
        self._worker_bench = BenchmarkWorker(
            cfg,
            ativos,
            modo,
            tipo_modelo,
            n_aug=3 if usar_aug else 0,
            features_selecionadas=feats_sel,
            filtro_iou_treino=0.25 if usar_aug else 0.0,
        )
        self._worker_bench.concluido.connect(self._exibir_resultado_benchmark)
        self._worker_bench.start()

    def _exibir_resultado_benchmark(self, res: dict):
        self.btn_bench.setEnabled(True)
        self.btn_bench.setText("▶ Executar Benchmark Completo")

        if "erro" in res:
            QMessageBox.warning(self, "Aviso", res["erro"])
            return

        self.kpi_widgets["iou"].setText(f"{res['iou_medio']:.4f}")
        self.kpi_widgets["dice"].setText(f"{res['dice_medio']:.4f}")
        self.kpi_widgets["acc"].setText(f"{res['acc_mean']*100:.2f} ± {res['acc_std']*100:.2f}%")
        self.kpi_widgets["f1"].setText(f"{res['f1_mean']*100:.2f} ± {res['f1_std']*100:.2f}%")
        self.kpi_widgets["recall"].setText(f"{res['rec_mean']*100:.2f} ± {res['rec_std']*100:.2f}%")
        self.kpi_descs["recall"].setText(
            f"Garrafa: {res['rec_gar_mean']*100:.1f}% | Banana: {res['rec_ban_mean']*100:.1f}%"
        )
        self.kpi_widgets["prec"].setText(f"{res['prec_mean']*100:.2f} ± {res['prec_std']*100:.2f}%")

        cm = res["matriz_confusao"]
        for (ri, ci), (lbl, legenda) in self.cm_cells.items():
            lbl.setText(f"{int(cm[ri, ci])}\n{legenda}")

        acertos = int(cm[0, 0] + cm[1, 1])
        erros = int(cm[0, 1] + cm[1, 0])
        nome_mod = "SVM RBF" if res.get("tipo_modelo") == "svm" else "Random Forest"
        self.lbl_cm_resumo.setText(
            f"{nome_mod} | {res['n_amostras']} imgs ({res['n_garrafas']} Garrafas, {res['n_bananas']} Bananas) | "
            f"{acertos} acertos, {erros} erros | {res.get('tempo_medio_ms', 0.0):.1f} ms/img"
        )

        self.lst_erros.clear()
        lista_erros = res.get("erros", [])
        if not lista_erros:
            self.lst_erros.addItem("🎉 Nenhum erro! 100% de acerto neste experimento.")
        else:
            for e in lista_erros:
                item = QListWidgetItem(
                    f"❌ {e['nome']:<16} | Real: {e['real']:<7} → Pred: {e['predito']:<7} | IoU: {e['iou']:.3f} | Dice: {e['dice']:.3f}"
                )
                item.setData(Qt.ItemDataRole.UserRole, e["caminho"])
                self.lst_erros.addItem(item)

        while self.feat_bars_lay.count():
            item = self.feat_bars_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        top10 = res.get("importancias", [])[:10]
        if not top10:
            X_sel = res.get("X_pipe_sel")
            y_sel = res.get("y")
            if X_sel is not None and y_sel is not None:
                pca_viz = construir_dados_pca_svm(X_sel, y_sel)
                self.pca_viz_atual = pca_viz
                pca_bgr = renderizar_figura_pca_svm(
                    pca_viz,
                    x_atual=getattr(self, "_ultimo_x_vetor", None),
                    pred_atual=getattr(self, "_ultima_pred", None),
                    conf_atual=getattr(self, "_ultima_conf", None),
                )
                self.lbl_forma_tex.setText(
                    f"🎯 Nuvem PCA 2D ({pca_viz['n_dims']} features → {pca_viz['var1']+pca_viz['var2']:.1f}% var.) + Fronteira SVM RBF"
                )
                self.bar_forma_tex.setVisible(False)
                self.lbl_bench_pca.setPixmap(cv2_to_qpixmap(pca_bgr, 560, 320))
                self.lbl_bench_pca.setVisible(True)
                if self.modo_inspetor == "pca_svm":
                    self._atualizar_inspetor()
            else:
                self.lbl_bench_pca.setVisible(False)
                self.bar_forma_tex.setVisible(True)
                self.lbl_forma_tex.setText("SVM RBF (kernel não-linear) não possui feature_importances_ nativo.")
                self.bar_forma_tex.setValue(0)
                self.bar_forma_tex.setFormat("N/A (use Random Forest para ver pesos)")
            return

        self.lbl_bench_pca.setVisible(False)
        self.bar_forma_tex.setVisible(True)

        pf = res.get("peso_forma", 0.0) * 100.0
        pt = res.get("peso_textura", 0.0) * 100.0
        self.lbl_forma_tex.setText(f"📐 Forma: {pf:.1f}%   |   🧵 Textura: {pt:.1f}%")
        self.bar_forma_tex.setValue(int(round(pf)))
        self.bar_forma_tex.setFormat(f"Forma {pf:.1f}%  /  Textura {pt:.1f}%")

        max_imp = max((v for _, v in top10), default=1.0) or 1.0
        for nome, val in top10:
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 2, 0, 2)
            lbl_n = QLabel(nome)
            lbl_n.setFixedWidth(135)
            lbl_n.setStyleSheet("font-weight: 700; color: #334155;")
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(int((val / max_imp) * 1000))
            bar.setFormat(f"{val*100:.2f}%")
            bar.setStyleSheet("QProgressBar::chunk { background-color: #6366f1; border-radius: 4px; }")
            rl.addWidget(lbl_n)
            rl.addWidget(bar, stretch=1)
            self.feat_bars_lay.addWidget(row)
        self.feat_bars_lay.addStretch()

    def _abrir_erro_no_estudio(self, item: QListWidgetItem):
        caminho = item.data(Qt.ItemDataRole.UserRole)
        if not caminho:
            return
        if self.timer_webcam.isActive():
            self._alternar_webcam()
        p = Path(caminho)
        idx = self.lista_imagens.index(p) if p in self.lista_imagens else -1
        self._carregar_arquivo(str(p), indice=idx)
        self.tabs.setCurrentIndex(0)
