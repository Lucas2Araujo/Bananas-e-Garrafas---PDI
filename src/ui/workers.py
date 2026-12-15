"""Workers QThread para execução assíncrona de benchmark e treinamento de presets."""

from PySide6.QtCore import QThread, Signal

from src.core.validacao_metricas import executar_validacao_pipeline
from src.esteira.presets import treinar_presets_demo


class BenchmarkWorker(QThread):
    """Thread para executar o benchmark completo sem congelar a interface."""

    concluido = Signal(dict)

    def __init__(
        self,
        cfg_pipeline: dict,
        extratores: tuple[str, ...],
        modo_experimento: str,
        tipo_modelo: str,
        n_aug: int = 0,
        features_selecionadas: tuple[str, ...] | None = None,
        filtro_iou_treino: float = 0.0,
    ):
        super().__init__()
        self.cfg_pipeline = cfg_pipeline
        self.extratores = extratores
        self.modo_experimento = modo_experimento
        self.tipo_modelo = tipo_modelo
        self.n_aug = n_aug
        self.features_selecionadas = features_selecionadas
        self.filtro_iou_treino = filtro_iou_treino

    def run(self):
        res = executar_validacao_pipeline(
            cfg_pipeline=self.cfg_pipeline,
            extratores=self.extratores,
            modo_experimento=self.modo_experimento,
            tipo_modelo=self.tipo_modelo,
            n_aug=self.n_aug,
            features_selecionadas=self.features_selecionadas,
            filtro_iou_treino=self.filtro_iou_treino,
        )
        self.concluido.emit(res)


class TreinoPresetsWorker(QThread):
    """Treina os presets de demonstração em segundo plano."""

    progresso = Signal(str)
    concluido = Signal(dict)
    erro = Signal(str)

    def run(self):
        try:
            res = treinar_presets_demo(progresso_cb=lambda msg: self.progresso.emit(msg))
            self.concluido.emit(res)
        except Exception as exc:
            self.erro.emit(str(exc))
