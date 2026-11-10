"""Python API wrapper for foreground-background RT-DETR."""

from __future__ import annotations

from ultralytics.models.rtdetr.model import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.nn.bg_rtdetr import BackgroundRTDETRDetectionModel
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import RANK


class BackgroundRTDETRTrainer(RTDETRTrainer):
    """Trainer ensuring BackgroundRTDETRDetectionModel is built and trained."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Initialize and return a BackgroundRTDETRDetectionModel."""
        print("BackgroundRTDETRTrainer.get_model() called.")
        model = self.set_model_names_for_load(
            BackgroundRTDETRDetectionModel(
                cfg or "rtdetr-l.yaml",
                nc=self.data["nc"],
                ch=self.data["channels"],
                verbose=verbose and RANK == -1,
            )
        )
        if weights and hasattr(weights, "bg_loss_weight"):
            model.bg_loss_weight = weights.bg_loss_weight
        if weights:
            model.load(weights)
        return model


class BackgroundRTDETR(RTDETR):
    """RT-DETR wrapper using BackgroundRTDETRDetectionModel and BackgroundRTDETRTrainer."""

    def __init__(self, model="rtdetr-l.pt", bg_loss_weight=1.0) -> None:
        super().__init__(model=model)

        if not isinstance(self.model, BackgroundRTDETRDetectionModel):

            print("Converting loaded model to BackgroundRTDETRDetectionModel...")

            cfg = getattr(self.model, "yaml", None) or "rtdetr-l.yaml"
            nc = getattr(self.model, "nc", 80)
            names = getattr(self.model, "names", None)

            bg_model = BackgroundRTDETRDetectionModel(
                cfg=cfg,
                nc=nc,
                ch=3,
                verbose=False,
            )

            # Transfer pretrained detection weights.
            bg_model.load(self.model)

            if names is not None:
                bg_model.names = names

            self.model = bg_model

        self.model.bg_loss_weight = bg_loss_weight

        print("Loaded model:", type(self.model).__name__)
        print("Background encoder:", hasattr(self.model, "background_encoder"))
        print("Background head:", hasattr(self.model, "background_head"))
        print("Background loss weight:", self.model.bg_loss_weight)

    @property
    def task_map(self):
        # Copy dictionaries to avoid modifying the stock RT-DETR mapping.
        print("BackgroundRTDETR.task_map() called.")
        task_map = super().task_map.copy()
        detect = task_map["detect"].copy()

        detect["model"] = BackgroundRTDETRDetectionModel
        detect["trainer"] = BackgroundRTDETRTrainer

        task_map["detect"] = detect
        return task_map
