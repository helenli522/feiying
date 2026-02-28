from typing import Optional

import numpy as np
import torch

from physeg.gazesamcore.utils.timer import Timer
from physeg.models.physeg.sam import PhySegModel, PhySegModelPredictor
from physeg.models.utils import get_device

__all__ = ["PytorchEvitSam"]


class PytorchEvitSam(PhySegModelPredictor):
    def __init__(self, sam_model: PhySegModel) -> None:
        super().__init__(sam_model)

    def predict(
        self,
        boxes: Optional[np.ndarray] = None,
        multimask_output: bool = True,
        return_logits: bool = False,
        timer: Timer = None,
    ) -> torch.Tensor:
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
           
        if not self.is_image_set:
            raise RuntimeError("An image must be set with .set_image(...) before mask prediction.")

        device = get_device(self.model)

        reshaped_boxes = np.empty((len(boxes), 4))
        for i, box in enumerate(boxes):
            reshaped_boxes[i] = self.apply_boxes(box)

        box_torch = torch.as_tensor(reshaped_boxes, dtype=torch.float, device=device)

        if timer is not None:
            timer.start("evit decoder")

        masks, iou_preds, _ = self.predict_torch(
            None,
            None,
            box_torch,
            None,
            multimask_output,
            return_logits=return_logits,
        )

        if timer is not None:
            timer.stop("evit decoder")

                                                         
        best_idx = torch.argmax(iou_preds, dim=1)
        masks = masks[torch.arange(masks.shape[0]), best_idx, :, :].unsqueeze(1)
        iou_preds = iou_preds[torch.arange(masks.shape[0]), best_idx].unsqueeze(1)

        return masks, iou_preds
