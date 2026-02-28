from typing import Callable, Optional

from physeg.models.physeg import (
    PhySegModel,
    physeg_model_l0,
    physeg_model_l1,
    physeg_model_l2,
    physeg_model_xl0,
    physeg_model_xl1,
)
from physeg.models.nn.norm import set_norm_eps
from physeg.models.utils import load_state_dict_from_file

__all__ = ["create_physeg_model"]


REGISTERED_PHYSEG_MODEL: dict[str, tuple[Callable, float, str]] = {
    "physeg-model-l0": (physeg_model_l0, 1e-6, "assets/checkpoints/physeg_model/physeg_model_l0.pt"),
    "physeg-model-l1": (physeg_model_l1, 1e-6, "assets/checkpoints/physeg_model/physeg_model_l1.pt"),
    "physeg-model-l2": (physeg_model_l2, 1e-6, "assets/checkpoints/physeg_model/physeg_model_l2.pt"),
    "physeg-model-xl0": (physeg_model_xl0, 1e-6, "assets/checkpoints/physeg_model/physeg_model_xl0.pt"),
    "physeg-model-xl1": (physeg_model_xl1, 1e-6, "assets/checkpoints/physeg_model/physeg_model_xl1.pt"),
}


def create_physeg_model(
    name: str, pretrained=True, weight_url: Optional[str] = None, **kwargs
) -> PhySegModel:
    if name not in REGISTERED_PHYSEG_MODEL:
        raise ValueError(
            f"Cannot find {name} in the model zoo. List of models: {list(REGISTERED_PHYSEG_MODEL.keys())}"
        )
    else:
        model_cls, norm_eps, default_pt = REGISTERED_PHYSEG_MODEL[name]
        model = model_cls(**kwargs)
        set_norm_eps(model, norm_eps)
        weight_url = default_pt if weight_url is None else weight_url

    if pretrained:
        if weight_url is None:
            raise ValueError(f"Cannot find the pretrained weight of {name}.")
        else:
            weight = load_state_dict_from_file(weight_url)
            model.load_state_dict(weight)
    return model
