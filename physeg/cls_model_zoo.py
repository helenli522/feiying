from typing import Callable, Optional

from physeg.models.physeg import (
    PhySegCls,
    physeg_cls_b0,
    physeg_cls_b1,
    physeg_cls_b2,
    physeg_cls_b3,
    physeg_cls_l1,
    physeg_cls_l2,
    physeg_cls_l3,
)
from physeg.models.nn.norm import set_norm_eps
from physeg.models.utils import load_state_dict_from_file

__all__ = ["create_physeg_cls_model"]


REGISTERED_PHYSEG_CLS_MODEL: dict[str, tuple[Callable, float, Optional[str]]] = {
    "physeg-b0": (physeg_cls_b0, 1e-5, None),
    "physeg-b0-r224": (physeg_cls_b0, 1e-5, "assets/checkpoints/physeg_cls/physeg_b0_r224.pt"),
                                                                                                                      
    "physeg-b1": (physeg_cls_b1, 1e-5, None),
    "physeg-b1-r224": (physeg_cls_b1, 1e-5, "assets/checkpoints/physeg_cls/physeg_b1_r224.pt"),
    "physeg-b1-r256": (physeg_cls_b1, 1e-5, "assets/checkpoints/physeg_cls/physeg_b1_r256.pt"),
    "physeg-b1-r288": (physeg_cls_b1, 1e-5, "assets/checkpoints/physeg_cls/physeg_b1_r288.pt"),
                                                                                                                      
    "physeg-b2": (physeg_cls_b2, 1e-5, None),
    "physeg-b2-r224": (physeg_cls_b2, 1e-5, "assets/checkpoints/physeg_cls/physeg_b2_r224.pt"),
    "physeg-b2-r256": (physeg_cls_b2, 1e-5, "assets/checkpoints/physeg_cls/physeg_b2_r256.pt"),
    "physeg-b2-r288": (physeg_cls_b2, 1e-5, "assets/checkpoints/physeg_cls/physeg_b2_r288.pt"),
                                                                                                                      
    "physeg-b3": (physeg_cls_b3, 1e-5, None),
    "physeg-b3-r224": (physeg_cls_b3, 1e-5, "assets/checkpoints/physeg_cls/physeg_b3_r224.pt"),
    "physeg-b3-r256": (physeg_cls_b3, 1e-5, "assets/checkpoints/physeg_cls/physeg_b3_r256.pt"),
    "physeg-b3-r288": (physeg_cls_b3, 1e-5, "assets/checkpoints/physeg_cls/physeg_b3_r288.pt"),
                                                                                                                      
    "physeg-l1": (physeg_cls_l1, 1e-7, None),
    "physeg-l1-r224": (physeg_cls_l1, 1e-7, "assets/checkpoints/physeg_cls/physeg_l1_r224.pt"),
                                                                                                                      
    "physeg-l2": (physeg_cls_l2, 1e-7, None),
    "physeg-l2-r224": (physeg_cls_l2, 1e-7, "assets/checkpoints/physeg_cls/physeg_l2_r224.pt"),
    "physeg-l2-r256": (physeg_cls_l2, 1e-7, "assets/checkpoints/physeg_cls/physeg_l2_r256.pt"),
    "physeg-l2-r288": (physeg_cls_l2, 1e-7, "assets/checkpoints/physeg_cls/physeg_l2_r288.pt"),
    "physeg-l2-r320": (physeg_cls_l2, 1e-7, "assets/checkpoints/physeg_cls/physeg_l2_r320.pt"),
    "physeg-l2-r384": (physeg_cls_l2, 1e-7, "assets/checkpoints/physeg_cls/physeg_l2_r384.pt"),
                                                                                                                      
    "physeg-l3": (physeg_cls_l3, 1e-7, None),
    "physeg-l3-r224": (physeg_cls_l3, 1e-7, "assets/checkpoints/physeg_cls/physeg_l3_r224.pt"),
    "physeg-l3-r256": (physeg_cls_l3, 1e-7, "assets/checkpoints/physeg_cls/physeg_l3_r256.pt"),
    "physeg-l3-r288": (physeg_cls_l3, 1e-7, "assets/checkpoints/physeg_cls/physeg_l3_r288.pt"),
    "physeg-l3-r320": (physeg_cls_l3, 1e-7, "assets/checkpoints/physeg_cls/physeg_l3_r320.pt"),
    "physeg-l3-r384": (physeg_cls_l3, 1e-7, "assets/checkpoints/physeg_cls/physeg_l3_r384.pt"),
}


def create_physeg_cls_model(
    name: str, pretrained=True, weight_url: Optional[str] = None, **kwargs
) -> PhySegCls:
    if name not in REGISTERED_PHYSEG_CLS_MODEL:
        raise ValueError(
            f"Cannot find {name} in the model zoo. List of models: {list(REGISTERED_PHYSEG_CLS_MODEL.keys())}"
        )
    else:
        model_cls, norm_eps, default_pt = REGISTERED_PHYSEG_CLS_MODEL[name]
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
