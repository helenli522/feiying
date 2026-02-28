from functools import partial
from typing import Callable, Optional

from physeg.models.physeg import (
    PhySegSeg,
    physeg_seg_b0,
    physeg_seg_b1,
    physeg_seg_b2,
    physeg_seg_b3,
    physeg_seg_l1,
    physeg_seg_l2,
)
from physeg.models.nn.norm import set_norm_eps
from physeg.models.utils import load_state_dict_from_file

__all__ = ["create_physeg_seg_model"]


REGISTERED_PHYSEG_SEG_MODEL: dict[str, tuple[Callable, float, str]] = {
    "physeg-seg-b0-cityscapes": (
        partial(physeg_seg_b0, dataset="cityscapes"),
        1e-5,
        "assets/checkpoints/physeg_seg/physeg_seg_b0_cityscapes.pt",
    ),
    "physeg-seg-b1-cityscapes": (
        partial(physeg_seg_b1, dataset="cityscapes"),
        1e-5,
        "assets/checkpoints/physeg_seg/physeg_seg_b1_cityscapes.pt",
    ),
    "physeg-seg-b2-cityscapes": (
        partial(physeg_seg_b2, dataset="cityscapes"),
        1e-5,
        "assets/checkpoints/physeg_seg/physeg_seg_b2_cityscapes.pt",
    ),
    "physeg-seg-b3-cityscapes": (
        partial(physeg_seg_b3, dataset="cityscapes"),
        1e-5,
        "assets/checkpoints/physeg_seg/physeg_seg_b3_cityscapes.pt",
    ),
                                                                                
    "physeg-seg-l1-cityscapes": (
        partial(physeg_seg_l1, dataset="cityscapes"),
        1e-7,
        "assets/checkpoints/physeg_seg/physeg_seg_l1_cityscapes.pt",
    ),
    "physeg-seg-l2-cityscapes": (
        partial(physeg_seg_l2, dataset="cityscapes"),
        1e-7,
        "assets/checkpoints/physeg_seg/physeg_seg_l2_cityscapes.pt",
    ),
                                                                                
    "physeg-seg-b1-ade20k": (
        partial(physeg_seg_b1, dataset="ade20k"),
        1e-5,
        "assets/checkpoints/physeg_seg/physeg_seg_b1_ade20k.pt",
    ),
    "physeg-seg-b2-ade20k": (
        partial(physeg_seg_b2, dataset="ade20k"),
        1e-5,
        "assets/checkpoints/physeg_seg/physeg_seg_b2_ade20k.pt",
    ),
    "physeg-seg-b3-ade20k": (
        partial(physeg_seg_b3, dataset="ade20k"),
        1e-5,
        "assets/checkpoints/physeg_seg/physeg_seg_b3_ade20k.pt",
    ),
                                                                                
    "physeg-seg-l1-ade20k": (
        partial(physeg_seg_l1, dataset="ade20k"),
        1e-7,
        "assets/checkpoints/physeg_seg/physeg_seg_l1_ade20k.pt",
    ),
    "physeg-seg-l2-ade20k": (
        partial(physeg_seg_l2, dataset="ade20k"),
        1e-7,
        "assets/checkpoints/physeg_seg/physeg_seg_l2_ade20k.pt",
    ),
}


def create_physeg_seg_model(
    name: str, pretrained=True, weight_url: Optional[str] = None, **kwargs
) -> PhySegSeg:
    if name not in REGISTERED_PHYSEG_SEG_MODEL:
        raise ValueError(
            f"Cannot find {name} in the model zoo. List of models: {list(REGISTERED_PHYSEG_SEG_MODEL.keys())}"
        )
    else:
        model_cls, norm_eps, default_pt = REGISTERED_PHYSEG_SEG_MODEL[name]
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
