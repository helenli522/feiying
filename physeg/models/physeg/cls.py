import torch
import torch.nn as nn

from physeg.models.physeg.backbone import CoreVisionBackbone, PhySegLargeBackbone
from physeg.models.nn import ConvLayer, LinearLayer, SequentialOps
from physeg.models.utils import build_kwargs_from_config

__all__ = [
    "PhySegCls",
                          
    "physeg_cls_b0",
    "physeg_cls_b1",
    "physeg_cls_b2",
    "physeg_cls_b3",
                          
    "physeg_cls_l1",
    "physeg_cls_l2",
    "physeg_cls_l3",
]


class ClsHead(SequentialOps):
    def __init__(
        self,
        in_channels: int,
        width_list: list[int],
        n_classes=1000,
        dropout=0.0,
        norm="bn2d",
        act_func="hswish",
        fid="stage_final",
    ):
        ops = [
            ConvLayer(in_channels, width_list[0], 1, norm=norm, act_func=act_func),
            nn.AdaptiveAvgPool2d(output_size=1),
            LinearLayer(width_list[0], width_list[1], False, norm="ln", act_func=act_func),
            LinearLayer(width_list[1], n_classes, True, dropout, None, None),
        ]
        super().__init__(ops)

        self.fid = fid

    def forward(self, feed_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        x = feed_dict[self.fid]
        return SequentialOps.forward(self, x)


class PhySegCls(nn.Module):
    def __init__(self, backbone: CoreVisionBackbone | PhySegLargeBackbone, head: ClsHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feed_dict = self.backbone(x)
        output = self.head(feed_dict)
        return output


def physeg_cls_b0(**kwargs) -> PhySegCls:
    from physeg.models.physeg.backbone import physeg_backbone_b0

    backbone = physeg_backbone_b0(**kwargs)

    head = ClsHead(
        in_channels=128,
        width_list=[1024, 1280],
        **build_kwargs_from_config(kwargs, ClsHead),
    )
    model = PhySegCls(backbone, head)
    return model


def physeg_cls_b1(**kwargs) -> PhySegCls:
    from physeg.models.physeg.backbone import physeg_backbone_b1

    backbone = physeg_backbone_b1(**kwargs)

    head = ClsHead(
        in_channels=256,
        width_list=[1536, 1600],
        **build_kwargs_from_config(kwargs, ClsHead),
    )
    model = PhySegCls(backbone, head)
    return model


def physeg_cls_b2(**kwargs) -> PhySegCls:
    from physeg.models.physeg.backbone import physeg_backbone_b2

    backbone = physeg_backbone_b2(**kwargs)

    head = ClsHead(
        in_channels=384,
        width_list=[2304, 2560],
        **build_kwargs_from_config(kwargs, ClsHead),
    )
    model = PhySegCls(backbone, head)
    return model


def physeg_cls_b3(**kwargs) -> PhySegCls:
    from physeg.models.physeg.backbone import physeg_backbone_b3

    backbone = physeg_backbone_b3(**kwargs)

    head = ClsHead(
        in_channels=512,
        width_list=[2304, 2560],
        **build_kwargs_from_config(kwargs, ClsHead),
    )
    model = PhySegCls(backbone, head)
    return model


def physeg_cls_l1(**kwargs) -> PhySegCls:
    from physeg.models.physeg.backbone import physeg_backbone_l1

    backbone = physeg_backbone_l1(**kwargs)

    head = ClsHead(
        in_channels=512,
        width_list=[3072, 3200],
        act_func="gelu",
        **build_kwargs_from_config(kwargs, ClsHead),
    )
    model = PhySegCls(backbone, head)
    return model


def physeg_cls_l2(**kwargs) -> PhySegCls:
    from physeg.models.physeg.backbone import physeg_backbone_l2

    backbone = physeg_backbone_l2(**kwargs)

    head = ClsHead(
        in_channels=512,
        width_list=[3072, 3200],
        act_func="gelu",
        **build_kwargs_from_config(kwargs, ClsHead),
    )
    model = PhySegCls(backbone, head)
    return model


def physeg_cls_l3(**kwargs) -> PhySegCls:
    from physeg.models.physeg.backbone import physeg_backbone_l3

    backbone = physeg_backbone_l3(**kwargs)

    head = ClsHead(
        in_channels=1024,
        width_list=[6144, 6400],
        act_func="gelu",
        **build_kwargs_from_config(kwargs, ClsHead),
    )
    model = PhySegCls(backbone, head)
    return model
