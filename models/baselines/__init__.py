from .dgcnn import DGCNN
from .pointnet import PointNet
from .pointnet2 import PointNet2

__all__ = ["DGCNN", "PointNet", "PointNet2", "RepSurf"]


def __getattr__(name: str):
    if name == "RepSurf":
        from .repsurf.models.repsurf.repsurf_ssg_umb import RepSurf

        return RepSurf
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
