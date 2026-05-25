from ..builder import DETECTORS
from .my_cascade_rcnn_htc import MyCascadeRCNNHTC


@DETECTORS.register_module()
class MyHybridTaskCascade(MyCascadeRCNNHTC):
    """Implementation of `HTC <https://arxiv.org/abs/1901.07518>`_"""

    def __init__(self, **kwargs):
        super(MyHybridTaskCascade, self).__init__(**kwargs)

    @property
    def with_semantic(self):
        """bool: whether the detector has a semantic head"""
        return self.roi_head.with_semantic
