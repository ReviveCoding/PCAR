"""C4 backbone with an optional pair correction."""
from pcar_common.backbone import HybridBlock as Block, HybridBackbone as LM


class Model(LM):
    def prepare(self, mode):
        if mode not in ('c4/none', 'c4/pair'):
            raise ValueError(mode)
        return self.prepare_c4(mode == 'c4/pair')
