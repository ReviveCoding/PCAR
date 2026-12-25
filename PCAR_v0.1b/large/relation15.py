"""Direct, signed A/B margin branch. Channelwise readout gains are external to the coupling."""
import torch as t
from pcar_common.qwen import base, fixed, zscore, std, features, roles, prepare


def objective(logit,target,ce=False):
    b=t.nn.functional.binary_cross_entropy_with_logits(logit,target,reduction='none')
    if ce:return b.mean()
    pair=b.reshape(-1,2)
    # Both terms use ordinary supervision. A pair need not have opposite labels.
    return .5*b.mean()+.25*(t.logsumexp(2.*pair,-1)-.6931471805599453).mean()
