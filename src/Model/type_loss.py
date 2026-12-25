import torch.nn.functional as F


def weighted_causal_loss(logits, labels, type_mask, weight):
    """Mean next-token CE normalized by the sum of supervised token weights."""
    if type_mask is None or type_mask.shape != labels.shape:
        raise ValueError('B4_weighted requires a type_mask aligned with labels')
    targets = labels[:, 1:]
    ce = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets,
                         reduction='none', ignore_index=-100)
    if isinstance(weight, tuple):
        lookup = ce.new_tensor((1., *weight))
        weights = lookup[type_mask[:, 1:].long()] * targets.ne(-100)
    else:
        weights = (1 + (weight - 1) * type_mask[:, 1:].float()) * targets.ne(-100)
    return (ce * weights).sum() / weights.sum().clamp_min(1)
