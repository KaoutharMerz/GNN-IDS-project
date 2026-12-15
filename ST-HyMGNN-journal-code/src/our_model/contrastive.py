import torch
from torch import nn
import torch.nn.functional as F


class SupConHNM(nn.Module):
    def __init__(self, temperature=0.2, hard_neg_topk=512):
        super().__init__()
        if temperature <= 0 or hard_neg_topk < 0:
            raise ValueError("Invalid temperature or hard-negative count")
        self.temperature = temperature
        self.topk = hard_neg_topk

    def forward(self, first, second, labels):
        z = F.normalize(torch.cat([first,second]),dim=1)
        labels = torch.cat([labels,labels])
        logits = z @ z.T / self.temperature
        diagonal = torch.eye(len(z),dtype=torch.bool,device=z.device)
        positives = (labels[:,None] == labels[None,:]) & ~diagonal
        negatives = (labels[:,None] != labels[None,:]) & ~diagonal
        if self.topk and self.topk < len(z):
            candidates = logits.detach().masked_fill(~negatives,-torch.inf)
            selected = torch.zeros_like(negatives)
            selected.scatter_(1,candidates.topk(min(self.topk,len(z)-1),dim=1).indices,True)
            negatives &= selected
        allowed = positives | negatives
        counts = positives.sum(1)
        valid = (counts > 0) & allowed.any(1)
        if not valid.any():
            return z.sum() * 0
        denominator = torch.logsumexp(logits.masked_fill(~allowed,-torch.inf),dim=1)
        log_prob = logits - denominator[:,None]
        terms = log_prob.masked_fill(~positives,0).sum(1)
        return -(terms[valid]/counts[valid]).mean()
