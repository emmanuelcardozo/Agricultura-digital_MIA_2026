import torch
from torch import nn
from torch.nn import functional as F


class CEDiceLoss(nn.Module):
    def __init__(self, weights, ce_weight=.5, dice_weight=.5):
        super().__init__()
        self.register_buffer("weights", weights)
        self.ce_weight,self.dice_weight = ce_weight,dice_weight

    def forward(self,logits,target):
        valid=target.ne(255)
        ce=F.cross_entropy(logits,target,weight=self.weights,ignore_index=255)
        one=F.one_hot(target.masked_fill(~valid,0),logits.shape[1]).permute(0,3,1,2).float()*valid[:,None]
        probs=logits.float().softmax(1)*valid[:,None]
        dims=(0,2,3)
        dice=(2*(probs*one).sum(dims)+1e-6)/(probs.sum(dims)+one.sum(dims)+1e-6)
        return self.ce_weight*ce+self.dice_weight*(1-dice.mean())
