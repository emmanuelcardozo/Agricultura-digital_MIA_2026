import torch
from torch import nn
from torch.nn import functional as F


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(inplace=True),
                         nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, num_classes, input_channels=3, encoder_channels=(32,64,128,256), bottleneck_channels=512):
        super().__init__()
        channels = [input_channels,*encoder_channels]
        self.encoder = nn.ModuleList(block(a,b) for a,b in zip(channels,channels[1:]))
        self.bottleneck = block(channels[-1],bottleneck_channels)
        self.decoder = nn.ModuleList()
        previous = bottleneck_channels
        for ch in reversed(encoder_channels):
            self.decoder.append(block(previous+ch,ch))
            previous = ch
        self.head = nn.Conv2d(previous,num_classes,1)

    def forward(self,x):
        skips=[]
        for layer in self.encoder:
            x=layer(x); skips.append(x); x=F.max_pool2d(x,2)
        x=self.bottleneck(x)
        for layer,skip in zip(self.decoder,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False)
            x=layer(torch.cat([x,skip],dim=1))
        return self.head(x)


def architecture(config, nclasses):
    return dict(num_classes=nclasses, **{k:config[k] for k in ["input_channels","encoder_channels","bottleneck_channels"]})
