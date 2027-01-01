from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, dropout=0.0):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(cin,cout,3,padding=1,bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout,cout,3,padding=1,bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout>0 else nn.Identity(),
        )
    def forward(self,x): return self.net(x)


class Encoder(nn.Module):
    def __init__(self, cin, channels=(32,64,128,256), dropout=0.05):
        super().__init__(); self.blocks=nn.ModuleList(); prev=cin
        for i,c in enumerate(channels):
            self.blocks.append(ConvBlock(prev,c,dropout if i>=2 else 0)); prev=c
        self.pool=nn.MaxPool2d(2)
    def forward(self,x):
        feats=[]
        for i,b in enumerate(self.blocks):
            x=b(x); feats.append(x)
            if i<len(self.blocks)-1: x=self.pool(x)
        return feats


class Decoder(nn.Module):
    def __init__(self, channels=(32,64,128,256), dropout=0.05):
        super().__init__(); rev=list(channels)[::-1]
        self.ups=nn.ModuleList(); self.blocks=nn.ModuleList()
        cur=rev[0]
        for skip in rev[1:]:
            self.ups.append(nn.ConvTranspose2d(cur,skip,2,2)); self.blocks.append(ConvBlock(skip*2,skip,dropout)); cur=skip
        self.head=nn.Conv2d(cur,1,1)
    def forward(self,feats):
        x=feats[-1]
        for j,(up,block) in enumerate(zip(self.ups,self.blocks)):
            x=up(x); skip=feats[-2-j]
            if x.shape[-2:]!=skip.shape[-2:]: x=F.interpolate(x,size=skip.shape[-2:],mode="bilinear",align_corners=False)
            x=block(torch.cat([x,skip],1))
        return self.head(x)


class SimpleUNet(nn.Module):
    def __init__(self,in_channels,base=32,dropout=0.05):
        super().__init__(); ch=(base,base*2,base*4,base*8); self.encoder=Encoder(in_channels,ch,dropout); self.decoder=Decoder(ch,dropout)
    def forward(self,x): return self.decoder(self.encoder(x))


class EarlyFusionUNet(nn.Module):
    def __init__(self,sar_channels,opt_channels,base=32,dropout=0.05):
        super().__init__(); self.net=SimpleUNet(sar_channels+opt_channels,base,dropout)
    def forward(self,sar,opt): return self.net(torch.cat([sar,opt],1))


class GatedFusionUNet(nn.Module):
    """Two-stream, multi-scale learnable gated fusion from the thesis.

    At scale l: g_l = sigmoid(Conv1x1([P_sar, P_opt]));
    F_l = g_l * P_sar + (1-g_l) * P_opt.
    """
    def __init__(self,sar_channels,opt_channels,base=32,dropout=0.10,learnable_gates=True):
        super().__init__(); ch=(base,base*2,base*4,base*8)
        self.sar_encoder=Encoder(sar_channels,ch,dropout); self.opt_encoder=Encoder(opt_channels,ch,dropout)
        self.sar_proj=nn.ModuleList([nn.Conv2d(c,c,1) for c in ch]); self.opt_proj=nn.ModuleList([nn.Conv2d(c,c,1) for c in ch])
        self.gates=nn.ModuleList([nn.Conv2d(2*c,c,1) for c in ch]); self.learnable_gates=learnable_gates
        self.decoder=Decoder(ch,dropout); self.last_gates=[]
    def forward(self,sar,opt,return_gates=False):
        fs=self.sar_encoder(sar); fo=self.opt_encoder(opt); fused=[]; gates=[]
        for a,b,ps,po,g in zip(fs,fo,self.sar_proj,self.opt_proj,self.gates):
            a=ps(a); b=po(b)
            w=torch.sigmoid(g(torch.cat([a,b],1))) if self.learnable_gates else torch.full_like(a,0.5)
            fused.append(w*a+(1-w)*b); gates.append(w)
        self.last_gates=gates
        logits=self.decoder(fused)
        return (logits,gates) if return_gates else logits


def build_model(name, sar_channels, opt_channels=1, dropout=0.1):
    key=name.lower().replace("-","_")
    if key in {"gated","gated_fusion","dual_stream_gated"}: return GatedFusionUNet(sar_channels,opt_channels,dropout=dropout,learnable_gates=True)
    if key in {"no_gate","dual_stream_nogate"}: return GatedFusionUNet(sar_channels,opt_channels,dropout=dropout,learnable_gates=False)
    if key in {"early","early_fusion"}: return EarlyFusionUNet(sar_channels,opt_channels,dropout=dropout)
    if key in {"simple_unet","unet_custom"}: return SimpleUNet(sar_channels,dropout=dropout)
    if key in {"unet","deeplabv3plus","segformer"}:
        try:
            import segmentation_models_pytorch as smp
        except Exception as e:
            raise RuntimeError("segmentation-models-pytorch is required for UNet/DeepLabV3+/SegFormer. Install requirements.txt") from e
        if key=="unet": return smp.Unet("resnet34",encoder_weights="imagenet",in_channels=sar_channels,classes=1)
        if key=="deeplabv3plus": return smp.DeepLabV3Plus("resnet34",encoder_weights="imagenet",in_channels=sar_channels,classes=1)
        if key=="segformer":
            if not hasattr(smp,"Segformer"):
                raise RuntimeError("Installed segmentation-models-pytorch has no Segformer class; use a release that provides it or set model=unet_custom.")
            return smp.Segformer("mit_b0",encoder_weights="imagenet",in_channels=sar_channels,classes=1)
    raise ValueError(f"Unknown model: {name}")


def forward_model(model,name,sar,opt):
    key=name.lower().replace("-","_")
    if key in {"gated","gated_fusion","dual_stream_gated","no_gate","dual_stream_nogate","early","early_fusion"}: return model(sar,opt)
    return model(sar)


def enable_dropout(model):
    for m in model.modules():
        if isinstance(m,(nn.Dropout,nn.Dropout2d,nn.Dropout3d)):
            m.train()
