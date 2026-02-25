import torch
import torch.nn as nn
import timm
from spikingjelly.activation_based import neuron, surrogate


class HybridInferenceModel(nn.Module):
    def __init__(self, model_name, node_type='PLIF', T=4, v_threshold=1.5, tau=2.0):
        super().__init__()
        self.T = T

        # [1] Load model & extract first Conv layer
        print(f"[*] Fetching '{model_name}' (Neuron: {node_type})...")
        self.backbone = timm.create_model(model_name, pretrained=True)
        self.front_conv = None
        self.front_bn = nn.Identity()

        # Detect model architecture (ResNet, EfficientNet, ConvNeXt, VGG, etc.)
        if hasattr(self.backbone, 'conv1'):
            # ResNet, DenseNet
            self.front_conv = self.backbone.conv1
            if hasattr(self.backbone, 'bn1'): self.front_bn = self.backbone.bn1
        elif hasattr(self.backbone, 'conv_stem'):
            # EfficientNet, MobileNet
            self.front_conv = self.backbone.conv_stem
            if hasattr(self.backbone, 'bn1'): self.front_bn = self.backbone.bn1
        elif hasattr(self.backbone, 'stem'):
            # ConvNeXt
            if isinstance(self.backbone.stem, nn.Sequential):
                self.front_conv = self.backbone.stem[0]
            else:
                self.front_conv = self.backbone.stem
        elif hasattr(self.backbone, 'features'):
            # VGG, AlexNet etc. - features[0] is the first Conv
            if isinstance(self.backbone.features, nn.Sequential):
                self.front_conv = self.backbone.features[0]
                # VGG: features[1] is usually BN
                if len(self.backbone.features) > 1 and isinstance(self.backbone.features[1], nn.BatchNorm2d):
                    self.front_bn = self.backbone.features[1]

        if self.front_conv is None: raise ValueError(f"Failed to locate Conv layer: {model_name}")

        # [2] Select SNN node type (PLIF vs LIF)
        # Common settings: surrogate gradient (ATan), detached reset
        common_kwargs = {
            'v_threshold': v_threshold,
            'surrogate_function': surrogate.ATan(),
            'detach_reset': True
        }

        if node_type.upper() == 'PLIF':
            # PLIF: learnable time constant (initialized as init_tau)
            self.snn_node = neuron.ParametricLIFNode(init_tau=tau, **common_kwargs)
        elif node_type.upper() == 'LIF':
            # LIF: fixed time constant (tau)
            self.snn_node = neuron.LIFNode(tau=tau, **common_kwargs)
        else:
            raise ValueError(f"Unsupported node type: {node_type}")

    def forward(self, x):
        # 1. Conv + BN
        x = self.front_conv(x)
        x = self.front_bn(x)

        # Save original (float) feature map before SNN
        feature_map_before = x.clone()

        # 2. SNN conversion
        x_seq = x.unsqueeze(0).repeat(self.T, 1, 1, 1, 1)
        out_spikes = self.snn_node(x_seq)

        return feature_map_before, out_spikes
