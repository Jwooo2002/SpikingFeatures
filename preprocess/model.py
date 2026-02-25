import torch
import torch.nn as nn
import timm
from spikingjelly.activation_based import neuron, surrogate


class HybridInferenceModel(nn.Module):
    def __init__(self, model_name, node_type='PLIF', T=4, v_threshold=1.0, tau=2.0):
        super().__init__()
        self.T = T

        # [1] 모델 로드 & Conv 추출
        print(f"[*] Fetching '{model_name}' (Neuron: {node_type})...")
        self.backbone = timm.create_model(model_name, pretrained=True)
        self.front_conv = None
        self.front_bn = nn.Identity()

        # 모델별 구조 탐색 (ResNet, EfficientNet, ConvNeXt, VGG 등)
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
            # VGG, AlexNet 등 - features[0]이 첫 Conv
            if isinstance(self.backbone.features, nn.Sequential):
                self.front_conv = self.backbone.features[0]
                # VGG: features[1]이 보통 BN
                if len(self.backbone.features) > 1 and isinstance(self.backbone.features[1], nn.BatchNorm2d):
                    self.front_bn = self.backbone.features[1]

        if self.front_conv is None: raise ValueError(f"Conv 레이어 탐색 실패: {model_name}")

        # [2] SNN Node 선택 (PLIF vs LIF)
        # 공통 설정: 미분 함수(ATan), 리셋 분리(detach_reset)
        common_kwargs = {
            'v_threshold': v_threshold,
            'surrogate_function': surrogate.ATan(),
            'detach_reset': True
        }

        if node_type.upper() == 'PLIF':
            # PLIF는 시상수(tau)가 학습 가능함 (초기값 init_tau)
            self.snn_node = neuron.ParametricLIFNode(init_tau=tau, **common_kwargs)
        elif node_type.upper() == 'LIF':
            # LIF는 시상수(tau)가 고정됨
            self.snn_node = neuron.LIFNode(tau=tau, **common_kwargs)
        else:
            raise ValueError(f"지원하지 않는 노드 타입입니다: {node_type}")

    def forward(self, x):
        # 1. Conv + BN
        x = self.front_conv(x)
        x = self.front_bn(x)

        # 원본(Float) 저장용 복사
        feature_map_before = x.clone()

        # 2. SNN 변환
        x_seq = x.unsqueeze(0).repeat(self.T, 1, 1, 1, 1)
        out_spikes = self.snn_node(x_seq)

        return feature_map_before, out_spikes