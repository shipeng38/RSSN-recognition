# ppocr/modeling/necks/ppsa_fpn.py
"""
PPSA-FPN: Position-aware Spatial and Channel Attention FPN
Author: shipeng
Paper: Enhanced Recognition of Low-Discernibility Railway Sleeper Serial Numbers 
       via Dual-Stage Adaptive Image Enhancement and Position Prior-Guided Detection
Based on: PaddleOCR (https://github.com/PaddlePaddle/PaddleOCR)
License: Apache 2.0
 
Main contributions:
- Spatial attention with position prior
- Small target enhancement (STE) module
"""

import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.nn import initializer as init
from paddle.nn import Conv2D, MaxPool2D, AdaptiveAvgPool2D, BatchNorm2D
from paddle.nn.initializer import KaimingNormal
from paddle.nn.initializer import Constant
from paddle.nn.initializer import Normal
from paddle import ParamAttr

__all__ = ['PPSAFPN']


class SSAModule(nn.Layer):
    """空间注意力模块 (Spatial Squeeze and Attention Module)
    
    该模块关注特征图的空间位置信息，特别是编号常出现的中上部和中下部区域
    
    参数:
        in_channels (int): 输入特征通道数
        reduction (int): 通道减少因子
        kernel_size (int): 卷积核大小
        prior_weight (bool): 是否使用先验位置权重
    """
    def __init__(self, in_channels, reduction=4, kernel_size=7, prior_weight=True):
        super(SSAModule, self).__init__()
        self.prior_weight = prior_weight
        
        # 通道压缩
        self.channel_squeeze = nn.Conv2D(
            in_channels=in_channels,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0
        )
        
        # 空间卷积
        self.spatial_conv = nn.Conv2D(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size//2
        )
        
        # 位置先验权重，增强中上和中下部区域
        if prior_weight:
            # 先验位置注意力权重将在forward中生成
            self.initialize_prior = True
            self.register_buffer('prior', None)
            
    def get_position_prior(self, h, w):
        """生成2D位置先验权重，匹配实际ROI分布"""
        center_h = h // 2
        center_w = w // 2
        
        # Y方向网格
        y = paddle.arange(0, h, dtype='float32')
        # X方向网格
        x = paddle.arange(0, w, dtype='float32')
        
        # Y方向: 双高斯权重 - 根据实际ROI分布分析结果
        # 调整后：上部高斯中心在0.15×中心高度，下部在1.35×中心高度
        # 减小标准差到0.2，使注意力更集中
        upper_center = center_h * 0.15
        lower_center = center_h * 1.35
        y_std = h * 0.2
        
        upper_gaussian = paddle.exp(-((y - upper_center) ** 2) / (2 * y_std ** 2))
        lower_gaussian = paddle.exp(-((y - lower_center) ** 2) / (2 * y_std ** 2))
        
        # 根据数据中上下区域目标比例，加权融合两个高斯
        upper_weight = 0.6
        lower_weight = 0.4
        y_weight = upper_weight * upper_gaussian + lower_weight * lower_gaussian
        
        # X方向: 也使用双高斯，关注中心略左和略右两侧
        left_center = center_w * 0.8
        right_center = center_w * 1.2
        x_std = w * 0.25
        
        left_gaussian = paddle.exp(-((x - left_center) ** 2) / (2 * x_std ** 2))
        right_gaussian = paddle.exp(-((x - right_center) ** 2) / (2 * x_std ** 2))
        x_weight = paddle.maximum(left_gaussian, right_gaussian)
        
        # 创建2D先验权重
        y_weight = y_weight.reshape([-1, 1])
        x_weight = x_weight.reshape([1, -1])
        
        # 矩阵乘法生成2D权重
        prior = paddle.matmul(y_weight, x_weight)
        prior = prior.reshape([1, 1, h, w])
        
        return prior
            
    def forward(self, inputs):
        b, c, h, w = inputs.shape
        
        # 初始化先验权重 (仅执行一次)
        if self.prior_weight and (self.prior is None or self.initialize_prior):
            self.prior = self.get_position_prior(h, w)
            self.initialize_prior = False
        
        # 通道压缩：将所有通道压缩为一个通道的特征图
        spatial_map = self.channel_squeeze(inputs)
        
        # 空间注意力处理
        spatial_map = self.spatial_conv(spatial_map)
        
        # 应用先验位置权重
        if self.prior_weight and self.prior is not None:
            # 确保先验权重大小与特征图一致
            if self.prior.shape[2:] != spatial_map.shape[2:]:
                self.prior = self.get_position_prior(h, w)
            spatial_map = spatial_map * self.prior
            
        # 使用sigmoid激活得到空间注意力权重
        spatial_attention = F.sigmoid(spatial_map)
        
        # 对原始输入特征应用空间注意力
        outputs = inputs * spatial_attention
        
        return outputs


class SEModule(nn.Layer):
    """通道注意力模块 (Squeeze-and-Excitation Module)
    
    从MobileNetV3中复制的SEModule，用于通道注意力
    """
    def __init__(self, in_channels, reduction=4):
        super(SEModule, self).__init__()
        if "npu" in paddle.device.get_device():
            self.avg_pool = nn.AvgPool2D(kernel_size=1, stride=1)
        else:
            self.avg_pool = nn.AdaptiveAvgPool2D(1)
        self.conv1 = nn.Conv2D(
            in_channels=in_channels,
            out_channels=in_channels // reduction,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.conv2 = nn.Conv2D(
            in_channels=in_channels // reduction,
            out_channels=in_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

    def forward(self, inputs):
        outputs = self.avg_pool(inputs)
        outputs = self.conv1(outputs)
        outputs = F.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = F.hardsigmoid(outputs, slope=0.2, offset=0.5)
        return inputs * outputs


class SSALayer(nn.Layer):
    """空间与通道注意力融合层"""
    def __init__(self, in_channels, out_channels, kernel_size, shortcut=True, use_channel=True, use_spatial=True):
        super(SSALayer, self).__init__()
        weight_attr = paddle.nn.initializer.KaimingUniform()
        self.out_channels = out_channels
        self.in_conv = nn.Conv2D(
            in_channels=in_channels,
            out_channels=self.out_channels,
            kernel_size=kernel_size,
            padding=int(kernel_size // 2),
            weight_attr=ParamAttr(initializer=weight_attr),
            bias_attr=False,
        )
        
        self.use_channel = use_channel
        self.use_spatial = use_spatial
        
        # 通道注意力
        if use_channel:
            self.channel_att = SEModule(self.out_channels)
        
        # 空间注意力
        if use_spatial:
            self.spatial_att = SSAModule(self.out_channels)
            
        self.shortcut = shortcut

    def forward(self, ins):
        x = self.in_conv(ins)
        identity = x
        
        # 应用通道注意力
        if self.use_channel:
            x = self.channel_att(x)
            
        # 应用空间注意力
        if self.use_spatial:
            x = self.spatial_att(x)
            
        # 残差连接
        if self.shortcut:
            out = identity + x
        else:
            out = x
            
        return out


class PPSAFPN(nn.Layer):
    """空间注意力增强特征金字塔网络
    
    该网络是对原有RSEFPN的改进，加入了空间注意力机制，
    特别关注图像中编号常出现的中上部和中下部区域，
    并增强了对小尺寸目标(35*85)的检测能力
    """
    def __init__(self, in_channels, out_channels, shortcut=True, use_channel=True, use_spatial=True, 
                 small_target_enhance=True, **kwargs):
        super(PPSAFPN, self).__init__()
        self.out_channels = out_channels
        self.ins_conv = nn.LayerList()
        self.inp_conv = nn.LayerList()
        # 强制关闭小目标增强功能
        self.small_target_enhance = False
        
        for i in range(len(in_channels)):
            self.ins_conv.append(
                SSALayer(
                    in_channels[i], 
                    out_channels, 
                    kernel_size=1, 
                    shortcut=shortcut,
                    use_channel=use_channel,
                    use_spatial=use_spatial
                )
            )
            self.inp_conv.append(
                SSALayer(
                    out_channels, 
                    out_channels // 4, 
                    kernel_size=3, 
                    shortcut=shortcut,
                    use_channel=use_channel,
                    use_spatial=use_spatial
                )
            )
            
        if self.small_target_enhance:
            # 高分辨率特征处理 (1/4特征)
            self.small_target_conv_high = nn.Sequential(
                nn.Conv2D(
                    in_channels=out_channels, 
                    out_channels=out_channels//2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                nn.BatchNorm2D(out_channels//2),
                nn.ReLU(),
                nn.Conv2D(
                    in_channels=out_channels//2, 
                    out_channels=out_channels//4,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                nn.BatchNorm2D(out_channels//4),
                nn.ReLU(),
            )
            
            # 中等分辨率特征处理 (1/8特征)
            self.small_target_conv_mid = nn.Sequential(
                nn.Conv2D(
                    in_channels=out_channels, 
                    out_channels=out_channels//2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                nn.BatchNorm2D(out_channels//2),
                nn.ReLU(),
                nn.Conv2D(
                    in_channels=out_channels//2, 
                    out_channels=out_channels//4,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                nn.BatchNorm2D(out_channels//4),
                nn.ReLU(),
            )
            
            # 小目标注意力机制
            self.small_attention = nn.Sequential(
                nn.Conv2D(
                    in_channels=out_channels//4,
                    out_channels=out_channels//8,
                    kernel_size=3,
                    stride=1,
                    padding=1
                ),
                nn.BatchNorm2D(out_channels//8),
                nn.ReLU(),
                nn.Conv2D(
                    in_channels=out_channels//8,
                    out_channels=1,
                    kernel_size=1,
                    stride=1,
                    padding=0
                ),
                nn.Sigmoid()
            )
            
            # 小目标专用分支
            self.small_target_branch = nn.Sequential(
                nn.Conv2D(
                    in_channels=out_channels, 
                    out_channels=out_channels//2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                nn.BatchNorm2D(out_channels//2),
                nn.ReLU(),
                nn.Conv2D(
                    in_channels=out_channels//2, 
                    out_channels=out_channels//4,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                nn.BatchNorm2D(out_channels//4),
                nn.ReLU(),
            )

    def forward(self, x):
        c2, c3, c4, c5 = x

        in5 = self.ins_conv[3](c5)
        in4 = self.ins_conv[2](c4)
        in3 = self.ins_conv[1](c3)
        in2 = self.ins_conv[0](c2)

        out4 = in4 + F.upsample(
            in5, scale_factor=2, mode="nearest", align_mode=1
        )  # 1/16
        out3 = in3 + F.upsample(
            out4, scale_factor=2, mode="nearest", align_mode=1
        )  # 1/8
        out2 = in2 + F.upsample(
            out3, scale_factor=2, mode="nearest", align_mode=1
        )  # 1/4
        
        if self.small_target_enhance:
            # 多尺度特征融合增强小目标
            small_feature_high = self.small_target_conv_high(out2)  # 1/4特征
            small_feature_mid = self.small_target_conv_mid(out3)    # 1/8特征
            small_feature_mid = F.upsample(small_feature_mid, scale_factor=2, mode="bilinear", align_mode=1)
            
            # 融合不同尺度特征
            small_feature = small_feature_high + small_feature_mid * 0.5
            
            # 生成注意力权重
            small_attention = self.small_attention(small_feature)
            
            # 增强小目标特征，增加增强系数从1变为2.5
            enhanced_out2 = out2 * (1 + 2.5 * small_attention)
            
            # 主干特征处理
            p2_main = self.inp_conv[0](enhanced_out2)
            
            # 小目标专用分支处理
            p2_small = self.small_target_branch(out2)
            
            # 融合两个分支
            p2 = p2_main + p2_small * small_attention
        else:
            p2 = self.inp_conv[0](out2)

        p5 = self.inp_conv[3](in5)
        p4 = self.inp_conv[2](out4)
        p3 = self.inp_conv[1](out3)

        p5 = F.upsample(p5, scale_factor=8, mode="nearest", align_mode=1)
        p4 = F.upsample(p4, scale_factor=4, mode="nearest", align_mode=1)
        p3 = F.upsample(p3, scale_factor=2, mode="nearest", align_mode=1)

        return paddle.concat([p2, p3, p4, p5], axis=1)
