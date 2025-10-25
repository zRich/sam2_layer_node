#!/usr/bin/env python3
"""
测试 SAM2 导入和基本功能
"""

import sys
import os
import torch
import numpy as np

# 添加 ComfyUI 路径
sys.path.insert(0, '/home/rich/dev/ComfyUI')

print("🧪 测试 SAM2 导入和基本功能...")

try:
    # 测试基本导入
    import sam2
    print("✅ sam2 模块导入成功")
    
    # 测试具体模块导入
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    print("✅ SAM2 所有必需模块导入成功")
    
    # 测试我们的节点
    from sam2_layer_node import SAM2AutoLayerNode, get_sam2_models, get_config_path
    print("✅ SAM2AutoLayerNode 导入成功")
    
    # 测试节点实例化
    node = SAM2AutoLayerNode()
    print("✅ 节点实例化成功")
    
    # 测试模型列表获取
    models = get_sam2_models()
    print(f"✅ 获取模型列表成功: {models}")
    
    # 测试配置路径获取
    if models:
        config_path = get_config_path(models[0])
        print(f"✅ 获取配置路径成功: {config_path}")
    
    # 测试输入类型
    input_types = node.INPUT_TYPES()
    print(f"✅ 输入类型获取成功: {list(input_types.get('required', {}).keys())}")
    
    print("🎉 所有测试通过！SAM2 节点现在应该可以正常工作了。")
    
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()