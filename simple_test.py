#!/usr/bin/env python3
"""
简单测试脚本
"""

import sys
import os

# 添加 ComfyUI 路径
sys.path.insert(0, '/home/rich/dev/ComfyUI')

print("🚀 开始简单测试...")
print("Python 路径:", sys.path[:3])

try:
    # 测试导入 torch
    import torch
    print("✅ torch 导入成功，版本:", torch.__version__)
    print("✅ CUDA 可用:", torch.cuda.is_available())
    
    # 测试导入 sam2
    try:
        import sam2
        print("✅ sam2 模块导入成功")
    except ImportError as e:
        print("❌ sam2 模块导入失败:", e)
    
    # 测试导入我们的节点
    try:
        from sam2_layer_node import SAM2AutoLayerNode
        print("✅ SAM2AutoLayerNode 导入成功")
        
        # 测试节点实例化
        node = SAM2AutoLayerNode()
        print("✅ 节点实例化成功")
        
        # 测试输入类型
        input_types = node.INPUT_TYPES()
        print("✅ 输入类型获取成功:", list(input_types.get("required", {}).keys()))
        
    except Exception as e:
        print("❌ 节点导入或测试失败:", e)
        import traceback
        traceback.print_exc()

except Exception as e:
    print("❌ 基础导入失败:", e)
    import traceback
    traceback.print_exc()

print("🎯 测试完成")