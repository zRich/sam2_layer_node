#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
测试 SAM2AutoLayerNode 的下拉选择功能
"""

import sys
import os

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sam2_layer_node import SAM2AutoLayerNode, get_sam2_models

def test_dropdown_functionality():
    """测试下拉选择功能"""
    print("🔍 测试 SAM2 模型下拉选择功能...")
    
    # 测试获取模型列表函数
    print("\n1. 测试 get_sam2_models() 函数:")
    models = get_sam2_models()
    print(f"   找到的模型: {models}")
    print(f"   模型数量: {len(models)}")
    
    # 测试 INPUT_TYPES
    print("\n2. 测试 INPUT_TYPES 配置:")
    input_types = SAM2AutoLayerNode.INPUT_TYPES()
    print(f"   INPUT_TYPES: {input_types}")
    
    # 检查 model_path 是否为 COMBO 类型
    model_path_config = input_types["required"]["model_path"]
    print(f"   model_path 配置: {model_path_config}")
    
    if isinstance(model_path_config, tuple) and len(model_path_config) >= 1:
        if isinstance(model_path_config[0], list):
            print("   ✅ model_path 已成功配置为 COMBO 类型")
            print(f"   可选模型: {model_path_config[0]}")
            
            # 检查默认值
            if len(model_path_config) > 1 and "default" in model_path_config[1]:
                default_model = model_path_config[1]["default"]
                print(f"   默认模型: {default_model}")
                
                if default_model in model_path_config[0]:
                    print("   ✅ 默认模型在可选列表中")
                else:
                    print("   ❌ 默认模型不在可选列表中")
            else:
                print("   ⚠️  未找到默认值配置")
        else:
            print("   ❌ model_path 不是 COMBO 类型")
    else:
        print("   ❌ model_path 配置格式不正确")
    
    # 测试节点实例化
    print("\n3. 测试节点实例化:")
    try:
        node = SAM2AutoLayerNode()
        print("   ✅ 节点实例化成功")
        
        # 检查节点属性
        print(f"   RETURN_TYPES: {node.RETURN_TYPES}")
        print(f"   RETURN_NAMES: {node.RETURN_NAMES}")
        print(f"   FUNCTION: {node.FUNCTION}")
        print(f"   CATEGORY: {node.CATEGORY}")
        
    except Exception as e:
        print(f"   ❌ 节点实例化失败: {e}")
    
    print("\n✅ 下拉选择功能测试完成!")

if __name__ == "__main__":
    test_dropdown_functionality()