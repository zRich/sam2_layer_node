# sam2_layer_node.py

import torch
import numpy as np
from PIL import Image
import traceback
import os
from typing import List, Dict, Any, Optional, Tuple
import logging

# 导入 ComfyUI 的 folder_paths 模块
import folder_paths

# 设置日志
logger = logging.getLogger(__name__)

# 延迟导入 SAM2
SAM2_IMPORTED = False
SAM2_IMPORT_ERROR = None
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    SAM2_IMPORTED = True
except Exception as e:
    SAM2_IMPORT_ERROR = str(e)
    logger.error(f"SAM2 模块导入失败: {e}")

# 注册 SAM2 模型文件夹路径
if "sam2" not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["sam2"] = (
        [os.path.join(folder_paths.models_dir, "sam2")], 
        folder_paths.supported_pt_extensions
    )

# 如果 sams 文件夹不存在，也添加进去（兼容性）
if "sams" not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["sams"] = (
        [os.path.join(folder_paths.models_dir, "sams")], 
        folder_paths.supported_pt_extensions
    )

# SAM2 配置文件映射
SAM2_CONFIG_MAPPING = {
    "hiera_tiny": "sam2_hiera_t.yaml",
    "hiera_small": "sam2_hiera_s.yaml", 
    "hiera_base_plus": "sam2_hiera_b+.yaml",
    "hiera_large": "sam2_hiera_l.yaml"
}

# 默认配置文件
DEFAULT_CONFIG = "sam2_hiera_b+.yaml"


def get_config_path(model_name: str) -> str:
    """
    根据模型名称获取配置文件路径
    
    Args:
        model_name: 模型文件名
        
    Returns:
        配置文件的完整路径
        
    Raises:
        FileNotFoundError: 如果配置文件不存在
    """
    # 获取当前脚本目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    configs_dir = os.path.join(script_dir, "configs")
    
    # 根据模型名称推断配置文件
    config_filename = DEFAULT_CONFIG
    for key, config in SAM2_CONFIG_MAPPING.items():
        if key in model_name.lower():
            config_filename = config
            break
    
    config_path = os.path.join(configs_dir, config_filename)
    
    # 检查配置文件是否存在
    if not os.path.exists(config_path):
        # 如果指定配置不存在，尝试使用默认配置
        default_config_path = os.path.join(configs_dir, DEFAULT_CONFIG)
        if os.path.exists(default_config_path):
            logger.warning(f"配置文件 {config_path} 不存在，使用默认配置 {default_config_path}")
            return default_config_path
        else:
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    return config_path


def get_sam2_models() -> List[str]:
    """获取可用的 SAM2 模型列表"""
    models = []
    
    # 使用 folder_paths 获取 sam2 模型
    try:
        sam2_models = folder_paths.get_filename_list("sam2")
        if sam2_models:
            models.extend(sam2_models)
    except Exception as e:
        logger.debug(f"获取 sam2 模型列表失败: {e}")
    
    # 使用 folder_paths 获取 sams 模型（兼容性）
    try:
        sams_models = folder_paths.get_filename_list("sams")
        if sams_models:
            models.extend(sams_models)
    except Exception as e:
        logger.debug(f"获取 sams 模型列表失败: {e}")
    
    # 去重并排序
    models = sorted(list(set(models)))
    
    # 如果没有找到模型，返回默认值
    if not models:
        models = ["sam2_hiera_base_plus.safetensors"]
    
    return models


def get_model_path(model_name: str) -> Optional[str]:
    """
    获取模型文件的完整路径
    
    Args:
        model_name: 模型文件名
        
    Returns:
        模型文件的完整路径，如果未找到则返回 None
    """
    # 首先尝试从 sam2 文件夹获取
    try:
        model_path = folder_paths.get_full_path("sam2", model_name)
        if model_path and os.path.exists(model_path):
            return model_path
    except Exception as e:
        logger.debug(f"从 sam2 文件夹获取模型失败: {e}")
    
    # 如果没找到，尝试从 sams 文件夹获取
    try:
        model_path = folder_paths.get_full_path("sams", model_name)
        if model_path and os.path.exists(model_path):
            return model_path
    except Exception as e:
        logger.debug(f"从 sams 文件夹获取模型失败: {e}")
    
    return None


class SAM2AutoLayerNode:
    """SAM2 自动图层提取节点"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_name": (
                    get_sam2_models(), 
                    {
                        "default": get_sam2_models()[0] if get_sam2_models() else "sam2_hiera_base_plus.safetensors"
                    }
                ),
                "min_area": ("INT", {"default": 5000, "min": 1, "max": 99999999}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("cutout_layers",)
    FUNCTION = "segment"
    CATEGORY = "SAM2"

    # 类级别的模型缓存
    _model_cache = None
    _device = None
    _cached_model_name = None
    _cached_config_path = None

    @classmethod
    def clear_cache(cls):
        """清除模型缓存"""
        cls._model_cache = None
        cls._device = None
        cls._cached_model_name = None
        cls._cached_config_path = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _validate_inputs(self, image: torch.Tensor, model_name: str, min_area: int) -> Tuple[bool, str]:
        """
        验证输入参数
        
        Returns:
            (is_valid, error_message)
        """
        if image is None or len(image.shape) < 3:
            return False, "输入图像无效"
        
        if not model_name or not isinstance(model_name, str):
            return False, "模型名称无效"
        
        if min_area < 1:
            return False, "最小区域面积必须大于0"
        
        return True, ""

    def _prepare_image(self, image: torch.Tensor) -> np.ndarray:
        """
        准备图像数据
        
        Args:
            image: ComfyUI 图像张量
            
        Returns:
            numpy 格式的图像数组 (H, W, C)
        """
        # 转换为 numpy 数组
        image_np = (image[0].cpu().numpy() * 255).astype(np.uint8)
        
        # 处理通道顺序
        if len(image_np.shape) == 3:
            if image_np.shape[0] == 3:  # C,H,W -> H,W,C
                image_np = np.transpose(image_np, (1, 2, 0))
            elif image_np.shape[2] == 1:  # H,W,1 -> H,W,3
                image_np = np.repeat(image_np, 3, axis=2)
        elif len(image_np.shape) == 2:  # H,W -> H,W,3
            image_np = np.stack([image_np] * 3, axis=2)
        
        return image_np

    def _load_model(self, model_name: str, device: torch.device) -> bool:
        """
        加载 SAM2 模型
        
        Args:
            model_name: 模型名称
            device: 计算设备
            
        Returns:
            是否加载成功
        """
        try:
            # 获取模型路径
            model_path = get_model_path(model_name)
            if model_path is None:
                logger.error(f"无法找到模型文件: {model_name}")
                return False
            
            # 获取配置文件路径
            config_path = get_config_path(model_name)
            
            logger.info(f"加载 SAM2 模型: {model_name}")
            logger.info(f"模型路径: {model_path}")
            logger.info(f"配置路径: {config_path}")
            
            # 使用 Hydra 初始化配置目录
            from hydra import initialize_config_dir, compose
            from hydra.core.global_hydra import GlobalHydra
            
            # 获取配置目录和文件名
            config_dir = os.path.dirname(config_path)
            config_name = os.path.basename(config_path)
            
            # 清除现有的 Hydra 实例（如果存在）
            if GlobalHydra().is_initialized():
                GlobalHydra.instance().clear()
            
            # 构建 SAM2 模型
            with initialize_config_dir(config_dir=config_dir, version_base=None):
                # 检查模型文件格式并相应处理
                if model_path.endswith('.safetensors'):
                    # 对于 safetensors 文件，需要特殊处理
                    from safetensors.torch import load_file
                    
                    # 先创建模型结构
                    cfg = compose(config_name=config_name)
                    from omegaconf import OmegaConf
                    from hydra.utils import instantiate
                    OmegaConf.resolve(cfg)
                    sam2_model = instantiate(cfg.model, _recursive_=True)
                    
                    # 加载 safetensors 权重
                    state_dict = load_file(model_path)
                    missing_keys, unexpected_keys = sam2_model.load_state_dict(state_dict, strict=False)
                    if missing_keys:
                        logger.warning(f"Missing keys: {missing_keys}")
                    if unexpected_keys:
                        logger.warning(f"Unexpected keys: {unexpected_keys}")
                    
                    sam2_model = sam2_model.to(device)
                    sam2_model.eval()
                else:
                    # 对于 .pt 文件，使用原始方法
                    sam2_model = build_sam2(config_name, model_path, device=device)
            
            # 创建 AutomaticMaskGenerator
            self._model_cache = SAM2AutomaticMaskGenerator(sam2_model)
            self._device = device
            self._cached_model_name = model_name
            self._cached_config_path = config_path
            
            logger.info("SAM2 模型加载成功")
            return True
            
        except Exception as e:
            logger.error(f"SAM2 模型加载失败: {e}")
            traceback.print_exc()
            return False

    def _should_reload_model(self, model_name: str, device: torch.device) -> bool:
        """
        检查是否需要重新加载模型
        
        Args:
            model_name: 模型名称
            device: 计算设备
            
        Returns:
            是否需要重新加载
        """
        return (
            self._model_cache is None or 
            self._device != device or 
            self._cached_model_name != model_name
        )

    def _generate_cutout_layers(self, image_np: np.ndarray, masks: List[Dict]) -> torch.Tensor:
        """
        生成抠图图层
        
        Args:
            image_np: 原始图像
            masks: 分割掩码列表
            
        Returns:
            抠图图层张量
        """
        if len(masks) == 0:
            # 如果没有生成任何 mask，返回原始图像作为单层
            rgba = np.zeros((image_np.shape[0], image_np.shape[1], 4), dtype=np.uint8)
            rgba[..., :3] = image_np
            rgba[..., 3] = 255  # 完全不透明
            return torch.tensor(rgba / 255.0, dtype=torch.float32).unsqueeze(0)
        
        # 生成抠图图层
        cutout_layers = []
        
        for mask_data in masks:
            mask = mask_data["segmentation"]
            
            # 生成对应的抠图图层
            rgba = np.zeros((image_np.shape[0], image_np.shape[1], 4), dtype=np.uint8)
            rgba[..., :3] = image_np
            rgba[..., 3] = (mask * 255).astype(np.uint8)
            
            cutout_tensor = torch.tensor(rgba / 255.0, dtype=torch.float32)
            cutout_layers.append(cutout_tensor)
        
        # 将所有抠图图层堆叠成一个 tensor [num_layers, H, W, 4]
        return torch.stack(cutout_layers, dim=0)

    def segment(self, image: torch.Tensor, model_name: str, min_area: int) -> Tuple[torch.Tensor]:
        """
        执行图像分割
        
        Args:
            image: 输入图像
            model_name: 模型名称
            min_area: 最小区域面积
            
        Returns:
            分割后的图层
        """
        logger.info(f"SAM2AutoLayerNode.segment: model_name={model_name}, min_area={min_area}")

        # 检查 SAM2 是否可用
        if not SAM2_IMPORTED:
            error_msg = f"SAM2 模块未导入，无法执行分层。错误: {SAM2_IMPORT_ERROR}"
            logger.error(error_msg)
            return (torch.zeros(1, 64, 64, 4, dtype=torch.float32),)

        # 验证输入
        is_valid, error_msg = self._validate_inputs(image, model_name, min_area)
        if not is_valid:
            logger.error(f"输入验证失败: {error_msg}")
            return (torch.zeros(1, 64, 64, 4, dtype=torch.float32),)

        try:
            # 准备图像数据
            image_np = self._prepare_image(image)
            
            # 选择设备
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # 检查是否需要重新加载模型
            if self._should_reload_model(model_name, device):
                if not self._load_model(model_name, device):
                    return (torch.zeros(1, 64, 64, 4, dtype=torch.float32),)

            # 生成 mask
            logger.info("开始生成分割掩码...")
            masks = self._model_cache.generate(image_np)
            
            # 过滤小区域
            filtered_masks = [m for m in masks if m.get("area", 0) >= min_area]
            logger.info(f"生成了 {len(masks)} 个掩码，过滤后剩余 {len(filtered_masks)} 个")

            # 生成抠图图层
            cutout_layers = self._generate_cutout_layers(image_np, filtered_masks)
            
            return (cutout_layers,)

        except Exception as e:
            logger.error(f"SAM2 分割过程中发生错误: {e}")
            traceback.print_exc()
            return (torch.zeros(1, 64, 64, 4, dtype=torch.float32),)


# 注册节点
NODE_CLASS_MAPPINGS = {
    "SAM2AutoLayer": SAM2AutoLayerNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM2AutoLayer": "SAM2 Auto Layer Extractor"
}

