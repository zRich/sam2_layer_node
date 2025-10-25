# __init__.py for SAM2AutoLayerNode

# 引入节点映射
from .sam2_layer_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# 对外公开
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

# 可选：如果需要将来扩展文档或网页前端目录
WEB_DIRECTORY = "./web"
__all__.append("WEB_DIRECTORY")

