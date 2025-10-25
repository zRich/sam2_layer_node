import torch
import numpy as np
from PIL import Image
import traceback

# 延迟导入 SAM2 模块，避免导入时报错
try:
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_IMPORTED = True
except Exception as e:
    print(f"❌ SAM2 模块导入失败: {e}")
    SAM2_IMPORTED = False
    traceback.print_exc()


class SAM2AutoLayerNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_path": ("STRING", {"default": "sam2_hiera_base.safetensors"}),
                "min_area": ("INT", {"default": 5000, "min": 1, "max": 99999999}),
                "output_mode": (["masks", "layer_images"],),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE",)
    RETURN_NAMES = ("masks", "layer_images")
    FUNCTION = "segment"
    CATEGORY = "SAM2"

    # 模型缓存，延迟加载
    _model_cache = None
    _device = None

    def segment(self, image, model_path, min_area, output_mode):
        # 日志输出
        print(f"🟢 SAM2AutoLayerNode.segment() called with model_path={model_path}, min_area={min_area}, output_mode={output_mode}")

        if not SAM2_IMPORTED:
            print("❌ SAM2 模块未成功导入，无法执行分层")
            return (None, None)

        try:
            # 转 numpy / PIL
            image_np = (image[0].cpu().numpy() * 255).astype(np.uint8)
            if image_np.shape[0] == 3:  # C,H,W -> H,W,C
                image_np = np.transpose(image_np, (1, 2, 0))
            pil_image = Image.fromarray(image_np)

            # 选择设备
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if SAM2AutoLayerNode._model_cache is None or SAM2AutoLayerNode._device != device:
                print(f"📦 Loading SAM2 model from: {model_path} on device {device}")
                SAM2AutoLayerNode._model_cache = SAM2AutomaticMaskGenerator(model_path, device=device)
                SAM2AutoLayerNode._device = device
                print("✅ SAM2 model loaded successfully")
            mask_generator = SAM2AutoLayerNode._model_cache

            # 生成 mask
            print("🚀 Generating masks...")
            masks = mask_generator.generate(image_np)
            masks = [m for m in masks if m["area"] >= min_area]
            print(f"✅ {len(masks)} masks generated after filtering by min_area={min_area}")

            if output_mode == "masks":
                comfy_masks = []
                for m in masks:
                    mask_tensor = torch.tensor(m["segmentation"].astype(np.float32)).unsqueeze(0)
                    comfy_masks.append(mask_tensor)
                return (comfy_masks, None)

            elif output_mode == "layer_images":
                layer_images = []
                for m in masks:
                    mask = m["segmentation"]
                    rgba = np.zeros((image_np.shape[0], image_np.shape[1], 4), dtype=np.uint8)
                    rgba[..., :3] = image_np
                    rgba[..., 3] = (mask * 255).astype(np.uint8)
                    layer_images.append(torch.tensor(rgba / 255.0).permute(2,0,1).unsqueeze(0))  # C,H,W
                return (None, layer_images)

        except Exception as e:
            print(f"❌ Error during SAM2 segmentation: {e}")
            traceback.print_exc()
            return (None, None)


# 注册节点
NODE_CLASS_MAPPINGS = {
    "SAM2AutoLayer": SAM2AutoLayerNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM2AutoLayer": "SAM2 Auto Layer Extractor"
}

