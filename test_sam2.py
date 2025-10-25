import sam2
import inspect
import sam2.sam2_image_predictor as sip
import sam2.automatic_mask_generator as amg
print("✅ sam2 version:", getattr(sam2, "__version__", "no version"))
print("📂 Available in sam2.sam2_image_predictor:")
print(dir(sip))
print("\n📂 Available in sam2.automatic_mask_generator:")
print(dir(amg))
print("\n📂 Searching for model builders in sam2:")
for name in dir(sam2):
    if "build" in name.lower() or "model" in name.lower():
        print("  🔍", name)
