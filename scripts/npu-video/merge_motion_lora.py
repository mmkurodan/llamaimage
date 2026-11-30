"""Merges an AnimateDiff motion LoRA (diffusers format, guoyww/animatediff-motion-lora-*) into a
diffusers motion module file: W += scale * up @ down for each attention projection.

  python merge_motion_lora.py MOTION.safetensors LORA.safetensors OUT.safetensors [scale]
"""
import sys

from safetensors.torch import load_file, save_file

mo, lo, out = sys.argv[1:4]
scale = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
m = load_file(mo)
lora = load_file(lo)
n = 0
for k in lora:
    if not k.endswith("_lora.down.weight"):
        continue
    up = lora[k.replace(".down.", ".up.")].float()
    down = lora[k].float()
    # unet.X.attn1.processor.to_k_lora.down.weight -> X.attn1.to_k.weight (to_out -> to_out.0)
    base = k[len("unet."):].replace(".processor.", ".").replace("_lora.down.weight", "")
    target = base + (".0.weight" if base.endswith("to_out") else ".weight")
    if target not in m:
        sys.exit(f"missing {target}")
    m[target] = (m[target].float() + scale * (up @ down)).to(m[target].dtype)
    n += 1
save_file(m, out)
print(f"merged {n} LoRA pairs (scale {scale})")
