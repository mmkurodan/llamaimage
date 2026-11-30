"""Motion scale: multiplies every motion module's proj_out (the temporal transformer's residual
output) by S, so the temporal layers move the frames more (like AnimateDiff "motion scale").

  python scale_motion.py IN.safetensors OUT.safetensors S
"""
import sys

from safetensors.torch import load_file, save_file

src, dst, s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t = load_file(src)
n = 0
for k in list(t):
    if "motion_modules" in k and ".proj_out." in k:
        t[k] = (t[k].float() * s).to(t[k].dtype)
        n += 1
save_file(t, dst)
print(f"scaled {n} tensors by {s}")
