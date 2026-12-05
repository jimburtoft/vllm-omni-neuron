# SPDX-License-Identifier: Apache-2.0
"""Frame contact sheets for the mp4s (first / middle / last frame side by side) + VAE round trip of the input.

usage: python frames.py <out_dir> <model_dir> <input.mp4> <videos...>
Writes <out_dir>/<name>_sheet.png per video and roundtrip.mp4 / roundtrip_sheet.png (input -> VAE encode
-> VAE decode, no DiT) to prove the I/O path is correct independent of the transformer weights.
"""
import os, sys
import av
import numpy as np
from PIL import Image

out, model, inp, vids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
os.makedirs(out, exist_ok=True)


def read(path):
    c = av.open(path)
    fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    return fr


def sheet(frames, path):
    idx = [0, len(frames) // 2, len(frames) - 1]
    Image.fromarray(np.concatenate([frames[i] for i in idx], axis=1)).save(path)


for v in vids:
    sheet(read(v), os.path.join(out, os.path.basename(v).replace(".mp4", "_sheet.png")))
    print("sheet", v)

# VAE round trip through the exact pipeline loader + VAE
sys.path.insert(0, os.path.expanduser("~/orsrc/model"))
import torch
from omni_reason._vendor.reason.data.encode import encode_media
from omni_reason.components import OmniReasonVAE

torch.set_num_threads(8)
vae = OmniReasonVAE.from_pretrained(os.path.join(model, "vae"), torch_dtype=torch.bfloat16, local_files_only=True).eval()
with torch.inference_mode():
    lat = encode_media(vae, inp, 25, [(256, 448)], fps=24.0)
    px = vae.decode(lat[None].to(torch.bfloat16)).float()     # (1,3,F,H,W) [-1,1]
v = ((px[0].clamp(-1, 1) + 1) / 2 * 255).to(torch.uint8).permute(1, 2, 3, 0).numpy()
path = os.path.join(out, "roundtrip.mp4")
with av.open(path, "w") as c:
    st = c.add_stream("libx264", rate=24); st.height, st.width, st.pix_fmt = v.shape[1], v.shape[2], "yuv420p"
    for fr in v:
        for pk in st.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
            c.mux(pk)
    for pk in st.encode():
        c.mux(pk)
sheet(list(v), os.path.join(out, "roundtrip_sheet.png"))
src = read(inp)
sheet(src, os.path.join(out, "input_sheet.png"))
print("roundtrip", lat.shape, px.shape)
