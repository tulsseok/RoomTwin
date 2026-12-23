"""Video assembly (0 calls). Tiny corner label only (no other text).
  mj | bl30 <png dir 1920x1080 @30fps> <out.mp4>                    -> label 'MuJoCo' | 'Blender'
  bl   <png dir (every STEP-th path frame, any size)> <STEP> <out.mp4> -> lanczos to 1920x1080, ffmpeg minterpolate to 30 fps, label 'Blender'
  cmp  <cam_photo.json> <mj photo dir> <bl photo dir> <out.mp4>       -> photo | MuJoCo | Blender per scan keyframe (upright), 10 fps
  sheet <mp4> <out.png> [n]                                          -> n evenly spaced frames (contact sheet)"""
import sys, os, json, subprocess, tempfile
from PIL import Image, ImageDraw, ImageFont
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
f18 = ImageFont.truetype(FONT, 18, index=1)


def label(im, text):
    d = ImageDraw.Draw(im); w = d.textlength(text, font=f18)
    d.rectangle([im.width - w - 18, im.height - 34, im.width - 6, im.height - 8], fill=(0, 0, 0))
    d.text((im.width - w - 12, im.height - 35), text, font=f18, fill=(235, 235, 235)); return im


def enc(dirp, fps, out, vf=None):
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', f'{dirp}/%04d.png']
    if vf: cmd += ['-vf', vf]
    subprocess.run(cmd + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-r', '30', out], check=True)


mode = sys.argv[1]
if mode in ('mj', 'bl30'):                     # every path frame rendered at 1920x1080 / 30 fps (bl30: the Blender walk, no interpolation)
    src, out = sys.argv[2:4]; tmp = tempfile.mkdtemp(dir=os.path.dirname(out) or '.')
    for i, f in enumerate(sorted(os.listdir(src))):
        label(Image.open(f'{src}/{f}').convert('RGB'), 'MuJoCo' if mode == 'mj' else 'Blender').save(f'{tmp}/{i:04d}.png')
    enc(tmp, 30, out)
elif mode == 'bl':
    src, step, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]; tmp = tempfile.mkdtemp(dir=os.path.dirname(out) or '.')
    fs = sorted(os.listdir(src))
    for i, f in enumerate(fs):
        Image.open(f'{src}/{f}').convert('RGB').resize((1920, 1080), Image.LANCZOS).save(f'{tmp}/{i:04d}.png')
    mid = out + '.mid.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(30 / step), '-i', f'{tmp}/%04d.png', '-vf', 'minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:vsbmc=1',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16', mid], check=True)
    t2 = tempfile.mkdtemp(dir=os.path.dirname(out) or '.')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mid, f'{t2}/%04d.png'], check=True)
    for f in sorted(os.listdir(t2)):
        label(Image.open(f'{t2}/{f}').convert('RGB'), 'Blender').save(f'{t2}/{f}')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-start_number', '1', '-i', f'{t2}/%04d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', out], check=True)
elif mode == 'cmp':
    cp, mjd, bld, out = sys.argv[2:6]; tmp = tempfile.mkdtemp(dir=os.path.dirname(out) or '.')
    C = json.load(open(cp))
    w0, h0 = Image.open(C[0]['image']).size                     # panel size from the photo's own aspect
    PH = int(min(1000, 600 * w0 / h0)); PW = PH * h0 // w0; G = (1920 - 3 * PW) // 4   # 4:3 -> 800 x 600; 16:9 -> 1000 x 562
    for i, c in enumerate(C):
        S = Image.new('RGB', (1920, 1080), (0, 0, 0))
        pans = [(Image.open(c['image']).convert('RGB'), 'photo'), (Image.open(f'{mjd}/{i:04d}.png').convert('RGB'), 'MuJoCo'), (Image.open(f'{bld}/{i:04d}.png').convert('RGB'), 'Blender')]
        for j, (im, t) in enumerate(pans):
            im = label(im.resize((640, 640 * h0 // w0), Image.LANCZOS).rotate(-90, expand=True).resize((PW, PH), Image.LANCZOS), t)
            S.paste(im, (G + j * (PW + G), (1080 - PH) // 2))
        S.save(f'{tmp}/{i:04d}.png')
    enc(tmp, 10, out)
elif mode == 'sheet':
    mp4, out = sys.argv[2:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    tmp = tempfile.mkdtemp()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp4, f'{tmp}/%05d.png'], check=True)
    fs = sorted(os.listdir(tmp)); pick = [fs[int(k * (len(fs) - 1) / (n - 1))] for k in range(n)]
    cols = 4; rows = (n + cols - 1) // cols; S = Image.new('RGB', (cols * 480, rows * 270), (255, 255, 255))
    for k, f in enumerate(pick):
        S.paste(Image.open(f'{tmp}/{f}').convert('RGB').resize((480, 270)), ((k % cols) * 480, (k // cols) * 270))
    S.save(out); print(len(fs), 'frames')
