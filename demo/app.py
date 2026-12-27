# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""Face parsing demo for Hugging Face Spaces: UniFace finds the faces, a SegFormer model splits each into its parts."""

import hashlib
import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from threading import Lock

import gradio as gr
import numpy as np
import spaces  # must come before torch
import torch
from PIL import Image
from spaces.zero import ZeroGPUClientError
from transformers import pipeline
from uniface import SCRFD, RetinaFace
from uniface.constants import RetinaFaceWeights, SCRFDWeights
from uniface.draw import FACE_PARSING_COLORS, FACE_PARSING_LABELS

ASSETS = Path(__file__).parent / 'assets'
# A folder that outlives restarts, like a mounted bucket. Each day gets a folder with its uploaded photos and a usage
# file with a line for each run. Without it nothing is kept and the info box does not mention it
UPLOADS = os.environ.get('FACE_PARSING_UPLOADS')
USAGE_LOCK = Lock()
PHOTO_LOCK = Lock()
PHOTOS_NOTE = """
<p>Uploaded photos may be kept for a while to check the results, then deleted. Examples are not saved.</p>
"""
# The GitHub mark from Octicons
GITHUB_ICON = """<svg viewBox="0 0 16 16" aria-hidden="true">
<path fill="currentColor" d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0
1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95
0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2
.27-1.53-1.03-2.2-.82 -2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64
3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55 -2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82
1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8
8-8Z"/></svg>"""
# The filled star from Octicons
STAR = """
<a href="https://github.com/yakhyo/face-parsing" target="_blank" rel="noopener">
<svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 .25a.75.75 0 0 1 .673.418l1.882
3.815 4.21.612a.75.75 0 0 1 .416 1.279l-3.046 2.97.719 4.192a.751.751 0 0 1-1.088.791L8 12.347l-3.766 1.98a.75.75 0 0
1-1.088-.79l.72-4.194L.818 6.374a.75.75 0 0 1 .416-1.28l4.21-.611L7.327.668A.75.75 0 0 1 8 .25Z"/></svg>
<span>Star<span> on GitHub</span></span></a>
"""
TITLE = f"""
<h2><a href="https://github.com/yakhyo/face-parsing" target="_blank" rel="noopener">Face Parsing</a></h2>
<div class="repo"><a href="https://github.com/yakhyo/face-parsing" target="_blank" rel="noopener">
{GITHUB_ICON}github.com/yakhyo/face-parsing</a></div>
"""
ABOUT = f"""
<button type="button" aria-label="About this demo">i</button>
<div><section>
<strong>About this demo</strong>
<p>A detector finds the faces, then a SegFormer model splits each one into 19 classes. The SegFormer models are for
non-commercial use only. Point at a name under the result to see that part alone.</p>
{PHOTOS_NOTE if UPLOADS else ''}
<p><a href="https://huggingface.co/collections/yakhyo/face-parsing-6b32025156fa5f01acc4ab43" target="_blank"
rel="noopener">Models</a> ·
<a href="https://github.com/yakhyo/face-parsing" target="_blank" rel="noopener">Training code</a> ·
<a href="https://github.com/yakhyo/uniface" target="_blank" rel="noopener">UniFace</a></p>
</section></div>
"""

MODELS = {f'SegFormer-B{size}': f'yakhyo/face-parsing-segformer-b{size}' for size in (0, 1, 2)}
CLOTH = FACE_PARSING_LABELS.index('cloth')
NAMES = {
    'l_brow': 'left brow',
    'r_brow': 'right brow',
    'l_eye': 'left eye',
    'r_eye': 'right eye',
    'eye_g': 'glasses',
    'l_ear': 'left ear',
    'r_ear': 'right ear',
    'ear_r': 'earring',
    'u_lip': 'upper lip',
    'l_lip': 'lower lip',
    'neck_l': 'necklace',
    'cloth': 'clothing',
}
PARTS = [NAMES.get(label, label) for label in FACE_PARSING_LABELS]
# Read as RGB, these are the colors of the pictures in the face-parsing repository
COLORS = {part: '#{:02x}{:02x}{:02x}'.format(*color) for part, color in zip(PARTS, FACE_PARSING_COLORS, strict=True)}
STRENGTH = 0.5  # of the colors over the photo
MAX_FACES = 20
MAX_SIDE = 1280  # larger photos are made smaller, the models see 512x512 anyway

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
PARSERS = {
    (name, device): pipeline('image-segmentation', model=repo, device=device)
    for name, repo in MODELS.items()
    for device in {DEVICE, 'cpu'}
}
# Name -> model, weights and what the list says about it
DETECTORS = {
    'SCRFD 2.5G': (SCRFD, SCRFDWeights.SCRFD_2_5G_KPS, 'fastest'),
    'SCRFD 10G': (SCRFD, SCRFDWeights.SCRFD_10G_KPS, 'more accurate'),
    'RetinaFace MobileNetV2': (RetinaFace, RetinaFaceWeights.MNET_V2, 'good for close-ups'),
    'RetinaFace ResNet34': (RetinaFace, RetinaFaceWeights.RESNET34, 'best for close-ups, slower'),
}
LOADED = {name: cls(model_name=weights) for name, (cls, weights, _) in DETECTORS.items()}

# The header is the one of the UniFace demo. Gradio has no switch, so the Dark checkbox is drawn as one.
# A backslash at the end of a line joins it with the next, so the icons stay one line in the CSS.
# Without the fullscreen rule, Gradio puts the colors of the enlarged result below the photo, outside the screen.
# The hover rule stops it from fading the colors while the mouse is over the photo
THEME = gr.themes.Default().set(block_info_text_color='*neutral_600')
CSS = """
#top { align-items: center }
#dark .block { padding: 4px 0; border: 0; background: none }
#title .html-container, #about .html-container { padding: 0; overflow: visible }
#title h2 { margin: 0; font-size: var(--text-xl); font-weight: 600; line-height: 1.3 }
#title a { color: inherit; text-decoration: none }
#title a:hover { text-decoration: underline }
#title .repo { display: flex; flex-wrap: wrap; gap: 2px 12px; margin-top: 2px; font-size: var(--text-sm);
    line-height: 20px; color: var(--block-info-text-color) }
#title .repo a { display: inline-flex; align-items: flex-start; gap: 6px }
#title .repo svg { flex: none; margin-top: 3px }  /* in the middle of the first line */
#title svg { width: 14px; height: 14px }
#about { position: relative; flex: none; width: auto; min-width: 0 !important; overflow: visible !important }
#about button { display: block; position: relative; width: 18px; height: 18px; border: 1px solid currentColor;
    border-radius: 50%; font-size: 11px; line-height: 1; color: var(--block-info-text-color) }
#about button::after { content: ''; position: absolute; inset: -8px }  /* easier to tap */
#about button + div { display: none; position: absolute; z-index: 100; top: 100%; right: 0; padding-top: 8px }
#about:is(:hover, :focus-within) button + div { display: block }
#about section { width: min(290px, 80vw); padding: 12px 14px; border: 1px solid var(--border-color-primary);
    border-radius: 8px; background: var(--background-fill-primary); box-shadow: var(--shadow-drop-lg);
    font-size: var(--text-sm) }
#about p { margin: 8px 0 0 }
#about a { color: var(--link-text-color); text-decoration: underline }
#star { flex: none; width: auto; min-width: 0 !important }
#star .html-container { padding: 0 }
#star a { display: flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 6px;
    font-size: var(--text-sm); border: 1px solid var(--border-color-primary); color: inherit; text-decoration: none }
#star a:hover { border-color: var(--color-accent) }
#star svg { width: 14px; height: 14px; color: var(--color-accent) }
.detector { border: 0 !important; background: none !important; overflow: visible !important }
.detector .wrap-inner { padding: 2.5px 12px !important; border: 1px solid var(--checkbox-label-border-color);
    border-radius: var(--radius-sm); background: var(--checkbox-label-background-fill) }  /* as tall as the buttons */
#dark span { position: absolute; clip-path: inset(50%) }
#dark input { width: 40px; height: 22px; padding: 1px; border: 1px solid #a1a1aa80; border-radius: 11px;
    background: #a1a1aa30 }
#dark input::before { content: ''; display: block; width: 18px; height: 18px; border-radius: 50%;
    background: white url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' \
fill='none' stroke='%2352525b' stroke-width='2' stroke-linecap='round'%3E%3Cpath d='M8 12a4 4 0 1 0 8 0 4 4 0 1 \
0-8 0M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M6.3 17.7l-1.4 1.4M19.1 4.9l-1.4 \
1.4'/%3E%3C/svg%3E") center / 11px no-repeat }
#dark input:checked::before { margin-left: 18px; background-color: black; background-size: 10px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' \
fill='white' stroke='white' stroke-width='2' stroke-linejoin='round'%3E%3Cpath d='M12 3a6 6 0 0 0 9 9 9 9 0 1 \
1-9-9Z'/%3E%3C/svg%3E") }
html:has(body.dark) { color-scheme: dark }
.result .image-container:hover .mask:not(.active, .inactive) { opacity: .85 }
.result.fullscreen img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain }
@media (max-width: 800px) {
    fieldset { --checkbox-label-padding: 4px 8px; --checkbox-label-text-size: 13px; --checkbox-label-gap: 6px }
    .detector { flex-grow: 1 !important }
    .photo { height: 260px !important }
    #top { position: relative; align-items: flex-start }
    #about { margin-top: 6px }
    #title .repo { margin-top: 10px }  /* room for the star button, which is on the right of this line */
    #star { position: absolute; right: 0; bottom: -3px }
}
@media (max-width: 374px) { #star span span { display: none } }
"""
# Room for the Hugging Face badge. It is here because Gradio changes rules for body inside @media in CSS
HEAD = """
<style>
@media (min-width: 801px) { body:has(#huggingface-space-header) #about { margin-right: 320px !important } }
@media (max-width: 800px) { body:has(#huggingface-space-header) #top { margin-top: 48px } }
</style>
"""
TO_RESULT = """() => { if (innerWidth <= 800)
    document.querySelector('.result')?.scrollIntoView({behavior: 'smooth', block: 'center'}) }"""


def regions(faces, width, height):
    """The part of the photo to parse for each face, wide enough for long hair."""
    boxes = []
    for x1, y1, x2, y2 in (face.bbox for face in faces):
        dx, dy, top = (x2 - x1) * 0.6, (y2 - y1) * 0.6, (y2 - y1) * 0.7
        boxes.append((int(max(x1 - dx, 0)), int(max(y1 - top, 0)), int(min(x2 + dx, width)), int(min(y2 + dy, height))))
    return [box for box in boxes if box[0] < box[2] and box[1] < box[3]]  # a face box can lie outside the photo


def segment(name, crops, device='cpu'):
    """A map of class IDs for each crop."""
    maps = []
    for crop, found in zip(crops, PARSERS[name, device](crops), strict=True):
        labels = np.zeros(crop.size[::-1], np.uint8)
        for part in found:
            labels[np.asarray(part['mask']) > 0] = FACE_PARSING_LABELS.index(part['label'])
        maps.append(labels)
    return maps


@spaces.GPU(duration=15)
def segment_on_gpu(name, crops):
    return segment(name, crops, DEVICE)


# Gradio's Image sends two change events for one upload, and on the Space both run at the same time. So a page's repeat
# of its last run is skipped, which is noted before the work starts. API calls always run
LAST_RUN = {}  # page session -> (model, detector, photo name)
LAST_RUN_LOCK = Lock()


def run(name, photo, detector, request: gr.Request):
    """Parse every face in the photo, once for each upload. Returns the photo with one mask per part."""
    if photo is None or name not in MODELS or detector not in DETECTORS:
        LAST_RUN.pop(request.session_hash, None)  # the same photo uploaded again after clearing runs again
        return None
    key = (name, detector, digest(photo))
    page = request.session_hash if request.headers.get('x-gradio-user') == 'app' else None
    if page:
        with LAST_RUN_LOCK:
            if LAST_RUN.get(page) == key:
                return gr.skip()
            LAST_RUN[page] = key
    if UPLOADS:
        keep_photo(photo)  # API photos too. A page's photo was stored when it was uploaded
    try:
        return parse(name, photo, detector, key[2], request)
    except Exception:
        LAST_RUN.pop(page, None)  # so the same photo can be tried again
        raise


def parse(name, photo, detector, photo_name, request):
    """Parse every face in the photo. Returns the photo with one mask per part."""
    image = Image.fromarray(photo)
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    width, height = image.size

    faces = LOADED[detector].detect(np.asarray(image)[..., ::-1].copy(), max_num=MAX_FACES)
    boxes = regions(faces, width, height)
    if not boxes:
        count(request, name, detector, photo_name, 0, None)
        gr.Info(
            f'{detector} found no faces. Try another face detector, or a photo where the whole face is visible and '
            'well lit.'
        )
        return image, []

    x1, y1, x2, y2 = boxes[0]
    portrait = len(boxes) == 1 and (x2 - x1) * (y2 - y1) > 0.5 * width * height
    if portrait:
        boxes = [(0, 0, width, height)]

    crops = [image.crop(box) for box in boxes]
    device = 'gpu' if DEVICE == 'cuda' else 'cpu'
    try:
        parts = segment_on_gpu(name, crops)
    except ZeroGPUClientError as error:  # a visitor gets only a few GPU runs a day, the CPU is slower but always there
        print(f'Using the CPU: {error}')
        parts = segment(name, crops)
        device = 'cpu'
    count(request, name, detector, photo_name, len(crops), device)

    labels = np.zeros((height, width), np.uint8)
    for (x1, y1, x2, y2), part in zip(boxes, parts, strict=True):
        if not portrait:  # clothing would end in a straight line at the edge of the crop
            part[part == CLOTH] = 0
        np.copyto(labels[y1:y2, x1:x2], part, where=part > 0)

    found = [int(i) for i in np.unique(labels) if i]
    return image, [((labels == i) * STRENGTH, PARTS[i]) for i in found]


def digest(photo):
    """Name of a photo's file, made from its pixels, so the same photo is stored once a day."""
    return hashlib.sha256(photo.tobytes()).hexdigest()[:32]


# Example photos are never stored. They are read the way Gradio reads a photo, so the names match
READ = gr.Image(type='numpy', render=False).preprocess
SAMPLES = {digest(READ(gr.Image.data_model(path=str(path)))) for path in ASSETS.glob('*.jpg')} if UPLOADS else set()


def keep_photo(photo):
    """Store a photo in today's folder, once. Examples are skipped."""
    if photo is None or (name := digest(photo)) in SAMPLES:
        return
    try:
        folder = Path(UPLOADS, str(date.today()))
        folder.mkdir(parents=True, exist_ok=True)
        with PHOTO_LOCK:  # the upload and the run of one photo can store it at the same moment
            if not (folder / f'{name}.jpg').exists():
                Image.fromarray(photo).save(folder / f'{name}.jpg', quality=95)
    except OSError as error:  # the result is still shown
        print(f'Photo {name} was not saved: {error}')


def count(request, model, detector, name, faces, device):
    """Add a line about one run to today's usage file. A photo that is not an example gets the name of its file."""
    if not UPLOADS:
        return
    line = {
        'time': datetime.now(UTC).isoformat(timespec='seconds'),
        # app is this page, api is gradio_client or another client, mcp is an MCP client
        'source': request.headers.get('x-gradio-user', 'other'),
        'model': model,
        'detector': detector,
        'example': name in SAMPLES,
        'faces': faces,
        'device': device,
    }
    if name not in SAMPLES:
        line['photo'] = name
    try:
        folder = Path(UPLOADS, str(date.today()))
        folder.mkdir(parents=True, exist_ok=True)
        with USAGE_LOCK, open(folder / 'usage.jsonl', 'a') as file:
            file.write(json.dumps(line) + '\n')
    except OSError as error:  # the result is still shown
        print(f'Usage not saved: {error}')


# Gradio's own copies of uploaded photos are deleted after an hour
with gr.Blocks(title='Face Parsing', fill_width=True, delete_cache=(3600, 3600)) as demo:
    with gr.Row(elem_id='top'):
        gr.HTML(TITLE, elem_id='title', apply_default_css=False)
        gr.HTML(STAR, elem_id='star', apply_default_css=False)
        with gr.Column(scale=0, min_width=40, elem_id='dark'):
            dark = gr.Checkbox(label='Dark', container=False)
        gr.HTML(ABOUT, elem_id='about', apply_default_css=False)
        dark.input(None, dark, js="(on) => { document.body.classList.toggle('dark', on) }")
        demo.load(None, None, dark, js="() => document.body.classList.contains('dark')")
    with gr.Row():  # on the left, the messages at the top right would cover them
        model = gr.Radio(
            [(name[-2:], name) for name in MODELS],
            value='SegFormer-B0',
            info='SegFormer size: B0 is the fastest, B2 is the most accurate',
            show_label=False,
            container=False,
            scale=0,
            min_width=320,
        )
        detector = gr.Dropdown(
            [(f'{name} ({note})', name) for name, (*_, note) in DETECTORS.items()],
            value='SCRFD 2.5G',
            info='Face detector: try another one if a face is missed',
            show_label=False,
            container=False,
            filterable=False,
            scale=0,
            min_width=320,
            elem_classes='detector',
        )
    with gr.Row():
        with gr.Column():
            photo = gr.Image(label='Photo', type='numpy', height=480, elem_classes='photo')
            names = ('woman_red_hair', 'man_glasses', 'woman_earrings', 'man_beard', 'woman_curly_hair')
            samples = [str(ASSETS / f'{name}.jpg') for name in names]
            gr.Examples(samples, photo, label='Examples').dataset.click(None, None, None, js=TO_RESULT)
        result = gr.AnnotatedImage(label='Result', height=480, color_map=COLORS, elem_classes='result')
    photo.upload(None, None, None, js=TO_RESULT)
    if UPLOADS:  # files, the camera and pasted photos. Examples are not uploads
        photo.upload(keep_photo, photo, show_progress='hidden')
    gr.on(
        [photo.change, model.change, detector.change], run, [model, photo, detector], result, trigger_mode='always_last'
    )
    demo.load(lambda: samples[0], None, photo)  # open with a result instead of an empty page

if __name__ == '__main__':
    demo.launch(theme=THEME, css=CSS, head=HEAD, footer_links=[])
