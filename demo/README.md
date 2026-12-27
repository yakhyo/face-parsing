---
title: Face Parsing
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: other
license_name: non-commercial
license_link: https://huggingface.co/yakhyo/face-parsing-segformer-b2#license
pinned: false
short_description: Split a face into skin, eyes, lips, hair and more
models:
  - yakhyo/face-parsing-segformer-b0
  - yakhyo/face-parsing-segformer-b1
  - yakhyo/face-parsing-segformer-b2
---

Demo of the [face parsing models](https://huggingface.co/collections/yakhyo/face-parsing-6b32025156fa5f01acc4ab43) from
[yakhyo/face-parsing](https://github.com/yakhyo/face-parsing). [UniFace](https://github.com/yakhyo/uniface) finds the faces.

Run it locally:

```bash
pip install gradio==6.34.0 -r requirements.txt
python app.py
```
