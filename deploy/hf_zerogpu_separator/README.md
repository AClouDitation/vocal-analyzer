---
title: Vocal Analyzer Separator
emoji: 🎤
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.23.3
app_file: app.py
suggested_hardware: zero-a10g
license: other
license_name: mitnc-1.0
license_link: LICENSE
pinned: false
---

# Vocal Analyzer · ZeroGPU Vocal Separator

Standalone Gradio ZeroGPU worker for [Vocal Analyzer](https://github.com/AClouDitation/vocal-analyzer).

## Supported Models (`model_id`)

- `bs_roformer_1297` — BS-RoFormer 1297 (default flagship)
- `mel_roformer_1143` — Mel-Band RoFormer 1143
- `mel_roformer_karaoke` — Mel-Band RoFormer Karaoke (lead vocal only)
- `mdx_voc_ft` — UVR-MDX-NET Voc FT (fast ONNX)
- `htdemucs_ft` — HTDemucs v4 Fine-Tuned

## API Endpoint

Exposes `/separate_vocals` for `gradio_client`:

```python
from gradio_client import Client, handle_file

client = Client("<your-hf-username>/vocal-analyzer-separator")
wav_path = client.predict(
    audio_path=handle_file("song.mp3"),
    model_id="bs_roformer_1297",
    api_name="/separate_vocals",
)
```
