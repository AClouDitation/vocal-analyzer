"""Standalone Hugging Face ZeroGPU Space for AI Vocal Separation.

Exposes a single Gradio API endpoint (``/separate_vocals``) that runs
BS-RoFormer, Mel-Band RoFormer, MDX-Net, or HTDemucs on free ZeroGPU hardware.

Called remotely by the Vocal Analyzer FastAPI backend via ``gradio_client`` when
``VOCAL_ANALYZER_SEPARATION_SPACE`` is configured.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Disable Gradio SSR mode for smoother ZeroGPU compatibility.
os.environ.setdefault("GRADIO_SSR_MODE", "false")

# IMPORTANT: `spaces` must be imported BEFORE `torch` or `audio_separator`.
import spaces  # noqa: E402, I001
import gradio as gr  # noqa: E402, I001

MODEL_FILES: dict[str, str] = {
    "bs_roformer_1297": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "mel_roformer_1143": "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
    "mel_roformer_karaoke": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    "mdx_voc_ft": "UVR-MDX-NET-Voc_FT.onnx",
    "htdemucs_ft": "htdemucs_ft.yaml",
}

DEFAULT_MODEL_ID = "bs_roformer_1297"
MODEL_DIR = Path(os.environ.get("AUDIO_SEPARATOR_MODEL_DIR", "/tmp/vocal_analyzer_models"))
OUTPUT_ROOT = Path(os.environ.get("AUDIO_SEPARATOR_OUTPUT_DIR", "/tmp/vocal_analyzer_outputs"))


def _resolve_model_filename(model_id: str) -> str:
    key = (model_id or "").strip()
    if key in MODEL_FILES:
        return MODEL_FILES[key]
    if key in MODEL_FILES.values():
        return key
    return MODEL_FILES[DEFAULT_MODEL_ID]


@spaces.GPU(duration=90)
def separate_vocals(audio_path: str, model_id: str = DEFAULT_MODEL_ID) -> str:
    """Separate lead vocals from an input audio file using ZeroGPU acceleration."""
    if not audio_path:
        raise gr.Error("Please provide an input audio file.")

    from audio_separator.separator import Separator

    model_filename = _resolve_model_filename(model_id)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_dir = Path(tempfile.mkdtemp(prefix="sep_", dir=str(OUTPUT_ROOT)))

    separator = Separator(
        output_dir=str(out_dir),
        model_file_dir=str(MODEL_DIR),
        output_format="WAV",
        output_single_stem="Vocals",
        use_soundfile=True,
        use_autocast=True,
    )
    separator.load_model(model_filename=model_filename)
    outputs = separator.separate(audio_path)
    if not outputs:
        raise gr.Error(f"Model {model_filename} produced no output files.")

    resolved = [Path(p) if Path(p).is_absolute() else (out_dir / p) for p in outputs]
    vocal_file = next(
        (p for p in resolved if "vocal" in p.name.lower() and p.exists()),
        next((p for p in resolved if p.exists()), None),
    )
    if vocal_file is None:
        raise gr.Error(f"Separated vocal stem not found in output: {outputs}")

    return str(vocal_file)


with gr.Blocks(title="Vocal Analyzer · ZeroGPU Vocal Separator") as demo:
    gr.Markdown(
        "# Vocal Analyzer · ZeroGPU Vocal Separator\n"
        "Microservice backend for **Vocal Analyzer** providing GPU-accelerated vocal stem "
        "extraction (`BS-RoFormer`, `Mel-Band RoFormer`, `MDX-Net`, `HTDemucs`)."
    )
    with gr.Row():
        audio_in = gr.Audio(label="Input Audio", type="filepath")
        audio_out = gr.Audio(label="Isolated Vocals (WAV)", type="filepath")
    model_select = gr.Dropdown(
        choices=list(MODEL_FILES.keys()),
        value=DEFAULT_MODEL_ID,
        label="Separation Model",
    )
    run_btn = gr.Button("Separate Vocals", variant="primary")

    run_btn.click(
        fn=separate_vocals,
        inputs=[audio_in, model_select],
        outputs=[audio_out],
        api_name="separate_vocals",
    )


if __name__ == "__main__":
    demo.queue(max_size=16).launch(ssr_mode=False)
