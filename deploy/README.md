# Free Cloud Deployment Guide (GitHub Pages + Hugging Face Spaces ZeroGPU)

This setup serves **Vocal Analyzer** for **\$0/month** with GPU-accelerated AI vocal separation (`BS-RoFormer`, `Mel-Band RoFormer`, `MDX-Net`, `HTDemucs`) while keeping local execution (`vocal-analyzer web --port 8765`) 100% unchanged.

## Architecture

```text
Browser (GitHub Pages: https://aclouditation.github.io/vocal-analyzer/)
   │  REST API + WAV Audio (CORS)
   ▼
HF Space #1: vocal-analyzer-api (Docker SDK · Free CPU · 2 vCPU / 16 GB RAM)
   │  FastAPI + YIN/HNR/CPP DSP + 6-Register Classifier + Gemini Coach
   │  (no PyTorch installed — fast startup)
   │  gradio_client -> /separate_vocals
   ▼
HF Space #2: vocal-analyzer-separator (Gradio SDK · Free ZeroGPU · NVIDIA GPU)
   └─ @spaces.GPU(duration=90) -> audio-separator (BS-RoFormer / Mel-RoFormer / MDX / HTDemucs)
```

> Why two HF Spaces? Hugging Face ZeroGPU (`@spaces.GPU`) requires a pure Gradio Space lifecycle and does not support custom FastAPI routes mounted directly alongside it. Splitting the lean FastAPI DSP server (free CPU) from the ZeroGPU separator worker (free GPU) keeps both Spaces clean, reliable, and 100% free.

---

## Step 1 — Create HF Space #2: ZeroGPU Vocal Separator

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space):
   - **Space name**: `vocal-analyzer-separator`
   - **SDK**: **Gradio**
   - **Hardware**: **ZeroGPU (Free)** *(note: HF ZeroGPU requires a free HF account, or PRO for higher daily GPU quota)*
   - **Visibility**: Public (recommended so the API Space can call it without extra token setup; private also works if you set `HF_TOKEN`)
2. Upload or push the 5 files from `deploy/hf_zerogpu_separator/` into the root of that Space:
   - `app.py`
   - `requirements.txt`
   - `packages.txt`
   - `README.md`
   - `LICENSE`
3. Wait for the Space to build and verify its UI loads and separates a test clip. Note its Space ID, e.g.:
   `AClouDitation/vocal-analyzer-separator`

---

## Step 2 — Create HF Space #1: FastAPI + DSP Backend (Docker Free CPU)

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space):
   - **Space name**: `vocal-analyzer-api`
   - **SDK**: **Docker** (choose **Blank** template)
   - **Hardware**: **CPU basic (Free — 2 vCPU, 16 GB RAM)**
   - **Visibility**: Public
2. In **Space Settings → Variables and secrets**, configure:
   - **Variable** `VOCAL_ANALYZER_SEPARATION_SPACE` = `AClouDitation/vocal-analyzer-separator`
   - **Variable** `VOCAL_ANALYZER_CORS_ORIGINS` = `https://aclouditation.github.io`
   - **Variable** `VOCAL_ANALYZER_MAX_UPLOAD_MB` = `35` *(optional)*
   - **Secret** `HF_TOKEN` = *(optional — only needed if your ZeroGPU Space is private or you want your HF account's GPU quota)*
   - **Secret** `GEMINI_API_KEY` = *(optional — users can also paste their own Gemini API key in the web UI)*
3. Push the backend files to the `vocal-analyzer-api` Space repo:
   - Copy `deploy/hf_api_space/Dockerfile` to `Dockerfile` at the Space root
   - Copy `deploy/hf_api_space/README.md` to `README.md` at the Space root
   - Include `pyproject.toml`, `LICENSE`, and `src/` from this repository

   Example using a temporary clone of your HF Space:

   ```bash
   git clone https://huggingface.co/spaces/<your-hf-username>/vocal-analyzer-api /tmp/hf-api
   cp deploy/hf_api_space/Dockerfile /tmp/hf-api/Dockerfile
   cp deploy/hf_api_space/README.md /tmp/hf-api/README.md
   cp pyproject.toml LICENSE /tmp/hf-api/
   cp -r src /tmp/hf-api/src
   cd /tmp/hf-api && git add . && git commit -m "Deploy Vocal Analyzer API" && git push
   ```

4. Once running, check the health endpoint at:
   `https://<your-hf-username>-vocal-analyzer-api.hf.space/api/health`

   Expected response:
   ```json
   {
     "status": "ok",
     "separation_available": true,
     "separation_device": "HF ZeroGPU (Remote)",
     "remote_separation_space": "<your-hf-username>/vocal-analyzer-separator",
     "max_upload_mb": 35.0
   }
   ```

---

## Step 3 — Enable GitHub Pages Frontend

1. In your GitHub repo (`AClouDitation/vocal-analyzer`):
   - Go to **Settings → Secrets and variables → Actions → Variables**
   - Add repository variable:
     - **Name**: `VOCAL_ANALYZER_API_BASE`
     - **Value**: `https://<your-hf-username>-vocal-analyzer-api.hf.space` *(no trailing slash)*
2. Go to **Settings → Pages**:
   - Set **Source** to **GitHub Actions**
3. Trigger the **Deploy Frontend to GitHub Pages** workflow (or push a commit touching `src/vocal_analyzer/web/static/`).
4. Open `https://aclouditation.github.io/vocal-analyzer/`!

### Runtime Backend Override (Optional)

You can also point any deployed frontend instance at a different backend URL at runtime via query parameter:

- Use a custom HF Space or local tunnel:
  `https://aclouditation.github.io/vocal-analyzer/?api=https://your-space.hf.space`
- Reset back to default / same-origin:
  `https://aclouditation.github.io/vocal-analyzer/?api=local`
