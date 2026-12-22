---
title: Vocal Analyzer API
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
license: other
license_name: mitnc-1.0
license_link: LICENSE
pinned: false
---

# Vocal Analyzer · FastAPI + DSP Backend

Lean Docker Space running the Vocal Analyzer REST API, YIN/HNR/CPP acoustic DSP pipeline,
6-register classifier, and Gemini vocal diagnosis integration.

## Required Space Variables & Secrets

Configure these in **Space Settings → Variables and secrets**:

| Name | Type | Description |
| --- | --- | --- |
| `VOCAL_ANALYZER_SEPARATION_SPACE` | Variable | Companion ZeroGPU Space ID, e.g. `your-username/vocal-analyzer-separator` |
| `VOCAL_ANALYZER_CORS_ORIGINS` | Variable | Allowed frontend origins (comma-separated), e.g. `https://aclouditation.github.io` |
| `VOCAL_ANALYZER_MAX_UPLOAD_MB` | Variable | Optional max upload size in MB (default `35`) |
| `HF_TOKEN` | Secret | Optional HF token (needed only if your ZeroGPU Space is private or for higher quota) |
| `GEMINI_API_KEY` | Secret | Optional server-side Gemini key (users can also enter their own key in the UI) |
