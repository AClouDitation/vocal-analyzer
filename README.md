# Vocal Analyzer (人声分析器)

Analyze vocal recordings to identify singing registers and voice qualities, starting with an interactive **Web Debug Workbench** built on a clean frame-based DSP core designed for future porting to a **VST plugin**.

| ID | 中文 | English | Typical Acoustic Tendencies |
|---|---|---|---|
| `chest` | 胸声 | Chest Voice | Thick vocal fold contact (M1), strong higher harmonics, low spectral tilt |
| `strong_mix` | 强混 | Strong / Heavy Mix | High vocal fold adduction with chest-dominant resonance in the mix zone |
| `balanced_mix` | 平衡混 | Balanced Mix | Smooth M1–M2 coordination, balanced fundamental and upper harmonics |
| `light_mix` | 弱混 | Light / Soft Mix | Thinner fold contact, lighter weight, connected airflow without full breathiness |
| `head` | 头声 | Head Voice | Connected M2 phonation with clear resonance and relatively high HNR |
| `falsetto` | 假声 | Falsetto | Incomplete glottal closure (M2), breathier tone, higher spectral tilt (H1–H2) and lower HNR |

## Quickstart

```bash
# Install dependencies and create virtual environment
uv sync

# Launch the interactive Web Debug Workbench (http://127.0.0.1:8000)
uv run vocal-analyzer web

# Analyze a local audio file from CLI
uv run vocal-analyzer analyze path/to/vocal.wav --preset male

# Run tests & linter
uv run pytest
uv run ruff check .
```

## Web Debug Workbench Features
- **Upload or record live** directly from your microphone (WAV/FLAC/OGG/MP3 upload + browser PCM16 mic recorder)
- **Built-in 6-register test audio** (`加载 6 声区测试音`) to inspect DSP curves and thresholds immediately
- **Synchronized timeline & playback**: Pitch ($F_0$) + Passaggio ($P_1 / P_2$) lines, color-coded register segments, waveform, Weight vs. Breathiness, `H1-H2` / `H1-A3` / Spectral Slope, and `HNR` / `CPP`
- **VST-style X-Y Pad**: real-time Vocal Weight vs. Breathiness scatter plot
- **Live parameter tuning**: drag Passaggio, `H1-H2`, `HNR`, Bias, and smoothing sliders to reclassify instantly without recomputing DSP

## Project Layout

```text
.
├── pyproject.toml
├── src/vocal_analyzer/
│   ├── registers.py    # 6 vocal register definitions, metadata & colors
│   ├── audio.py        # Audio decoding, resampling, WAV encoding & synthetic demo
│   ├── features.py     # Pure frame-based DSP: YIN F0, H1-H2, H1-A3, Slope, HNR, CPP
│   ├── classifier.py   # Tunable 6-register scoring, smoothing & segment merging
│   ├── pipeline.py     # End-to-end analyze & fast reclassify helpers
│   ├── cli.py          # CLI (`web`, `analyze`, `--list-registers`)
│   └── web/            # FastAPI backend + interactive HTML/Canvas debug UI
└── tests/
```

## License

This project is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`) — see the [LICENSE](LICENSE) file for details.

