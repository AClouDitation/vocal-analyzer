# Vocal Analyzer (人声分析器)

Analyze vocal recordings to identify singing registers and voice qualities:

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

# List supported vocal registers
uv run vocal-analyzer --list-registers

# Run tests & linter
uv run pytest
uv run ruff check .
```

## Project Layout

```text
.
├── pyproject.toml
├── src/vocal_analyzer/
│   ├── __init__.py
│   ├── registers.py    # Vocal register definitions & metadata
│   └── cli.py          # CLI entry point
└── tests/
    └── test_registers.py
```
