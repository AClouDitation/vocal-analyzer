"""Vocal register taxonomy and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class VocalRegister(StrEnum):
    """Target singing registers / voice qualities."""

    CHEST = "chest"
    STRONG_MIX = "strong_mix"
    BALANCED_MIX = "balanced_mix"
    LIGHT_MIX = "light_mix"
    HEAD = "head"
    FALSETTO = "falsetto"


@dataclass(frozen=True, slots=True)
class RegisterInfo:
    """Descriptive metadata for a vocal register."""

    register: VocalRegister
    zh_name: str
    en_name: str
    color: str
    summary: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.register.value,
            "zh_name": self.zh_name,
            "en_name": self.en_name,
            "color": self.color,
            "summary": self.summary,
        }


REGISTER_INFO: dict[VocalRegister, RegisterInfo] = {
    VocalRegister.CHEST: RegisterInfo(
        register=VocalRegister.CHEST,
        zh_name="胸声",
        en_name="Chest Voice",
        color="#ef4444",
        summary="Thick vocal fold vibration (M1), strong upper harmonics and low spectral tilt.",
    ),
    VocalRegister.STRONG_MIX: RegisterInfo(
        register=VocalRegister.STRONG_MIX,
        zh_name="强混",
        en_name="Strong Mix",
        color="#f97316",
        summary="Chest-dominant mix with firm glottal adduction and high acoustic energy.",
    ),
    VocalRegister.BALANCED_MIX: RegisterInfo(
        register=VocalRegister.BALANCED_MIX,
        zh_name="平衡混",
        en_name="Balanced Mix",
        color="#eab308",
        summary="Evenly coordinated chest/head resonance with balanced spectral tilt.",
    ),
    VocalRegister.LIGHT_MIX: RegisterInfo(
        register=VocalRegister.LIGHT_MIX,
        zh_name="弱混",
        en_name="Light Mix",
        color="#22c55e",
        summary="Head-leaning connected mix with lighter fold mass and gentle adduction.",
    ),
    VocalRegister.HEAD: RegisterInfo(
        register=VocalRegister.HEAD,
        zh_name="头声",
        en_name="Head Voice",
        color="#3b82f6",
        summary="Connected M2 phonation with clear harmonic structure and minimal breathiness.",
    ),
    VocalRegister.FALSETTO: RegisterInfo(
        register=VocalRegister.FALSETTO,
        zh_name="假声",
        en_name="Falsetto",
        color="#a855f7",
        summary=(
            "Incomplete glottal closure (M2), breathier airflow, "
            "steep spectral tilt, and lower HNR."
        ),
    ),
}
