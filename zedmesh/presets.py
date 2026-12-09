"""Scan presets (object / person / environment)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    name: str                    # "objeto" | "pessoa" | "ambiente"
    description: str             # pt-BR one-liner
    engine: str                  # "tsdf" | "spatial"
    depth_min: float             # meters
    depth_max: float             # meters
    voxel_size: float            # tsdf voxel (m) / spatial mapping resolution (m)
    sdf_trunc_factor: float      # tsdf truncation = voxel_size * factor
    keyframe_translation: float  # m, tsdf keyframe gating
    keyframe_rotation_deg: float
    max_integrate_every_n: int   # integrate at least every N grabbed frames if moved at all
    depth_confidence: int        # RuntimeParameters.confidence_threshold (0-100)
    texture_confidence: int      # RuntimeParameters.texture_confidence_threshold (0-100)
    keep_largest_component: bool
    remove_plane: bool
    target_triangles: int        # decimation target in auto-postprocess (0 = none)

    @property
    def sdf_trunc(self) -> float:
        """TSDF truncation distance in meters."""
        return self.voxel_size * self.sdf_trunc_factor


PRESETS: dict[str, Preset] = {
    "objeto": Preset(
        name="objeto",
        description="Objetos pequenos/médios (0,25-1,2 m), alta resolução com fusão TSDF",
        engine="tsdf",
        depth_min=0.25,
        depth_max=1.2,
        voxel_size=0.003,
        sdf_trunc_factor=4.0,
        keyframe_translation=0.01,
        keyframe_rotation_deg=3.0,
        max_integrate_every_n=10,
        depth_confidence=50,
        texture_confidence=100,
        keep_largest_component=True,
        remove_plane=False,
        target_triangles=300_000,
    ),
    "pessoa": Preset(
        name="pessoa",
        description="Pessoas/bustos e objetos grandes (0,4-2,5 m) com fusão TSDF",
        engine="tsdf",
        depth_min=0.4,
        depth_max=2.5,
        voxel_size=0.006,
        sdf_trunc_factor=4.0,
        keyframe_translation=0.02,
        keyframe_rotation_deg=4.0,
        max_integrate_every_n=10,
        depth_confidence=50,
        texture_confidence=100,
        keep_largest_component=True,
        remove_plane=False,
        target_triangles=300_000,
    ),
    "ambiente": Preset(
        name="ambiente",
        description="Ambientes/salas (0,3-6 m) com o mapeamento espacial da ZED e textura",
        engine="spatial",
        depth_min=0.3,
        depth_max=6.0,
        voxel_size=0.02,
        # TSDF-only fields: not used by the spatial engine, kept at sane values.
        sdf_trunc_factor=4.0,
        keyframe_translation=0.05,
        keyframe_rotation_deg=5.0,
        max_integrate_every_n=10,
        depth_confidence=50,
        texture_confidence=100,
        keep_largest_component=False,
        remove_plane=False,
        target_triangles=500_000,
    ),
}


def get_preset(name: str) -> Preset:
    """Return the preset by name (case-insensitive). KeyError with pt-BR message if unknown."""
    key = str(name).strip().lower()
    try:
        return PRESETS[key]
    except KeyError:
        valid = ", ".join(sorted(PRESETS))
        raise KeyError(f"Preset desconhecido: '{name}'. Opções válidas: {valid}") from None
