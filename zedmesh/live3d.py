"""Optional non-blocking Open3D preview window.

Uses the legacy ``o3d.visualization.Visualizer`` with the non-blocking
pattern (``add_geometry`` / ``update_geometry`` + ``poll_events`` +
``update_renderer``) and must be driven from the MAIN thread only.

Every public method is guarded: any failure (no display, no OpenGL, driver
issue...) prints a pt-BR warning once and disables the view; the scanner keeps
running without it. Open3D is imported lazily inside ``__init__`` so that
importing this module never touches the display.
"""

from __future__ import annotations

import numpy as np


class Live3DView:
    """Small 3D preview of the current reconstruction plus a camera marker."""

    def __init__(self, title: str = "ZedMesh - 3D", width: int = 960, height: int = 720):
        self.enabled = False
        self.closed = False
        self._o3d = None
        self._vis = None
        self._geometry = None
        self._marker = None
        self._marker_base = None
        self._view_initialized = False
        try:
            import open3d as o3d

            self._o3d = o3d
            vis = o3d.visualization.Visualizer()
            if not vis.create_window(window_name=str(title), width=int(width), height=int(height)):
                print("[ZedMesh] Aviso: não foi possível abrir a janela 3D (sem suporte a OpenGL?). "
                      "Continuando sem a visualização 3D.")
                return
            self._vis = vis
            opt = vis.get_render_option()
            if opt is not None:
                opt.background_color = np.array([0.08, 0.08, 0.1])
                opt.point_size = 2.0
                opt.mesh_show_back_face = True
            self.enabled = True
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    # ---------------------------------------------------------------- helpers
    @property
    def available(self) -> bool:
        return self.enabled and self._vis is not None

    def _disable(self, exc: Exception | None = None) -> None:
        if exc is not None:
            print(f"[ZedMesh] Aviso: visualização 3D desativada ({type(exc).__name__}: {exc}).")
        self.enabled = False
        vis, self._vis = self._vis, None
        if vis is not None:
            try:
                vis.destroy_window()
            except Exception:  # noqa: BLE001
                pass

    def _prepare(self, geometry):
        """Return a displayable geometry (copy if normals/colors must be added)."""
        o3d = self._o3d
        if isinstance(geometry, o3d.geometry.TriangleMesh):
            need_normals = not geometry.has_vertex_normals()
            need_colors = not geometry.has_vertex_colors()
            if need_normals or need_colors:
                geometry = o3d.geometry.TriangleMesh(geometry)
                if need_normals:
                    geometry.compute_vertex_normals()
                if need_colors:
                    geometry.paint_uniform_color([0.75, 0.75, 0.78])
        elif isinstance(geometry, o3d.geometry.PointCloud):
            if not geometry.has_colors():
                geometry = o3d.geometry.PointCloud(geometry)
                geometry.paint_uniform_color([0.75, 0.75, 0.78])
        return geometry

    @staticmethod
    def _is_empty(geometry) -> bool:
        try:
            return bool(geometry.is_empty())
        except Exception:  # noqa: BLE001
            return False

    # ----------------------------------------------------------------- public
    def update(self, geometry) -> None:
        """Replace the displayed geometry (PointCloud or TriangleMesh)."""
        if not self.available or geometry is None:
            return
        try:
            if self._is_empty(geometry):
                self.clear()  # empty geometry = clear the view (e.g. after a reset)
                return
            geometry = self._prepare(geometry)
            vis = self._vis
            if self._geometry is not None:
                vis.remove_geometry(self._geometry, reset_bounding_box=False)
            first = not self._view_initialized
            vis.add_geometry(geometry, reset_bounding_box=first)
            self._geometry = geometry
            if first:
                self._set_zed_viewpoint(geometry)
                self._view_initialized = True
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    def _set_zed_viewpoint(self, geometry) -> None:
        """Look at the geometry from the ZED's own side: the data is in the IMAGE
        frame (y down, z forward), while Open3D's default view looks from +Z with
        +Y up, which shows the scan upside-down and from behind."""
        vc = self._vis.get_view_control()
        if vc is None:
            return
        vc.set_front([0.0, 0.0, -1.0])
        vc.set_up([0.0, -1.0, 0.0])
        vc.set_lookat(geometry.get_axis_aligned_bounding_box().get_center())

    def clear(self) -> None:
        """Remove the displayed reconstruction (the camera marker stays); the
        next ``update`` re-frames the view."""
        if not self.available:
            return
        try:
            if self._geometry is not None:
                self._vis.remove_geometry(self._geometry, reset_bounding_box=False)
            self._geometry = None
            self._view_initialized = False
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    def update_camera_marker(self, cam_to_world) -> None:
        """Show a small coordinate frame at the camera pose (4x4 camera->world)."""
        if not self.available or cam_to_world is None:
            return
        try:
            T = np.asarray(cam_to_world, dtype=np.float64).reshape(4, 4)
            if not np.all(np.isfinite(T)):
                return
            o3d = self._o3d
            if self._marker is None:
                marker = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
                self._marker_base = np.asarray(marker.vertices).copy()
                self._marker = marker
                self._set_marker_vertices(T)
                self._vis.add_geometry(marker, reset_bounding_box=False)
            else:
                self._set_marker_vertices(T)
                self._vis.update_geometry(self._marker)
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    def _set_marker_vertices(self, T: np.ndarray) -> None:
        base = self._marker_base
        moved = base @ T[:3, :3].T + T[:3, 3]
        self._marker.vertices = self._o3d.utility.Vector3dVector(moved)
        self._marker.compute_vertex_normals()

    def tick(self) -> bool:
        """Process window events and redraw.

        Returns False if the user closed the window or the view is disabled
        (the caller should then simply stop feeding it), True otherwise.
        """
        if not self.available:
            return False
        try:
            if not self._vis.poll_events():
                self.closed = True
                self._disable()
                return False
            self._vis.update_renderer()
            return True
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)
            return False

    def close(self) -> None:
        """Destroy the window; idempotent."""
        self._disable()
        self._geometry = None
        self._marker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


__all__ = ["Live3DView"]
