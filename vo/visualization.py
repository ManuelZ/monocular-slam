# Standard Library imports
from collections import deque
from threading import Event, Thread

# External imports
import cv2
import numpy as np
import numpy.typing as npt
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

# Local imports
from vo import config
from vo.performance import PerformanceMonitor

# KITTI camera convention: Z points forward, Y points down (so "up" is -Y)
CAM_FORWARD = np.array([0.0, 0.0, 1.0])
CAM_UP = np.array([0.0, -1.0, 0.0])

# A coordinate frame is drawn at the first pose and at every FRAME_EVERY-th pose after it
FRAME_EVERY = 5
FIRST_FRAME_SIZE = 2.0
FRAME_SIZE = 0.75


def follow_camera_look_at(pose: npt.NDArray, distance: float, height: float = 0.0):
    """
    Place a viewer camera behind a camera pose, looking where that camera looks.

    Args:
        pose: 4x4 camera-to-world pose of the camera to follow.
        distance: How far behind the camera the viewer sits, along its viewing direction.
        height: How far above the camera the viewer sits, along its up direction.

    Returns:
        (center, eye, up) as world-space 3-vectors, the arguments of SceneWidget.look_at.
    """
    R = pose[:3, :3]
    camera_position = pose[:3, 3]
    forward = R @ CAM_FORWARD
    up = R @ CAM_UP
    eye = camera_position - forward * distance + up * height
    center = camera_position + forward
    return center, eye, up


class Map:
    """
    3D visualization manager for monocular SLAM using Open3D GUI API.

    Manages camera poses and 3D points, rendering them via an Open3D GUI
    viewer. The viewer displays camera trajectory as connected coordinate
    frames and accumulated map points as a point cloud.

    The GUI runs on the main thread. Processing (the callback passed to
    create_viewer) runs in a background thread and communicates scene
    updates via post_to_main_thread.

    Attributes:
        cam_poses: List of 4x4 camera pose matrices.
        points_3D: List of 3D point arrays to visualize.

    Based on: https://learnopencv.com/monocular-slam-in-python/
    """

    PANEL_POSITIONS = ("top", "bottom", "left", "right")

    # Camera-mode menu entry that is driven by the estimated pose instead of the mouse
    FOLLOW_CAMERA = "first_person"

    def __init__(
        self,
        panel_position="top",
        gt_poses=None,
        max_length=100,
        window_size=(1280, 720),
        follow_distance=3,
        follow_height=0.0,
    ):
        """
        Args:
            panel_position: Where to place the image panel relative to the 3D viewer.
                One of "top", "bottom", "left", "right". Defaults to "top".
            gt_poses: Optional list of 4x4 ground-truth poses, drawn in green/yellow
                next to the estimate.
            max_length: How many of the latest point batches the point cloud keeps.
            window_size: (width, height) in pixels for the viewer window.
            follow_distance: In "First Person" mode, how far behind the estimated
                camera the view sits.
            follow_height: In "First Person" mode, how far above the estimated
                camera the view sits.
        """
        if panel_position not in self.PANEL_POSITIONS:
            raise ValueError(
                f"panel_position must be one of {self.PANEL_POSITIONS}, got '{panel_position}'"
            )
        self.cam_poses = []
        self.points_3D = deque(maxlen=max_length)
        self.point_colors = deque(maxlen=max_length)
        self.panel_position = panel_position
        self.window_size = window_size

        # GUI references (initialized in create_viewer)
        self.app = None
        self.window = None
        self.widget = None

        # Materials (initialized in create_viewer)
        self.mat_point = None
        self.mat_line = None
        self.mat_mesh = None

        # Image panel (initialized in create_viewer)
        self.panel = None
        self.image_widget = None
        self.rgb_image_widget = None

        # Controls panel (initialized in create_viewer)
        self.controls_panel = None

        # Trajectory state
        self.trajectory_points = []
        self.frame_indices: list[
            int
        ] = []  # Actual KITTI frame indices (for GT alignment when frames are skipped)
        self.frame_count = 0
        self.gt_frame_count = 0

        self.gt_poses = gt_poses

        # Pause control: starts paused, spacebar toggles
        self._running = Event()

        # First-person follow camera
        self._follow_camera = False
        self._follow_distance = follow_distance
        self._follow_height = follow_height
        # (pose, size) of estimated-pose frames held back while following, drawn on leaving the mode
        self._pending_frames: list[tuple[npt.NDArray, float]] = []

        # Performance monitoring
        self.perf = PerformanceMonitor(report_interval=50, enabled=config.PROFILE)

    def create_viewer(self, callback):
        """
        Initialize the Open3D GUI viewer and launch processing in a background thread.

        Args:
            callback: A callable (the SLAM processing loop) to run in a
                background thread. It should call self.display() to push
                updates to the viewer.
        """

        self.app = gui.Application.instance
        self.app.initialize()
        self.window = self.app.create_window("3D Viewer", *self.window_size)

        # SceneWidget + Open3DScene
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(self.window.renderer)
        self.widget.scene.set_background([0.1, 0.1, 0.1, 1.0])
        self.widget.scene.set_lighting(
            rendering.Open3DScene.LightingProfile.NO_SHADOWS,
            [0.577, -0.577, -0.577],
        )

        # Materials
        self.mat_point = rendering.MaterialRecord()
        self.mat_point.shader = "defaultUnlit"
        self.mat_point.point_size = 3.0

        self.mat_line = rendering.MaterialRecord()
        self.mat_line.shader = "unlitLine"
        self.mat_line.line_width = 5.0

        self.mat_mesh = rendering.MaterialRecord()
        self.mat_mesh.shader = "defaultLit"

        # Origin coordinate frame
        origin = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
        origin.compute_vertex_normals()
        self.widget.scene.add_geometry("origin", origin, self.mat_mesh)

        # Image panel
        em = self.window.theme.font_size
        margin = 0.5 * em
        self.panel = gui.Vert(0.5 * em, gui.Margins(margin))

        # Labels row
        labels_row = gui.Horiz(0.5 * em)
        labels_row.add_child(gui.Label("RGB"))
        labels_row.add_stretch()
        labels_row.add_child(gui.Label("Matches"))
        labels_row.add_stretch()
        self.panel.add_child(labels_row)

        # Images side by side
        images_row = gui.Horiz(0.5 * em)
        self.rgb_image_widget = gui.ImageWidget()
        images_row.add_child(self.rgb_image_widget)
        self.image_widget = gui.ImageWidget()
        images_row.add_child(self.image_widget)
        self.panel.add_child(images_row)

        # Controls panel
        self.controls_panel = self._build_controls_panel(em, margin)

        self.widget.set_view_controls(gui.SceneWidget.Controls.FLY)

        # Layout
        self.window.add_child(self.widget)
        self.window.add_child(self.panel)
        self.window.add_child(self.controls_panel)
        self.window.set_on_layout(self._on_layout)

        # Enable rotation around clicked point
        self.widget.set_on_mouse(self._on_mouse)

        # Block keyboard camera moves (Fly mode's WASD) while the follow camera drives the view
        self.widget.set_on_key(self._on_widget_key)

        # Spacebar toggles pause/resume
        self.window.set_on_key(self._on_key)

        # Initial camera (Z-forward, Y-down for KITTI)
        bbox = o3d.geometry.AxisAlignedBoundingBox([-50, -50, -50], [50, 50, 50])
        self.widget.setup_camera(60.0, bbox, [0, 0, 0])
        self.widget.look_at(
            [0, 0, -1],  # center: look along -Z
            [0, -10, -10],  # eye: above and behind
            CAM_UP,
        )

        # Launch processing in background thread, then app.run() blocks on GUI
        thread = Thread(target=callback, daemon=True)
        thread.start()
        self.app.run()  # does not return until the window is closed

    def display(self, frame_idx: int | None = None):
        """
        Send the latest pose and accumulated points to the viewer.

        Called from the background processing thread. Schedules a scene
        update on the main thread via post_to_main_thread.
        """

        if self.window is None:
            return

        # Gather camera poses and map points (pre-pack as contiguous Nx3 float64
        # on the background thread so the main/UI thread gets fast memcpy into Open3D)
        pose = np.array(self.cam_poses[-1])
        if len(self.points_3D) > 0:
            pts = np.ascontiguousarray(np.hstack(self.points_3D), dtype=np.float64)
            colors = np.ascontiguousarray(
                np.hstack(self.point_colors), dtype=np.float64
            )
        else:
            pts = np.array([])
            colors = np.array([])

        # The scene must be updated in the UI thread (the main thread)
        # https://github.com/isl-org/Open3D/issues/2300#issuecomment-689196594
        # https://github.com/isl-org/Open3D/blob/f38360cf/examples/python/visualization/video.py#L112
        self.app.post_to_main_thread(
            self.window, lambda: self._update_scene(pose, pts, colors, frame_idx)
        )

    def _update_scene(
        self,
        pose: npt.NDArray,
        pts: npt.NDArray,
        colors: npt.NDArray,
        frame_idx: int | None = None,
    ):
        """
        Update the 3D scene with new point cloud, trajectory, and camera frame. Runs on the main thread.
        """
        perf = self.perf
        scene = self.widget.scene

        # Update point cloud
        if pts.size > 0:
            with perf.time("pointcloud_prepare"):
                # pts is 3xN float64 (pre-packed in display()); transpose to Nx3.
                # np.ascontiguousarray ensures the C-contiguous layout that
                # Vector3dVector needs for its fast bulk-copy path.
                pts_3d = np.ascontiguousarray(pts.T)
                colors_3d = np.ascontiguousarray(colors.T)

                # Distance-based filtering: remove points too far from the current camera
                cam_pos = pose[:3, 3]
                dists = np.linalg.norm(pts_3d - cam_pos, axis=1)
                median_dist = np.median(dists)
                dist_mask = dists < median_dist * 5.0
                pts_3d = np.ascontiguousarray(pts_3d[dist_mask])
                if colors_3d.size > 0:
                    colors_3d = np.ascontiguousarray(colors_3d[dist_mask])

            if len(pts_3d) > 0:
                with perf.time("pointcloud_create"):
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts_3d)
                    if colors_3d.size > 0 and len(colors_3d) == len(pts_3d):
                        pcd.colors = o3d.utility.Vector3dVector(colors_3d)

                with perf.time("pointcloud_voxel_downsample"):
                    pcd = pcd.voxel_down_sample(voxel_size=0.5)

                with perf.time("pointcloud_scene_update"):
                    if scene.has_geometry("map_points"):
                        scene.remove_geometry("map_points")
                    scene.add_geometry("map_points", pcd, self.mat_point)

        with perf.time("trajectory_update"):
            # Add current camera position to trajectory
            t = pose[:3, 3]
            self.trajectory_points.append(t)
            if frame_idx is not None:
                self.frame_indices.append(frame_idx)

            # Update trajectory line
            if len(self.trajectory_points) > 1:
                line_set = o3d.geometry.LineSet()
                lines = [[i, i + 1] for i in range(len(self.trajectory_points) - 1)]
                line_set.points = o3d.utility.Vector3dVector(self.trajectory_points)
                line_set.lines = o3d.utility.Vector2iVector(lines)
                line_set.colors = o3d.utility.Vector3dVector([[0, 0, 1]] * len(lines))
                if scene.has_geometry("trajectory"):
                    scene.remove_geometry("trajectory")
                scene.add_geometry("trajectory", line_set, self.mat_line)

        with perf.time("gt_trajectory_update"):
            # Use actual KITTI frame indices so that when frames are
            # skipped, GT poses stay aligned with the estimated trajectory.
            if (self.gt_poses is not None) and self.frame_indices:
                gt_points = [
                    self.gt_poses[i][:3, 3]
                    for i in self.frame_indices
                    if i < len(self.gt_poses)
                ]
                if len(gt_points) > 1:
                    gt_line_set = o3d.geometry.LineSet()
                    gt_lines = [[i, i + 1] for i in range(len(gt_points) - 1)]
                    gt_line_set.points = o3d.utility.Vector3dVector(gt_points)
                    gt_line_set.lines = o3d.utility.Vector2iVector(gt_lines)
                    gt_line_set.colors = o3d.utility.Vector3dVector(
                        [[0, 1, 0]] * len(gt_lines)  # RGB: green
                    )
                    if scene.has_geometry("gt_trajectory"):
                        scene.remove_geometry("gt_trajectory")
                    scene.add_geometry("gt_trajectory", gt_line_set, self.mat_line)

        frame_size = self._frame_size(len(self.trajectory_points))

        with perf.time("gt_frames_update"):
            if (self.gt_poses is not None) and self.frame_indices and frame_size:
                # Add coordinate frame at ground truth pose (yellow to distinguish from estimated)
                gt_idx = self.frame_indices[-1]
                if gt_idx < len(self.gt_poses):
                    self._add_pose_frame(
                        self.gt_poses[gt_idx],
                        f"gt_frame_{self.gt_frame_count}",
                        frame_size,
                        color=[1.0, 1.0, 0.0],  # yellow
                    )
                    self.gt_frame_count += 1

        with perf.time("est_frames_update"):
            # Add coordinate frame at camera pose.
            # In first-person mode the view would sit inside the frame at the current pose,
            # so hold it back and draw it when the user leaves the mode.
            if frame_size:
                if self._follow_camera:
                    self._pending_frames.append((pose, frame_size))
                else:
                    self._add_estimated_frame(pose, frame_size)

        # First-person follow camera
        if self._follow_camera:
            self.widget.look_at(
                *follow_camera_look_at(pose, self._follow_distance, self._follow_height)
            )

        # ── Report & redraw ──────────────────────────────────────────
        perf.set_extra("trajectory_pts", self.trajectory_points)
        perf.set_extra("scene_geometries", self.frame_count + self.gt_frame_count + 3)
        perf.report()

        self.window.post_redraw()

    @staticmethod
    def _frame_size(n_poses: int) -> float | None:
        """Size of the coordinate frame to draw at the n-th pose (1-based), or None to draw none."""
        if n_poses == 1:
            return FIRST_FRAME_SIZE
        if n_poses % FRAME_EVERY == 0:
            return FRAME_SIZE
        return None

    def _add_pose_frame(self, pose, name, size, color=None):
        """Add a coordinate frame at a pose to the scene, optionally painted one color."""
        frame = self.create_frame(pose, size=size)
        if color is not None:
            frame.paint_uniform_color(color)
        frame.compute_vertex_normals()
        self.widget.scene.add_geometry(name, frame, self.mat_mesh)

    def _add_estimated_frame(self, pose, size):
        """Add a coordinate frame at an estimated pose, numbered in drawing order."""
        self._add_pose_frame(pose, f"frame_{self.frame_count}", size)
        self.frame_count += 1

    def _set_follow_camera(self, enabled: bool):
        """Turn first-person mode on or off; on leaving it, draw the frames held back meanwhile."""
        self._follow_camera = enabled
        if not enabled and self._pending_frames:
            for pose, size in self._pending_frames:
                self._add_estimated_frame(pose, size)
            self._pending_frames.clear()
            self.window.post_redraw()

    def _build_controls_panel(self, em, margin):
        """Build the controls panel with camera mode, scene toggles, and point size."""
        panel = gui.Vert(0.5 * em, gui.Margins(margin))
        panel.add_child(gui.Label("Controls"))

        # Camera mode
        panel.add_child(gui.Label("Camera Mode"))
        mode_combo = gui.Combobox()
        camera_modes = [
            ("Fly", gui.SceneWidget.Controls.FLY),
            ("Rotate Camera", gui.SceneWidget.Controls.ROTATE_CAMERA),
            ("First Person", self.FOLLOW_CAMERA),
        ]
        for label, _ in camera_modes:
            mode_combo.add_item(label)

        def on_camera_mode(text, index):
            _, controls = camera_modes[index]
            if controls is self.FOLLOW_CAMERA:
                self._set_follow_camera(True)
            else:
                self._set_follow_camera(False)
                self.widget.set_view_controls(controls)

        mode_combo.set_on_selection_changed(on_camera_mode)
        panel.add_child(mode_combo)

        # Show axes
        axes_cb = gui.Checkbox("Show Axes")
        axes_cb.checked = False
        axes_cb.set_on_checked(lambda checked: self.widget.scene.show_axes(checked))
        panel.add_child(axes_cb)

        # Show ground plane
        ground_cb = gui.Checkbox("Show Ground Plane")
        ground_cb.checked = False
        ground_cb.set_on_checked(
            lambda checked: self.widget.scene.show_ground_plane(
                checked, rendering.Scene.GroundPlane.XZ
            )
        )
        panel.add_child(ground_cb)

        # Point size
        panel.add_child(gui.Label("Point Size"))
        size_slider = gui.Slider(gui.Slider.DOUBLE)
        size_slider.set_limits(1.0, 10.0)
        size_slider.double_value = self.mat_point.point_size

        def on_point_size(value):
            self.mat_point.point_size = value

        size_slider.set_on_value_changed(on_point_size)
        panel.add_child(size_slider)

        return panel

    def _on_mouse(self, event):
        """On left-button down, pick the 3D point under the cursor and set it as the center of rotation."""
        # The follow camera drives the view; mouse moves would only be overridden on the next frame
        if self._follow_camera:
            return gui.Widget.EventCallbackResult.CONSUMED

        if event.type == gui.MouseEvent.Type.BUTTON_DOWN and event.is_button_down(
            gui.MouseButton.LEFT
        ):
            # Capture coordinates at event time
            click_x, click_y = event.x, event.y

            def on_depth(depth_image):
                try:
                    arr = np.asarray(depth_image)
                    h, w = arr.shape[:2]
                    x = int(click_x)
                    y = int(click_y)
                    if 0 <= x < w and 0 <= y < h:
                        depth = arr[y, x]
                        if depth < 1.0:
                            world_pt = self.widget.scene.camera.unproject(
                                x,
                                y,
                                depth,
                                self.widget.frame.width,
                                self.widget.frame.height,
                            )
                            self.widget.center_of_rotation = world_pt
                except Exception:
                    pass  # silently ignore pick failures

            self.widget.scene.scene.render_to_depth_image(on_depth)
        return gui.Widget.EventCallbackResult.IGNORED

    def _on_key(self, event):
        """Toggle pause/resume when spacebar is pressed."""
        if event.key == gui.KeyName.SPACE and event.type == gui.KeyEvent.UP:
            if self._running.is_set():
                self._running.clear()
                print("PAUSED — press Space to resume")
            else:
                self._running.set()
                print("RESUMED")
            return True
        return False

    def _on_widget_key(self, event):
        """Swallow keyboard camera moves while the follow camera drives the view."""
        if self._follow_camera:
            return gui.Widget.EventCallbackResult.CONSUMED
        return gui.Widget.EventCallbackResult.IGNORED

    def wait_if_paused(self):
        """Block the calling thread until the pipeline is unpaused."""
        self._running.wait()

    def _on_layout(self, layout_context, panel_ratio=0.35, controls_width=200):
        """Layout the SceneWidget, image panel, and controls panel.

        Args:
            panel_ratio: Fraction of the window dimension allocated to the image panel (0.0–1.0).
            controls_width: Fixed pixel width for the controls panel on the right.
        """
        r = self.window.content_rect
        pos = self.panel_position

        # Controls panel: fixed width on the right
        cw = min(controls_width, int(r.width * 0.2))
        self.controls_panel.frame = gui.Rect(r.x + r.width - cw, r.y, cw, r.height)

        # Remaining area for image panel + 3D viewer
        main_w = r.width - cw

        if pos in ("top", "bottom"):
            panel_size = int(r.height * panel_ratio)
        else:
            panel_size = int(main_w * panel_ratio)

        if pos == "top":
            self.panel.frame = gui.Rect(r.x, r.y, main_w, panel_size)
            self.widget.frame = gui.Rect(
                r.x, r.y + panel_size, main_w, r.height - panel_size
            )
        elif pos == "bottom":
            self.widget.frame = gui.Rect(r.x, r.y, main_w, r.height - panel_size)
            self.panel.frame = gui.Rect(
                r.x, r.y + r.height - panel_size, main_w, panel_size
            )
        elif pos == "left":
            self.panel.frame = gui.Rect(r.x, r.y, panel_size, r.height)
            self.widget.frame = gui.Rect(
                r.x + panel_size, r.y, main_w - panel_size, r.height
            )
        else:  # right
            self.widget.frame = gui.Rect(r.x, r.y, main_w - panel_size, r.height)
            self.panel.frame = gui.Rect(
                r.x + main_w - panel_size, r.y, panel_size, r.height
            )

    def update_images(self, matches_image, rgb_image):
        """Update both the matches and RGB image panels. Called from the background thread."""
        if self.window is None:
            return
        matches_rgb = cv2.cvtColor(matches_image, cv2.COLOR_BGR2RGB)
        o3d_matches = o3d.geometry.Image(matches_rgb)
        o3d_rgb = o3d.geometry.Image(rgb_image)
        self.app.post_to_main_thread(
            self.window,
            lambda m=o3d_matches, r=o3d_rgb: self._do_update_images(m, r),
        )

    def _do_update_images(self, o3d_matches, o3d_rgb):
        """Replace both panel images. Runs on the main thread."""
        self.image_widget.update_image(o3d_matches)
        self.rgb_image_widget.update_image(o3d_rgb)
        self.window.post_redraw()

    @staticmethod
    def create_frame(transform, size=0.75):
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
        frame.transform(transform)
        return frame
