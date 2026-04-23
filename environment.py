"""
Headless 3D environment v4 with 20 checkpoints (red dots) and checkpoint-based reward.
"""
from __future__ import annotations
import math
from typing import Any
import numpy as np

try:
    import moderngl
    HAS_MODERNGL = True
except ImportError:
    HAS_MODERNGL = False

from config import (
    FLOOR_SIZE, SQUARE_SIZE, STRIP_W, TAPE_Y, HALF, SAFE_RADIUS,
    FLOOR_COLOR, TAPE_COLOR, SKY_COLOR, CRATE_COLOR, CONE_COLOR, PILLAR_COLOR, CHECKPOINT_COLOR,
    FOG_NEAR, FOG_FAR,
    CAM_FOV, CAM_NEAR, CAM_FAR, IMG_SIZE,
    CAM_LOCAL_Y, CAM_LOCAL_Z, CAM_LOOKAT_Y, CAM_LOOKAT_Z,
    MAX_VX, MAX_VY, MAX_OMEGA, ACCEL,
    CRATE_POSITIONS, CONE_POSITIONS, PILLAR_POSITIONS,
    N_CHECKPOINTS, CHECKPOINT_PROGRESSES, CHECKPOINT_RADIUS,
    CHECKPOINT_BONUS, CHECKPOINT_BACKTRACK, TIME_PENALTY,
    OFFTRACK_PENALTY, OUT_OF_BOUNDS_PENALTY, OUT_OF_BOUNDS_MARGIN, LAP_BONUS,
    DT,
)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _xz_quad(cx, cz, half_x, half_z, y, color):
    c = color
    return np.array([
        [cx - half_x, y, cz - half_z, *c],
        [cx + half_x, y, cz - half_z, *c],
        [cx + half_x, y, cz + half_z, *c],
        [cx - half_x, y, cz - half_z, *c],
        [cx + half_x, y, cz + half_z, *c],
        [cx - half_x, y, cz + half_z, *c],
    ], dtype=np.float32)


def _box(cx, cy, cz, sx, sy, sz, color):
    hx, hy, hz = sx/2, sy/2, sz/2
    c = color
    corners = np.array([
        [cx-hx, cy-hy, cz-hz], [cx+hx, cy-hy, cz-hz],
        [cx+hx, cy+hy, cz-hz], [cx-hx, cy+hy, cz-hz],
        [cx-hx, cy-hy, cz+hz], [cx+hx, cy-hy, cz+hz],
        [cx+hx, cy+hy, cz+hz], [cx-hx, cy+hy, cz+hz],
    ])
    face_idx = [[0,2,1,0,3,2],[4,5,6,4,6,7],[0,4,7,0,7,3],[1,2,6,1,6,5],[3,7,6,3,6,2],[0,1,5,0,5,4]]
    verts = []
    for face in face_idx:
        for i in face:
            verts.append([*corners[i], *c])
    return np.array(verts, dtype=np.float32)


def _cylinder(cx, cy, cz, radius, height, n_seg, color):
    c = color
    verts = []
    y_bot = cy - height/2
    y_top = cy + height/2
    for i in range(n_seg):
        a0 = 2*math.pi*i/n_seg
        a1 = 2*math.pi*(i+1)/n_seg
        x0 = cx + radius*math.cos(a0); z0 = cz + radius*math.sin(a0)
        x1 = cx + radius*math.cos(a1); z1 = cz + radius*math.sin(a1)
        verts.extend([[x0,y_bot,z0,*c],[x1,y_bot,z1,*c],[x1,y_top,z1,*c],
                      [x0,y_bot,z0,*c],[x1,y_top,z1,*c],[x0,y_top,z0,*c]])
        verts.extend([[cx,y_top,cz,*c],[x0,y_top,z0,*c],[x1,y_top,z1,*c]])
        verts.extend([[cx,y_bot,cz,*c],[x1,y_bot,z1,*c],[x0,y_bot,z0,*c]])
    return np.array(verts, dtype=np.float32)


def _cone(cx, cy, cz, radius, height, n_seg, color):
    c = color
    verts = []
    y_base = cy; y_apex = cy + height
    for i in range(n_seg):
        a0 = 2*math.pi*i/n_seg; a1 = 2*math.pi*(i+1)/n_seg
        x0 = cx + radius*math.cos(a0); z0 = cz + radius*math.sin(a0)
        x1 = cx + radius*math.cos(a1); z1 = cz + radius*math.sin(a1)
        verts.extend([[cx,y_apex,cz,*c],[x1,y_base,z1,*c],[x0,y_base,z0,*c]])
        verts.extend([[cx,y_base,cz,*c],[x0,y_base,z0,*c],[x1,y_base,z1,*c]])
    return np.array(verts, dtype=np.float32)


def _perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg)/2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0,0]=f/aspect; m[1,1]=f
    m[2,2]=(far+near)/(near-far); m[2,3]=2*far*near/(near-far)
    m[3,2]=-1.0
    return m


def _lookat(eye, target, up=None):
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    f = target - eye; f = f / np.linalg.norm(f)
    r = np.cross(f, up); r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4, dtype=np.float32)
    m[0,:3]=r; m[1,:3]=u; m[2,:3]=-f
    m[0,3]=-np.dot(r,eye); m[1,3]=-np.dot(u,eye); m[2,3]=np.dot(f,eye)
    return m


def _rotate_y(v, heading):
    s=math.sin(heading); c=math.cos(heading)
    return np.array([v[0]*c+v[2]*s, v[1], -v[0]*s+v[2]*c], dtype=np.float32)


# ---------------------------------------------------------------------------
# Track utilities
# ---------------------------------------------------------------------------
def tape_distance(x, z):
    h = HALF
    dists = []
    cx = max(-h, min(h, x))
    dists.append(math.sqrt((x-cx)**2 + (z-h)**2))
    cx = max(-h, min(h, x))
    dists.append(math.sqrt((x-cx)**2 + (z+h)**2))
    cz = max(-h, min(h, z))
    dists.append(math.sqrt((x+h)**2 + (z-cz)**2))
    cz = max(-h, min(h, z))
    dists.append(math.sqrt((x-h)**2 + (z-cz)**2))
    return min(dists)


def track_progress(x, z):
    h = HALF
    edges = [
        (max(-h, min(h, x)) - (-h)) / (2*h),
        1.0 + (h - max(-h, min(h, z))) / (2*h),
        2.0 + (h - max(-h, min(h, x))) / (2*h),
        3.0 + (max(-h, min(h, z)) - (-h)) / (2*h),
    ]
    dists = [abs(z-h), abs(x-h), abs(z+h), abs(x+h)]
    closest = int(np.argmin(dists))
    return edges[closest] % 4.0


def track_point(progress):
    """Return (x, z, tangent_heading) for given progress value."""
    h = HALF
    p = progress % 4.0
    if p < 1.0:
        return -h + p * 2*h, h, math.pi/2
    elif p < 2.0:
        return h, h - (p-1) * 2*h, math.pi
    elif p < 3.0:
        return h - (p-2) * 2*h, -h, -math.pi/2
    else:
        return -h, -h + (p-3) * 2*h, 0.0


def track_tangent_heading(progress):
    _, _, th = track_point(progress)
    return th


def normalize_angle(a):
    while a > math.pi:
        a -= 2*math.pi
    while a < -math.pi:
        a += 2*math.pi
    return a


def get_checkpoint_positions():
    """Return list of (x, z) for the 20 checkpoints."""
    positions = []
    for prog in CHECKPOINT_PROGRESSES:
        x, z, _ = track_point(prog)
        positions.append((x, z))
    return positions


def nearest_checkpoint_index(x, z):
    """Return index of the nearest checkpoint, and distance to it."""
    positions = get_checkpoint_positions()
    dists = [math.hypot(x - cx, z - cz) for cx, cz in positions]
    idx = int(np.argmin(dists))
    return idx, dists[idx]


# ---------------------------------------------------------------------------
# Car
# ---------------------------------------------------------------------------
class Car:
    def __init__(self):
        self.x = 0.0; self.z = 0.0; self.heading = 0.0
        self.vx = 0.0; self.vy = 0.0; self.omega = 0.0
        self.reset()

    def reset(self, x=None, z=None, heading=None):
        self.x = x if x is not None else -HALF
        self.z = z if z is not None else HALF
        self.heading = heading if heading is not None else math.pi/2
        self.vx = 0.0; self.vy = 0.0; self.omega = 0.0

    def reset_on_tape(self):
        p = np.random.uniform(0, 4)
        tx, tz, th = track_point(p)
        self.x = tx + np.random.randn()*0.1
        self.z = tz + np.random.randn()*0.1
        self.heading = th + np.random.randn()*0.1
        self.vx = np.random.uniform(0.3, MAX_VX); self.vy = 0.0; self.omega = 0.0

    def reset_random(self):
        self.x = np.random.uniform(-8, 8)
        self.z = np.random.uniform(-8, 8)
        self.heading = np.random.uniform(-math.pi, math.pi)
        self.vx = np.random.uniform(0, MAX_VX*0.5); self.vy = 0.0; self.omega = 0.0

    def step(self, tvx, tvy, tw, dt=DT):
        dt = min(dt, 0.1)
        blend = 1.0 - math.exp(-ACCEL*dt)
        self.vx += (tvx - self.vx) * blend
        self.vy += (tvy - self.vy) * blend
        self.omega += (tw - self.omega) * blend
        if abs(self.vx) < 0.005: self.vx = 0.0
        if abs(self.vy) < 0.005: self.vy = 0.0
        if abs(self.omega) < 0.01: self.omega = 0.0
        sin_h = math.sin(self.heading); cos_h = math.cos(self.heading)
        self.x += (self.vx*sin_h - self.vy*cos_h) * dt
        self.z += (self.vx*cos_h + self.vy*sin_h) * dt
        self.heading -= self.omega * dt

    def get_camera_eye(self):
        local = np.array([0.0, CAM_LOCAL_Y, CAM_LOCAL_Z], dtype=np.float32)
        offset = _rotate_y(local, self.heading)
        return np.array([self.x, 0.0, self.z], dtype=np.float32) + offset

    def get_camera_target(self):
        local = np.array([0.0, CAM_LOOKAT_Y, CAM_LOOKAT_Z], dtype=np.float32)
        offset = _rotate_y(local, self.heading)
        return np.array([self.x, 0.0, self.z], dtype=np.float32) + offset

    def is_out_of_bounds(self, margin=OUT_OF_BOUNDS_MARGIN):
        return abs(self.x) > margin or abs(self.z) > margin

    def tape_dist(self):
        return tape_distance(self.x, self.z)

    def progress(self):
        return track_progress(self.x, self.z)


# ---------------------------------------------------------------------------
# Scene builder (adds red checkpoint dots)
# ---------------------------------------------------------------------------
def _build_scene_vertices():
    parts = []
    fh = FLOOR_SIZE/2
    parts.append(_xz_quad(0, 0, fh, fh, 0.0, FLOOR_COLOR))
    h = HALF; tw = STRIP_W/2
    parts.append(_xz_quad(0, h, h+tw, tw, TAPE_Y, TAPE_COLOR))
    parts.append(_xz_quad(0, -h, h+tw, tw, TAPE_Y, TAPE_COLOR))
    parts.append(_xz_quad(-h, 0, tw, h+tw, TAPE_Y, TAPE_COLOR))
    parts.append(_xz_quad(h, 0, tw, h+tw, TAPE_Y, TAPE_COLOR))

    # RED CHECKPOINT DOTS
    for prog in CHECKPOINT_PROGRESSES:
        cx, cz, _ = track_point(prog)
        # Short cylinder (disk) above tape
        parts.append(_cylinder(cx, 0.03, cz, 0.15, 0.04, 12, CHECKPOINT_COLOR))

    for cx, cy, cz in CRATE_POSITIONS:
        if math.hypot(cx, cz) < SAFE_RADIUS:
            continue
        parts.append(_box(cx, cy, cz, 0.7, 0.7, 0.7, CRATE_COLOR))
    for cx, cy, cz in CONE_POSITIONS:
        if math.hypot(cx, cz) < SAFE_RADIUS:
            continue
        parts.append(_cone(cx, cy-0.275, cz, 0.22, 0.55, 10, CONE_COLOR))
    for cx, cy, cz in PILLAR_POSITIONS:
        parts.append(_cylinder(cx, cy, cz, 0.35, 2.2, 12, PILLAR_COLOR))
    return np.concatenate(parts, axis=0)


VERTEX_SHADER = """
#version 330
uniform mat4 vp;
in vec3 in_position;
in vec3 in_color;
out vec3 v_color;
out vec3 v_world_pos;
void main() {
    gl_Position = vp * vec4(in_position, 1.0);
    v_color = in_color;
    v_world_pos = in_position;
}
"""

FRAGMENT_SHADER = """
#version 330
uniform vec3 fog_color;
uniform vec3 camera_pos;
uniform float fog_near;
uniform float fog_far;
in vec3 v_color;
in vec3 v_world_pos;
out vec4 f_color;
void main() {
    float dist = length(v_world_pos - camera_pos);
    float fog_factor = clamp((fog_far - dist) / (fog_far - fog_near), 0.0, 1.0);
    vec3 final_color = mix(fog_color, v_color, fog_factor);
    final_color = pow(final_color, vec3(1.0 / 2.2));
    f_color = vec4(final_color, 1.0);
}
"""


class HeadlessRenderer:
    def __init__(self, width=IMG_SIZE, height=IMG_SIZE):
        if not HAS_MODERNGL:
            raise RuntimeError("moderngl required")
        self.width = width; self.height = height
        self.ctx = moderngl.create_standalone_context(backend='egl')
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.color_buf = self.ctx.texture((width, height), 4)
        self.depth_buf = self.ctx.depth_renderbuffer((width, height))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.color_buf], depth_attachment=self.depth_buf)
        self.prog = self.ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        scene_data = _build_scene_vertices()
        vbo = self.ctx.buffer(scene_data.tobytes())
        self.vao = self.ctx.vertex_array(self.prog, [(vbo, '3f 3f', 'in_position', 'in_color')])
        self.proj = _perspective(CAM_FOV, 1.0, CAM_NEAR, CAM_FAR)
        self.prog['fog_color'].value = SKY_COLOR
        self.prog['fog_near'].value = FOG_NEAR
        self.prog['fog_far'].value = FOG_FAR

    def render(self, car):
        eye = car.get_camera_eye()
        target = car.get_camera_target()
        view = _lookat(eye, target)
        vp = self.proj @ view
        self.fbo.use()
        self.ctx.clear(*SKY_COLOR, 1.0)
        self.prog['vp'].write(vp.T.astype(np.float32).tobytes())
        self.prog['camera_pos'].value = tuple(eye)
        self.vao.render(moderngl.TRIANGLES)
        raw = self.fbo.read(components=3)
        img = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
        return img[::-1].copy()

    def release(self):
        self.ctx.release()


# ---------------------------------------------------------------------------
# Environment with checkpoint-based reward
# ---------------------------------------------------------------------------
class SquareTrackEnvV4:
    """
    Checkpoint-based reward environment:
    - 20 checkpoints evenly around the track
    - +10 for each NEW checkpoint crossed in sequence (expected direction)
    - -5 for returning to a previous checkpoint (wrong direction)
    - 0 for staying at same checkpoint
    - -0.05 per step (time penalty)
    - -1.0 per step while off track
    - +50 lap bonus when all 20 checkpoints cleared
    """

    def __init__(self):
        self.car = Car()
        self.renderer = HeadlessRenderer()
        self._step_count = 0
        self._last_checkpoint_idx = -1    # which checkpoint we were at last
        self._checkpoints_this_lap: set[int] = set()
        self._expected_direction: int = 0  # 0 = not yet set, +1 = clockwise, -1 = counter-clockwise
        self._total_laps = 0

    def reset(self, on_tape=True):
        if on_tape:
            self.car.reset_on_tape()
        else:
            self.car.reset()
        self._step_count = 0
        self._last_checkpoint_idx = -1
        self._checkpoints_this_lap = set()
        self._expected_direction = 0
        self._total_laps = 0
        return self.renderer.render(self.car)

    def reset_random(self):
        self.car.reset_random()
        self._step_count = 0
        self._last_checkpoint_idx = -1
        self._checkpoints_this_lap = set()
        self._expected_direction = 0
        self._total_laps = 0
        return self.renderer.render(self.car)

    def step(self, vx, vy, omega, dt=DT):
        vx = max(-MAX_VX, min(MAX_VX, vx))
        vy = max(-MAX_VY, min(MAX_VY, vy))
        omega = max(-MAX_OMEGA, min(MAX_OMEGA, omega))
        self.car.step(vx, vy, omega, dt)
        self._step_count += 1

        obs = self.renderer.render(self.car)
        td = self.car.tape_dist()

        reward = 0.0
        checkpoint_crossed = False
        checkpoint_backtrack = False

        # Check if near any checkpoint (tape_dist check removed -- corners often cut inside)
        cp_idx, cp_dist = nearest_checkpoint_index(self.car.x, self.car.z)
        if cp_dist < CHECKPOINT_RADIUS:
            if cp_idx != self._last_checkpoint_idx:
                if self._last_checkpoint_idx == -1:
                    # First checkpoint
                    self._last_checkpoint_idx = cp_idx
                    self._checkpoints_this_lap.add(cp_idx)
                    reward += CHECKPOINT_BONUS
                    checkpoint_crossed = True
                else:
                    diff = (cp_idx - self._last_checkpoint_idx) % N_CHECKPOINTS

                    if self._expected_direction == 0:
                        # Set direction based on first transition
                        # diff in [1, N/2] = forward, in (N/2, N-1] = backward
                        self._expected_direction = +1 if diff <= N_CHECKPOINTS // 2 else -1

                    if self._expected_direction > 0:
                        # Clockwise: forward diff is in [1, N/2]
                        is_forward = 1 <= diff <= N_CHECKPOINTS // 2
                    else:
                        # Counter-clockwise: forward diff is in [N/2, N-1]
                        is_forward = N_CHECKPOINTS // 2 <= diff <= N_CHECKPOINTS - 1

                    if is_forward:
                        # Moved in correct direction - reward if new
                        if cp_idx not in self._checkpoints_this_lap:
                            reward += CHECKPOINT_BONUS
                            self._checkpoints_this_lap.add(cp_idx)
                            checkpoint_crossed = True
                            if len(self._checkpoints_this_lap) >= int(N_CHECKPOINTS * 0.75):
                                # Forgive missed corners: 75% coverage counts as a lap
                                reward += LAP_BONUS
                                self._total_laps += 1
                                self._checkpoints_this_lap = set()
                    else:
                        # Moved backward
                        reward += CHECKPOINT_BACKTRACK
                        checkpoint_backtrack = True

                    self._last_checkpoint_idx = cp_idx

        # Time penalty (small negative every step -> encourages speed)
        reward += TIME_PENALTY

        # Off-track penalty
        if td > 0.5:
            reward += OFFTRACK_PENALTY

        # Out of bounds
        done = self.car.is_out_of_bounds()
        if done:
            reward += OUT_OF_BOUNDS_PENALTY

        info = {
            "x": self.car.x, "z": self.car.z, "heading": self.car.heading,
            "vx": self.car.vx, "vy": self.car.vy, "omega": self.car.omega,
            "tape_distance": td,
            "nearest_checkpoint": cp_idx,
            "checkpoint_distance": cp_dist,
            "last_checkpoint_idx": self._last_checkpoint_idx,
            "checkpoints_collected": len(self._checkpoints_this_lap),
            "total_laps": self._total_laps,
            "expected_direction": self._expected_direction,
            "checkpoint_crossed": checkpoint_crossed,
            "checkpoint_backtrack": checkpoint_backtrack,
            "step": self._step_count,
        }
        return obs, reward, done, info

    def release(self):
        self.renderer.release()
