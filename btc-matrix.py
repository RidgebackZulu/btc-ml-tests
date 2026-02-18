import moderngl
import moderngl_window
from moderngl_window import geometry
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import time
import random
import os

# Font fallback
def find_font():
    # Try to find a bold sans font
    candidates = [
        "/Library/Fonts/Arial Black.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

# Create a PNG of a glowing Bitcoin "₿"
def create_bitcoin_texture(size=512):
    font_path = find_font()
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(font_path or "Arial", size // 2, encoding="unic")
    except Exception:
        font = ImageFont.load_default()

    # Glow effect
    for r, a in [(12, 60), (8, 120), (4, 200)]:
        draw.text(
            (size // 2 - size // 5 + r, size // 2 - size // 4 + r),
            "₿",
            font=font,
            fill=(90, 255, 120, a),
            anchor=None,
        )
    draw.text(
        (size // 2 - size // 5, size // 2 - size // 4),
        "₿",
        font=font,
        fill=(60, 255, 180, 255),
        anchor=None,
    )
    return img

# Matrix rain shader
matrix_shader_source = """
#version 330
uniform float iTime;
uniform vec2 iResolution;
out vec4 fragColor;

float rand(vec2 n) {
    return fract(sin(dot(n, vec2(12.9898,4.1414))) * 43758.5453);
}

void main() {
    vec2 uv = gl_FragCoord.xy / iResolution.xy;
    uv.y = 1.0 - uv.y;  // Flip y

    float columns = iResolution.x / 20.0;
    float rows = iResolution.y / 22.0;
    float speed = 0.8 + 0.6 * sin(iTime * 0.3);

    float x = floor(uv.x * columns);
    float y = floor(uv.y * rows);

    float drop = mod(iTime * speed + x * 13.0, rows);
    float dist = abs(drop - y);

    float fade = exp(-dist * 0.7);
    float brightness = fade;

    vec3 color = mix(vec3(0, 0.06, 0), vec3(0.2, 1.0, 0.35), brightness);

    fragColor = vec4(color, 1.0);
}
"""

class MatrixBitcoinDemo(moderngl_window.WindowConfig):
    window_size = (1000, 700)
    aspect_ratio = 1000 / 700
    title = "Matrix Rain + 3D Bitcoin (moderngl)"
    resizable = True
    resource_dir = '.'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Matrix background
        self.matrix_prog = self.ctx.program(
        vertex_shader="""
            #version 330
            in vec3 in_position;
            out vec2 uv;
            void main() {
                gl_Position = vec4(in_position.xy, 0.0, 1.0);
                uv = in_position.xy * 0.5 + 0.5;
            }
        """,
        fragment_shader=matrix_shader_source
)
        self.matrix_bg = geometry.quad_fs()
        # Bitcoin "B" as a rotating billboard
        self.btc_img = create_bitcoin_texture(512)
        self.btc_tex = self.ctx.texture(self.btc_img.size, 4, self.btc_img.tobytes())
        self.btc_tex.build_mipmaps()
        self.btc_prog = self.ctx.program(
            vertex_shader="""
                #version 330
                uniform mat4 mvp;
                in vec3 in_position;
                in vec2 in_texcoord_0;
                out vec2 uv;
                void main() {
                    gl_Position = mvp * vec4(in_position, 1.0);
                    uv = in_texcoord_0;
                }
            """,
            fragment_shader="""
                #version 330
                uniform sampler2D Texture;
                in vec2 uv;
                out vec4 fragColor;
                void main() {
                    vec4 tex = texture(Texture, uv);
                    fragColor = tex;
                }
            """
        )
        self.billboard = geometry.quad_2d(size=(2.6,2.6))
        self.start_time = time.time()

    def on_render(self, time_now: float, frame_time: float):
        self.ctx.clear(0.02, 0.04, 0.02)
        w, h = self.wnd.size
        # Matrix background
        self.matrix_prog['iTime'] = float(time_now)
        self.matrix_prog['iResolution'] = (w, h)
        self.matrix_bg.render(self.matrix_prog)

        # Rotating billboard (centered, spins)
        self.ctx.enable(moderngl.BLEND)
        proj = self.projection
        t = time_now
        # Model matrix: rotation around Y, then translate Z out a bit
        rot = np.array([
            [np.cos(t), 0, np.sin(t), 0],
            [0,         1, 0,         0],
            [-np.sin(t),0, np.cos(t), 0],
            [0,         0, 0,         1]
        ], dtype='f4')
        trans = np.eye(4, dtype='f4')
        trans[3,2] = -2.5
        model = trans @ rot

        mvp = proj @ model
        self.btc_prog['mvp'].write(mvp.tobytes())
        self.btc_tex.use()
        self.billboard.render(self.btc_prog)

    @property
    def projection(self):
        w, h = self.wnd.size
        # Perspective matrix (fov, aspect, near, far)
        fovy = np.radians(45.0)
        aspect = w / h
        near, far = 0.1, 100.0
        f = 1.0 / np.tan(fovy / 2)
        proj = np.zeros((4,4), dtype='f4')
        proj[0,0] = f / aspect
        proj[1,1] = f
        proj[2,2] = (far + near) / (near - far)
        proj[2,3] = (2 * far * near) / (near - far)
        proj[3,2] = -1
        return proj

moderngl_window.run_window_config(MatrixBitcoinDemo)
