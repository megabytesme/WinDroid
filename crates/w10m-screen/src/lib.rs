//! Shows the kernel's picture in the app's window: uses OpenGL ES 3.0 hardware upload and shader BGRA->RGBX
//! swizzle when available (zero CPU swizzle), falling back automatically to CPU NEON `ANativeWindow_lock`
//! copying when EGL/GLES is unavailable.

/// Maximum rows per `glTexSubImage2D` band.
///
/// The Android 16 silidroid test VM's GPU has a bug where large single texture uploads are read
/// 12,288 bytes (3 pages) too early, shifting pixels 192 px right and 2 rows down
/// (see `docs/research/05-app-packaging.md`). Allocating storage with `NULL` and uploading in
/// 128-row bands avoids the shift for both full-frame and large partial updates.
pub const UPLOAD_BAND_ROWS: i32 = 128;

/// Checks whether an EGL extension list contains the exact space-delimited token `ext`.
pub fn has_egl_extension(extensions: &str, ext: &str) -> bool {
    extensions.split_whitespace().any(|e| e == ext)
}

/// Returns whether both extensions required for BT.2020 PQ EGL surfaces are advertised.
pub fn supports_bt2020_pq_extensions(extensions: &str) -> bool {
    has_egl_extension(extensions, "EGL_KHR_gl_colorspace")
        && has_egl_extension(extensions, "EGL_EXT_gl_colorspace_bt2020_pq")
}

/// Splits the vertical row range `[top, bottom)` into `(y, rows)` bands of at most `max_rows`.
pub fn upload_bands(top: i32, bottom: i32, max_rows: i32) -> impl Iterator<Item = (i32, i32)> {
    let step = max_rows.max(1);
    let mut y = top;
    std::iter::from_fn(move || {
        if y >= bottom {
            return None;
        }
        let rows = (bottom - y).min(step);
        let cur = y;
        y += rows;
        Some((cur, rows))
    })
}

/// Blue, green, red, nothing: the kernel's order. The window has red first.
///
/// # Safety
/// Both are `n` pixels of 4 bytes, `from` in memory that somebody else may be writing to.
#[cfg(target_arch = "aarch64")]
pub unsafe fn copy_row(mut from: *const u8, mut to: *mut u8, n: usize) {
    use std::arch::aarch64::*;
    let order = vld1q_u8([2u8, 1, 0, 255, 6, 5, 4, 255, 10, 9, 8, 255, 14, 13, 12, 255].as_ptr());
    let opaque = vreinterpretq_u8_u32(vdupq_n_u32(0xFF000000));
    for _ in 0..n / 16 {
        let p = vld1q_u8_x4(from);
        let q = uint8x16x4_t(
            vorrq_u8(vqtbl1q_u8(p.0, order), opaque),
            vorrq_u8(vqtbl1q_u8(p.1, order), opaque),
            vorrq_u8(vqtbl1q_u8(p.2, order), opaque),
            vorrq_u8(vqtbl1q_u8(p.3, order), opaque),
        );
        vst1q_u8_x4(to, q);
        from = from.add(64);
        to = to.add(64);
    }
    for i in 0..n % 16 {
        let p = (from as *const u32).add(i).read_unaligned();
        (to as *mut u32).add(i).write_unaligned(p >> 16 & 0xFF | p & 0xFF00 | (p & 0xFF) << 16 | 0xFF000000);
    }
}

#[cfg(target_os = "android")]
mod android {
    use super::{copy_row, supports_bt2020_pq_extensions, upload_bands, UPLOAD_BAND_ROWS};
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr;

    #[repr(C)]
    struct Buffer {
        width: i32,
        height: i32,
        /// In pixels.
        stride: i32,
        format: i32,
        bits: *mut c_void,
        reserved: [u32; 6],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }
    type Env = *mut *const [*const c_void; 233];
    /// Its number in JNI's table of functions, which never changes.
    const GET_DIRECT_BUFFER_ADDRESS: usize = 230;

    #[link(name = "android")]
    extern "C" {
        fn ANativeWindow_fromSurface(env: Env, surface: *mut c_void) -> *mut c_void;
        fn ANativeWindow_release(window: *mut c_void);
        fn ANativeWindow_setBuffersGeometry(window: *mut c_void, width: i32, height: i32, format: i32) -> i32;
        fn ANativeWindow_lock(window: *mut c_void, out: *mut Buffer, dirty: *mut Rect) -> i32;
        fn ANativeWindow_unlockAndPost(window: *mut c_void) -> i32;
    }

    type EGLDisplay = *mut c_void;
    type EGLConfig = *mut c_void;
    type EGLSurface = *mut c_void;
    type EGLContext = *mut c_void;
    type EGLBoolean = u32;
    type EGLint = i32;

    const EGL_DEFAULT_DISPLAY: *mut c_void = ptr::null_mut();
    const EGL_NO_DISPLAY: EGLDisplay = ptr::null_mut();
    const EGL_NO_SURFACE: EGLSurface = ptr::null_mut();
    const EGL_NO_CONTEXT: EGLContext = ptr::null_mut();
    const EGL_FALSE: EGLBoolean = 0;
    const EGL_RED_SIZE: EGLint = 0x3024;
    const EGL_GREEN_SIZE: EGLint = 0x3023;
    const EGL_BLUE_SIZE: EGLint = 0x3022;
    const EGL_ALPHA_SIZE: EGLint = 0x3021;
    const EGL_SURFACE_TYPE: EGLint = 0x3033;
    const EGL_WINDOW_BIT: EGLint = 0x0004;
    const EGL_RENDERABLE_TYPE: EGLint = 0x3040;
    const EGL_OPENGL_ES3_BIT: EGLint = 0x0040;
    const EGL_NONE: EGLint = 0x3038;
    const EGL_CONTEXT_CLIENT_VERSION: EGLint = 0x3098;
    const EGL_EXTENSIONS: EGLint = 0x3055;
    const EGL_WIDTH: EGLint = 0x3057;
    const EGL_HEIGHT: EGLint = 0x3056;
    const EGL_GL_COLORSPACE_KHR: EGLint = 0x309D;
    const EGL_GL_COLORSPACE_BT2020_PQ_EXT: EGLint = 0x3340;

    #[link(name = "EGL")]
    extern "C" {
        fn eglGetDisplay(display_id: *mut c_void) -> EGLDisplay;
        fn eglInitialize(dpy: EGLDisplay, major: *mut EGLint, minor: *mut EGLint) -> EGLBoolean;
        fn eglQueryString(dpy: EGLDisplay, name: EGLint) -> *const c_char;
        fn eglChooseConfig(dpy: EGLDisplay, attrib_list: *const EGLint, configs: *mut EGLConfig, config_size: EGLint, num_config: *mut EGLint) -> EGLBoolean;
        fn eglCreateWindowSurface(dpy: EGLDisplay, config: EGLConfig, win: *mut c_void, attrib_list: *const EGLint) -> EGLSurface;
        fn eglCreateContext(dpy: EGLDisplay, config: EGLConfig, share_context: EGLContext, attrib_list: *const EGLint) -> EGLContext;
        fn eglMakeCurrent(dpy: EGLDisplay, draw: EGLSurface, read: EGLSurface, ctx: EGLContext) -> EGLBoolean;
        fn eglSwapInterval(dpy: EGLDisplay, interval: EGLint) -> EGLBoolean;
        fn eglSwapBuffers(dpy: EGLDisplay, surface: EGLSurface) -> EGLBoolean;
        fn eglQuerySurface(dpy: EGLDisplay, surface: EGLSurface, attribute: EGLint, value: *mut EGLint) -> EGLBoolean;
        fn eglDestroySurface(dpy: EGLDisplay, surface: EGLSurface) -> EGLBoolean;
        fn eglDestroyContext(dpy: EGLDisplay, ctx: EGLContext) -> EGLBoolean;
    }

    type GLuint = u32;
    type GLint = i32;
    type GLenum = u32;
    type GLsizei = i32;

    const GL_TRIANGLES: GLenum = 0x0004;
    const GL_TEXTURE_2D: GLenum = 0x0DE1;
    const GL_UNSIGNED_BYTE: GLenum = 0x1401;
    const GL_RGBA: GLenum = 0x1908;
    const GL_RGBA8: GLint = 0x8058;
    const GL_RGB10_A2: GLint = 0x8059;
    const GL_UNSIGNED_INT_2_10_10_10_REV: GLenum = 0x8368;
    const FRAME_FORMAT_RGB10A2_PQ: i32 = 1;
    const GL_LINEAR: GLint = 0x2601;
    const GL_CLAMP_TO_EDGE: GLint = 0x812F;
    const GL_TEXTURE_MAG_FILTER: GLenum = 0x2800;
    const GL_TEXTURE_MIN_FILTER: GLenum = 0x2801;
    const GL_TEXTURE_WRAP_S: GLenum = 0x2802;
    const GL_TEXTURE_WRAP_T: GLenum = 0x2803;
    const GL_UNPACK_ROW_LENGTH: GLenum = 0x0CF2;
    const GL_UNPACK_ALIGNMENT: GLenum = 0x0CF5;
    const GL_VERTEX_SHADER: GLenum = 0x8B31;
    const GL_FRAGMENT_SHADER: GLenum = 0x8B30;
    const GL_COMPILE_STATUS: GLenum = 0x8B81;
    const GL_LINK_STATUS: GLenum = 0x8B82;

    #[link(name = "GLESv3")]
    extern "C" {
        fn glCreateShader(ty: GLenum) -> GLuint;
        fn glShaderSource(shader: GLuint, count: GLsizei, string: *const *const u8, length: *const GLint);
        fn glCompileShader(shader: GLuint);
        fn glGetShaderiv(shader: GLuint, pname: GLenum, params: *mut GLint);
        fn glDeleteShader(shader: GLuint);
        fn glCreateProgram() -> GLuint;
        fn glAttachShader(program: GLuint, shader: GLuint);
        fn glLinkProgram(program: GLuint);
        fn glGetProgramiv(program: GLuint, pname: GLenum, params: *mut GLint);
        fn glDeleteProgram(program: GLuint);
        fn glUseProgram(program: GLuint);
        fn glGenTextures(n: GLsizei, textures: *mut GLuint);
        fn glBindTexture(target: GLenum, texture: GLuint);
        fn glTexParameteri(target: GLenum, pname: GLenum, param: GLint);
        fn glTexImage2D(target: GLenum, level: GLint, internalformat: GLint, width: GLsizei, height: GLsizei, border: GLint, format: GLenum, ty: GLenum, pixels: *const c_void);
        fn glTexSubImage2D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, width: GLsizei, height: GLsizei, format: GLenum, ty: GLenum, pixels: *const c_void);
        fn glDeleteTextures(n: GLsizei, textures: *const GLuint);
        fn glPixelStorei(pname: GLenum, param: GLint);
        fn glViewport(x: GLint, y: GLint, width: GLsizei, height: GLsizei);
        fn glDrawArrays(mode: GLenum, first: GLint, count: GLsizei);
        fn glGenVertexArrays(n: GLsizei, arrays: *mut GLuint);
        fn glBindVertexArray(array: GLuint);
        fn glDeleteVertexArrays(n: GLsizei, arrays: *const GLuint);
    }

    const VERT_SRC: &[u8] = b"#version 300 es\n\
out vec2 v_uv;\n\
void main() {\n\
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);\n\
    v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);\n\
    gl_Position = vec4(p, 0.0, 1.0);\n\
}\n\0";

    // highp is required for 1440x2560 texture coordinates: mediump (16-bit float) has only 10
    // mantissa bits, leaving half of the 2560 rows off by more than a quarter texel on Mali GPUs.
    const FRAG_SRC: &[u8] = b"#version 300 es\n\
precision highp float;\n\
in vec2 v_uv;\n\
uniform sampler2D u_tex;\n\
out vec4 o_color;\n\
void main() {\n\
    vec4 c = texture(u_tex, v_uv);\n\
    o_color = vec4(c.b, c.g, c.r, 1.0);\n\
}\n\0";

    // Maps the kernel's sRGB BT.709 BGRA8 frame into BT.2020 ST 2084 PQ (SDR reference white = 203 nits).
    const FRAG_SRC_HDR_PQ: &[u8] = b"#version 300 es\n\
precision highp float;\n\
in vec2 v_uv;\n\
uniform sampler2D u_tex;\n\
out vec4 o_color;\n\
vec3 srgb_to_linear(vec3 v) {\n\
    vec3 lo = v / 12.92;\n\
    vec3 hi = pow((v + 0.055) / 1.055, vec3(2.4));\n\
    return mix(lo, hi, step(vec3(0.04045), v));\n\
}\n\
void main() {\n\
    vec4 c = texture(u_tex, v_uv);\n\
    vec3 lin709 = srgb_to_linear(vec3(c.b, c.g, c.r));\n\
    const mat3 k709To2020 = mat3(\n\
        0.6274040, 0.0690970, 0.0163916,\n\
        0.3292820, 0.9195400, 0.0880132,\n\
        0.0433136, 0.0113612, 0.8955950\n\
    );\n\
    vec3 scaled = clamp(k709To2020 * lin709 * 0.0203, 0.0, 1.0);\n\
    const float m1 = 2610.0 / 16384.0;\n\
    const float m2 = 2523.0 / 4096.0 * 128.0;\n\
    const float c1 = 3424.0 / 4096.0;\n\
    const float c2 = 2413.0 / 4096.0 * 32.0;\n\
    const float c3 = 2392.0 / 4096.0 * 32.0;\n\
    vec3 p = pow(scaled, vec3(m1));\n\
    vec3 pq = pow((c1 + c2 * p) / (1.0 + c3 * p), vec3(m2));\n\
    o_color = vec4(pq, 1.0);\n\
}\n\0";

    const FRAG_SRC_PQ_PASSTHROUGH: &[u8] = b"#version 300 es\n\
precision highp float;\n\
in vec2 v_uv;\n\
uniform sampler2D u_tex;\n\
out vec4 o_color;\n\
void main() {\n\
    vec4 c = texture(u_tex, v_uv);\n\
    o_color = vec4(c.rgb, 1.0);\n\
}\n\0";

    struct GlState {
        dpy: EGLDisplay,
        surf: EGLSurface,
        ctx: EGLContext,
        prog: GLuint,
        prog_pq: GLuint,
        hdr_surface: bool,
        vao: GLuint,
        tex: GLuint,
        tex_w: i32,
        tex_h: i32,
        tex_fmt: i32,
    }

    impl GlState {
        unsafe fn compile(ty: GLenum, src: &[u8]) -> Option<GLuint> {
            let s = glCreateShader(ty);
            if s == 0 { return None; }
            let ptr = src.as_ptr();
            let len = (src.len() - 1) as GLint;
            glShaderSource(s, 1, &ptr, &len);
            glCompileShader(s);
            let mut ok = 0;
            glGetShaderiv(s, GL_COMPILE_STATUS, &mut ok);
            if ok == 0 {
                glDeleteShader(s);
                return None;
            }
            Some(s)
        }

        unsafe fn try_init(dpy: EGLDisplay, anw: *mut c_void, hdr: bool) -> Option<Self> {
            let cfg_attrs_hdr = [
                EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
                EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
                EGL_RED_SIZE, 10,
                EGL_GREEN_SIZE, 10,
                EGL_BLUE_SIZE, 10,
                EGL_ALPHA_SIZE, 2,
                EGL_NONE,
            ];
            let cfg_attrs_sdr = [
                EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
                EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
                EGL_RED_SIZE, 8,
                EGL_GREEN_SIZE, 8,
                EGL_BLUE_SIZE, 8,
                EGL_NONE,
            ];
            let cfg_attrs = if hdr { cfg_attrs_hdr.as_ptr() } else { cfg_attrs_sdr.as_ptr() };
            let mut cfg: EGLConfig = ptr::null_mut();
            let mut n = 0;
            if eglChooseConfig(dpy, cfg_attrs, &mut cfg, 1, &mut n) == EGL_FALSE || n == 0 {
                return None;
            }
            let surf_attrs_hdr = [
                EGL_GL_COLORSPACE_KHR, EGL_GL_COLORSPACE_BT2020_PQ_EXT,
                EGL_NONE,
            ];
            let surf_attrs = if hdr { surf_attrs_hdr.as_ptr() } else { ptr::null() };
            let surf = eglCreateWindowSurface(dpy, cfg, anw, surf_attrs);
            if surf == EGL_NO_SURFACE { return None; }
            let ctx_attrs = [EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE];
            let ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attrs.as_ptr());
            if ctx == EGL_NO_CONTEXT {
                eglDestroySurface(dpy, surf);
                return None;
            }
            if eglMakeCurrent(dpy, surf, surf, ctx) == EGL_FALSE {
                eglDestroyContext(dpy, ctx);
                eglDestroySurface(dpy, surf);
                return None;
            }
            // DWM already paces frames to the display clock; avoid stalling an extra VSync here.
            eglSwapInterval(dpy, 0);

            let prog = Self::link_program(VERT_SRC, if hdr { FRAG_SRC_HDR_PQ } else { FRAG_SRC });
            let prog = match prog {
                Some(p) => p,
                None => { Self::teardown_egl(dpy, surf, ctx); return None; }
            };
            let prog_pq = if hdr {
                Self::link_program(VERT_SRC, FRAG_SRC_PQ_PASSTHROUGH).unwrap_or(0)
            } else {
                0
            };
            let mut vao = 0;
            glGenVertexArrays(1, &mut vao);
            let mut tex = 0;
            glGenTextures(1, &mut tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            glUseProgram(prog);
            glBindVertexArray(vao);
            Some(Self { dpy, surf, ctx, prog, prog_pq, hdr_surface: hdr, vao, tex, tex_w: 0, tex_h: 0, tex_fmt: -1 })
        }

        unsafe fn link_program(vert_src: &[u8], frag_src: &[u8]) -> Option<GLuint> {
            let vs = Self::compile(GL_VERTEX_SHADER, vert_src)?;
            let fs = match Self::compile(GL_FRAGMENT_SHADER, frag_src) {
                Some(f) => f,
                None => { glDeleteShader(vs); return None; }
            };
            let prog = glCreateProgram();
            glAttachShader(prog, vs);
            glAttachShader(prog, fs);
            glLinkProgram(prog);
            glDeleteShader(vs);
            glDeleteShader(fs);
            let mut ok = 0;
            glGetProgramiv(prog, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                glDeleteProgram(prog);
                return None;
            }
            Some(prog)
        }

        unsafe fn new(anw: *mut c_void, request_hdr: bool) -> Option<Self> {
            let dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
            if dpy == EGL_NO_DISPLAY { return None; }
            let mut maj = 0;
            let mut min = 0;
            if eglInitialize(dpy, &mut maj, &mut min) == EGL_FALSE { return None; }
            if request_hdr {
                let raw = eglQueryString(dpy, EGL_EXTENSIONS);
                let exts = if raw.is_null() { "" } else { CStr::from_ptr(raw).to_str().unwrap_or("") };
                if supports_bt2020_pq_extensions(exts) {
                    if let Some(gl) = Self::try_init(dpy, anw, true) {
                        return Some(gl);
                    }
                }
            }
            Self::try_init(dpy, anw, false)
        }

        unsafe fn teardown_egl(dpy: EGLDisplay, surf: EGLSurface, ctx: EGLContext) {
            eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            eglDestroyContext(dpy, ctx);
            eglDestroySurface(dpy, surf);
        }

        /// Uploads `[left, right) x [top, bottom)` in 128-row bands so both full-frame and large
        /// partial updates avoid the Android 16 VM GPU 3-page (12,288-byte) read-offset bug.
        unsafe fn upload_rect(&self, from: *const u8, stride: i32, left: i32, top: i32, right: i32, bottom: i32, gl_type: GLenum) {
            let w = right - left;
            if w <= 0 || bottom <= top {
                return;
            }
            for (y, rows) in upload_bands(top, bottom, UPLOAD_BAND_ROWS) {
                let sub = from.add(y as usize * stride as usize + left as usize * 4);
                glTexSubImage2D(GL_TEXTURE_2D, 0, left, y, w, rows, GL_RGBA, gl_type, sub as *const c_void);
            }
        }

        unsafe fn draw(&mut self, from: *const u8, stride: i32, width: i32, height: i32, left: i32, top: i32, right: i32, bottom: i32, format: i32) -> i32 {
            if width <= 0 || height <= 0 || stride < width.saturating_mul(4) || (stride & 3) != 0 {
                return -1;
            }
            let use_pq = self.hdr_surface && self.prog_pq != 0 && format == FRAME_FORMAT_RGB10A2_PQ;
            let internal_fmt = if use_pq { GL_RGB10_A2 } else { GL_RGBA8 };
            let gl_type = if use_pq { GL_UNSIGNED_INT_2_10_10_10_REV } else { GL_UNSIGNED_BYTE };
            let eff_fmt = if use_pq { FRAME_FORMAT_RGB10A2_PQ } else { 0 };
            let began = std::time::Instant::now();
            glBindTexture(GL_TEXTURE_2D, self.tex);
            glPixelStorei(GL_UNPACK_ROW_LENGTH, stride / 4);
            if self.tex_w != width || self.tex_h != height || self.tex_fmt != eff_fmt {
                // Allocate empty storage first, then upload in 128-row bands (see UPLOAD_BAND_ROWS).
                glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt, width, height, 0, GL_RGBA, gl_type, ptr::null());
                self.tex_w = width;
                self.tex_h = height;
                self.tex_fmt = eff_fmt;
                self.upload_rect(from, stride, 0, 0, width, height, gl_type);
            } else {
                let l = left.clamp(0, width);
                let t = top.clamp(0, height);
                let r = right.clamp(l, width);
                let b = bottom.clamp(t, height);
                if r > l && b > t {
                    let dirty_px = (r - l) as i64 * (b - t) as i64;
                    let total_px = width as i64 * height as i64;
                    if dirty_px * 2 >= total_px {
                        // Orphan/ghost texture storage on large updates so the GPU does not stall waiting
                        // for the prior frame, then upload in 128-row bands to stay pixel-exact on the VM.
                        glTexImage2D(GL_TEXTURE_2D, 0, internal_fmt, width, height, 0, GL_RGBA, gl_type, ptr::null());
                        self.upload_rect(from, stride, 0, 0, width, height, gl_type);
                    } else {
                        self.upload_rect(from, stride, l, t, r, b, gl_type);
                    }
                }
            }
            let mut sw = 0;
            let mut sh = 0;
            eglQuerySurface(self.dpy, self.surf, EGL_WIDTH, &mut sw);
            eglQuerySurface(self.dpy, self.surf, EGL_HEIGHT, &mut sh);
            if sw > 0 && sh > 0 {
                glViewport(0, 0, sw, sh);
            }
            glUseProgram(if use_pq { self.prog_pq } else { self.prog });
            glBindVertexArray(self.vao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            let took = began.elapsed().as_micros() as i32;
            if eglSwapBuffers(self.dpy, self.surf) == EGL_FALSE { -1 } else { took }
        }
    }

    impl Drop for GlState {
        fn drop(&mut self) {
            unsafe {
                eglMakeCurrent(self.dpy, self.surf, self.surf, self.ctx);
                glDeleteTextures(1, &self.tex);
                glDeleteVertexArrays(1, &self.vao);
                glDeleteProgram(self.prog);
                if self.prog_pq != 0 {
                    glDeleteProgram(self.prog_pq);
                }
                Self::teardown_egl(self.dpy, self.surf, self.ctx);
            }
        }
    }

    struct WindowState {
        anw: *mut c_void,
        hdr: bool,
        gl: Option<GlState>,
        gl_tried: bool,
        cpu_geom_set: bool,
    }

    /// `Native.open(Surface, hdr): Long`, 0 if it is gone.
    #[no_mangle]
    unsafe extern "system" fn Java_run_w10m_app_Native_open(env: Env, _: *mut c_void, surface: *mut c_void, hdr: u8) -> i64 {
        let anw = ANativeWindow_fromSurface(env, surface);
        if anw.is_null() { return 0; }
        Box::into_raw(Box::new(WindowState { anw, hdr: hdr != 0, gl: None, gl_tried: false, cpu_geom_set: false })) as i64
    }

    #[no_mangle]
    unsafe extern "system" fn Java_run_w10m_app_Native_close(_: Env, _: *mut c_void, handle: i64) {
        if handle == 0 { return; }
        let state = Box::from_raw(handle as *mut WindowState);
        let anw = state.anw;
        drop(state);
        ANativeWindow_release(anw);
    }

    /// `Native.draw(window, ByteBuffer, stride in bytes, width, height, left, top, right, bottom): Int`: how long the
    /// upload/copy took in microseconds, or less than 0 when there is no buffer for it. The caller has looked that the
    /// memory is as large as it says.
    #[no_mangle]
    #[allow(clippy::too_many_arguments)]
    unsafe extern "system" fn Java_run_w10m_app_Native_draw(env: Env, _: *mut c_void, handle: i64, picture: *mut c_void, stride: i32, width: i32, height: i32, left: i32, top: i32, right: i32, bottom: i32, format: i32) -> i32 {
        if handle == 0 { return -1; }
        let state = &mut *(handle as *mut WindowState);
        let address: extern "system" fn(Env, *mut c_void) -> *const u8 = std::mem::transmute((**env)[GET_DIRECT_BUFFER_ADDRESS]);
        let from = address(env, picture);
        if from.is_null() { return -1; }

        if !state.gl_tried {
            state.gl_tried = true;
            state.gl = GlState::new(state.anw, state.hdr);
        }
        if let Some(gl) = state.gl.as_mut() {
            let took = gl.draw(from, stride, width, height, left, top, right, bottom, format);
            if took >= 0 { return took; }
            // Surface lost or swap failed; drop GL state so next surface recreates cleanly.
            state.gl = None;
            return -1;
        }

        // Fallback CPU path (ANativeWindow_lock + NEON BGRA->RGBX copy)
        if !state.cpu_geom_set {
            ANativeWindow_setBuffersGeometry(state.anw, width, height, 2); // WINDOW_FORMAT_RGBX_8888
            state.cpu_geom_set = true;
        }
        let mut b: Buffer = std::mem::zeroed();
        // It comes back larger when the buffer does not have the picture before this one.
        let mut r = Rect { left, top, right, bottom };
        if ANativeWindow_lock(state.anw, &mut b, &mut r) != 0 {
            return -1;
        }
        let began = std::time::Instant::now();
        // RGBA and RGBX
        if b.format == 1 || b.format == 2 {
            let (left, top) = (r.left.max(0), r.top.max(0));
            let (right, bottom) = (r.right.min(width).min(b.width), r.bottom.min(height).min(b.height));
            for y in top..bottom {
                let src = from.add(y as usize * stride as usize + left as usize * 4);
                let dst = (b.bits as *mut u8).add((y as usize * b.stride as usize + left as usize) * 4);
                copy_row(src, dst, (right - left).max(0) as usize);
            }
        }
        let took = began.elapsed().as_micros() as i32;
        if ANativeWindow_unlockAndPost(state.anw) != 0 { -1 } else { took }
    }
}

#[cfg(test)]
mod tests {
    use super::{has_egl_extension, supports_bt2020_pq_extensions, upload_bands, UPLOAD_BAND_ROWS};

    #[test]
    fn egl_extension_check_is_token_exact() {
        let exts = "EGL_KHR_gl_colorspace EGL_EXT_gl_colorspace_bt2020_pq EGL_KHR_image";
        assert!(has_egl_extension(exts, "EGL_KHR_gl_colorspace"));
        assert!(!has_egl_extension(exts, "EGL_KHR_gl"));
        assert!(supports_bt2020_pq_extensions(exts));
        assert!(!supports_bt2020_pq_extensions("EGL_KHR_gl_colorspace"));
        assert!(!supports_bt2020_pq_extensions("EGL_EXT_gl_colorspace_bt2020_pq"));
        assert!(!supports_bt2020_pq_extensions(""));
    }

    #[test]
    fn upload_bands_covers_exact_rows() {
        let full: Vec<_> = upload_bands(0, 2560, UPLOAD_BAND_ROWS).collect();
        assert_eq!(full.len(), 20);
        assert_eq!(full.first(), Some(&(0, 128)));
        assert_eq!(full.last(), Some(&(2432, 128)));
        assert_eq!(full.iter().map(|&(_, r)| r).sum::<i32>(), 2560);

        let partial: Vec<_> = upload_bands(5, 200, UPLOAD_BAND_ROWS).collect();
        assert_eq!(partial, vec![(5, 128), (133, 67)]);

        let small: Vec<_> = upload_bands(10, 50, UPLOAD_BAND_ROWS).collect();
        assert_eq!(small, vec![(10, 40)]);

        assert!(upload_bands(10, 10, UPLOAD_BAND_ROWS).next().is_none());
        assert!(upload_bands(20, 10, UPLOAD_BAND_ROWS).next().is_none());
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn red_and_blue_change_places() {
        for n in [0, 1, 15, 16, 17, 100] {
            let from: Vec<u8> = (0..n * 4).map(|i| i as u8).collect();
            let mut to = vec![0u8; n * 4 + 4];
            unsafe { super::copy_row(from.as_ptr(), to.as_mut_ptr(), n) };
            for i in 0..n {
                let p = &from[i * 4..];
                assert_eq!(to[i * 4..][..4], [p[2], p[1], p[0], 255], "{i} of {n}");
            }
            assert_eq!(to[n * 4..], [0; 4]);
        }
    }
}
