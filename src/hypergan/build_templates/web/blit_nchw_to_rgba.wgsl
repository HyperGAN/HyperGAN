// HyperGAN WebGPU compute shader: zero-copy NCHW / NHWC float buffer -> RGBA8 texture blit.

struct BlitParams {
  width: u32,
  height: u32,
  channels: u32,
  layout: u32,   // 0 = NCHW, 1 = NHWC
  adapter: u32,  // 0 = [-1, 1] tanh, 1 = [0, 1] float, 2 = [0, 255] float/u8
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: BlitParams;
@group(0) @binding(1) var<storage, read> src_buf: array<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba8unorm, write>;

fn normalize_channel(val: f32) -> f32 {
  if (params.adapter == 2u) {
    return clamp(val / 255.0, 0.0, 1.0);
  }
  if (params.adapter == 1u) {
    return clamp(val, 0.0, 1.0);
  }
  return clamp(val * 0.5 + 0.5, 0.0, 1.0);
}

fn read_channel(pixel_idx: u32, ch: u32, hw: u32) -> f32 {
  let c = min(ch, params.channels - 1u);
  if (params.layout == 1u) {
    return src_buf[pixel_idx * params.channels + c];
  }
  return src_buf[c * hw + pixel_idx];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let hw = params.width * params.height;
  let pixel_idx = gid.y * params.width + gid.x;

  let r = normalize_channel(read_channel(pixel_idx, 0u, hw));
  let g = normalize_channel(read_channel(pixel_idx, select(0u, 1u, params.channels >= 2u), hw));
  let b = normalize_channel(read_channel(pixel_idx, select(0u, 2u, params.channels >= 3u), hw));
  let a = select(1.0, normalize_channel(read_channel(pixel_idx, 3u, hw)), params.channels >= 4u);

  textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(r, g, b, a));
}
