#[compute]
#version 450

// HyperGAN Godot 4 RenderingDevice compute shader:
// Converts NCHW / NHWC float output storage buffer -> rgba8 Texture2DRD image.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly buffer SrcBuffer {
    float data[];
} src_buf;

layout(set = 0, binding = 1, rgba8) uniform writeonly image2D dst_tex;

layout(push_constant, std430) uniform Params {
    int width;
    int height;
    int channels;
    int layout_mode;   // 0 = NCHW, 1 = NHWC
    int adapter_mode;  // 0 = [-1, 1], 1 = [0, 1], 2 = [0, 255]
    int _pad0;
    int _pad1;
    int _pad2;
} params;

float normalize_channel(float v) {
    if (params.adapter_mode == 2) {
        return clamp(v / 255.0, 0.0, 1.0);
    }
    if (params.adapter_mode == 1) {
        return clamp(v, 0.0, 1.0);
    }
    return clamp(v * 0.5 + 0.5, 0.0, 1.0);
}

float read_channel(int pixel_idx, int ch, int hw) {
    int c = min(ch, max(0, params.channels - 1));
    if (params.layout_mode == 1) {
        return src_buf.data[pixel_idx * params.channels + c];
    }
    return src_buf.data[c * hw + pixel_idx];
}

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    int hw = params.width * params.height;
    int pixel_idx = gid.y * params.width + gid.x;

    float r = normalize_channel(read_channel(pixel_idx, 0, hw));
    float g = normalize_channel(read_channel(pixel_idx, params.channels >= 2 ? 1 : 0, hw));
    float b = normalize_channel(read_channel(pixel_idx, params.channels >= 3 ? 2 : 0, hw));
    float a = params.channels >= 4 ? normalize_channel(read_channel(pixel_idx, 3, hw)) : 1.0;

    imageStore(dst_tex, gid, vec4(r, g, b, a));
}
