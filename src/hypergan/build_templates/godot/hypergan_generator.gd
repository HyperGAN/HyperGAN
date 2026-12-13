## Auto-parameterized HyperGAN Godot 4 GDScript runner.
## Uses WorkerThreadPool for off-main-thread inference and RenderingDevice + Texture2DRD
## with shaders/nchw_to_rgba.glsl for GPU NCHW/NHWC -> RGBA8 texture blitting.
## Artifact: {{MODEL_NAME_C}} | Precision: {{PRECISION}} | Opset: {{OPSET}} | Batch: {{BATCH}}
extends Node
class_name HyperGANGeneratorGD

signal sample_ready(texture: Texture2D, latency_ms: float)
signal sample_failed(message: String)

const MODEL_NAME := "{{MODEL_NAME_C}}"
const PRIMARY_ONNX_REL := "{{PRIMARY_ONNX}}"
const PRIOR_BIN_REL := "{{PRIOR_BIN}}"
const PRIOR_MODE := "{{PRIOR_MODE}}"
const PRIOR_KIND := "{{PRIOR_KIND}}"
const PRIOR_CODE_LAW := "{{PRIOR_CODE_LAW}}"
const USES_INLINE_PRIOR := {{USES_INLINE_PRIOR}}
const LATENT_DIM := {{Z_DIM}}
const NUM_PARTICLES := {{NUM_PARTICLES}}
const PRIOR_SIGMA: float = {{PRIOR_SIGMA}}
const PRIOR_INIT_STD: float = {{PRIOR_INIT_STD}}

const LATENT_INPUT_NAME := "{{LATENT_INPUT_NAME}}"
const OUTPUT_NAME := "{{OUTPUT_NAME}}"
const OUTPUT_LAYOUT := "{{OUTPUT_LAYOUT}}"
const OUTPUT_ADAPTER := "{{OUTPUT_ADAPTER}}"
const IS_IMAGE_OUTPUT := {{IS_IMAGE}}
const OUT_CHANNELS := {{OUT_CHANNELS}}
const OUT_HEIGHT := {{OUT_HEIGHT}}
const OUT_WIDTH := {{OUT_WIDTH}}

const CONDITIONER_KIND := "{{CONDITIONER_KIND}}"
const CONDITIONER_INPUT_NAME := "{{CONDITIONER_INPUT_NAME}}"

@export var onnx_runner_node: NodePath
@export var prior_bin_path: String = "{{PRIOR_BIN_RES_PATH}}"
@export var shader_path: String = "res://addons/hypergan/shaders/nchw_to_rgba.glsl"
@export var sigma_scale: float = 1.0

var _prior_centers := PackedFloat32Array()
var _rd: RenderingDevice = null
var _shader_rid: RID
var _pipeline_rid: RID
var _dst_tex_rid: RID
var _src_buf_rid: RID
var _texture_rd: Texture2DRD = null
var _active_task_id: int = -1


func _ready() -> void:
	load_prior_bin(prior_bin_path)
	if IS_IMAGE_OUTPUT:
		_setup_compute_blit()


func _exit_tree() -> void:
	if _active_task_id >= 0:
		WorkerThreadPool.wait_for_task_completion(_active_task_id)
		_active_task_id = -1
	_cleanup_compute_blit()


func load_prior_bin(path: String) -> bool:
	if USES_INLINE_PRIOR or PRIOR_CODE_LAW == "fresh_gaussian" or PRIOR_KIND == "gaussian" or NUM_PARTICLES <= 0:
		return false
	if path.is_empty() or not FileAccess.file_exists(path):
		return false
	var bytes := FileAccess.get_file_as_bytes(path)
	var expected := NUM_PARTICLES * LATENT_DIM
	if bytes.size() < expected * 2:
		push_warning("[HyperGAN] prior.bin truncated (%d bytes < %d expected)" % [bytes.size(), expected * 2])
		return false
	_prior_centers.resize(expected)
	for i in range(expected):
		_prior_centers[i] = bytes.decode_half(i * 2)
	return true


func sample_latent(seed_val: int, particle_override: int = -1) -> PackedFloat32Array:
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_val
	var z := PackedFloat32Array()
	z.resize(LATENT_DIM)

	var use_particles := (
		_prior_centers.size() == NUM_PARTICLES * LATENT_DIM
		and NUM_PARTICLES > 0
		and PRIOR_CODE_LAW != "fresh_gaussian"
		and PRIOR_KIND != "gaussian"
	)
	if use_particles:
		var idx := posmod(particle_override, NUM_PARTICLES) if particle_override >= 0 else rng.randi_range(0, NUM_PARTICLES - 1)
		var offset := idx * LATENT_DIM
		var eff_sigma := PRIOR_SIGMA * sigma_scale
		for d in range(LATENT_DIM):
			z[d] = _prior_centers[offset + d] + eff_sigma * rng.randfn(0.0, 1.0)
		return z

	var std := PRIOR_INIT_STD * sigma_scale
	for d in range(LATENT_DIM):
		z[d] = rng.randfn(0.0, std)
	return z


static func slerp_latent(a: PackedFloat32Array, b: PackedFloat32Array, t: float) -> PackedFloat32Array:
	var n := mini(a.size(), b.size())
	var alpha := clampf(t, 0.0, 1.0)
	var out := PackedFloat32Array()
	out.resize(n)

	var norm_a := 0.0
	var norm_b := 0.0
	var dot := 0.0
	for i in range(n):
		norm_a += a[i] * a[i]
		norm_b += b[i] * b[i]
		dot += a[i] * b[i]
	norm_a = sqrt(norm_a)
	norm_b = sqrt(norm_b)
	if norm_a < 1e-8 or norm_b < 1e-8:
		for i in range(n):
			out[i] = lerpf(a[i], b[i], alpha)
		return out
	var cos_theta := clampf(dot / (norm_a * norm_b), -1.0, 1.0)
	if absf(cos_theta) > 0.9995:
		for i in range(n):
			out[i] = lerpf(a[i], b[i], alpha)
		return out
	var theta := acos(cos_theta)
	var sin_theta := sin(theta)
	var wa := sin((1.0 - alpha) * theta) / sin_theta
	var wb := sin(alpha * theta) / sin_theta
	var target_norm := (1.0 - alpha) * norm_a + alpha * norm_b
	for i in range(n):
		out[i] = (wa * (a[i] / norm_a) + wb * (b[i] / norm_b)) * target_norm
	return out


func request_sample_async(seed_val: int, conditioning: PackedFloat32Array = PackedFloat32Array()) -> void:
	if _active_task_id >= 0 and not WorkerThreadPool.is_task_completed(_active_task_id):
		return
	var runner := get_node_or_null(onnx_runner_node)
	if runner == null or not runner.has_method("RunSample"):
		sample_failed.emit("Assign onnx_runner_node to a HyperGANGenerator.cs node implementing RunSample().")
		return
	_active_task_id = WorkerThreadPool.add_task(func() -> void:
		var t0 := Time.get_ticks_usec()
		var out_floats: PackedFloat32Array = runner.call("RunSample", seed_val, conditioning, sigma_scale)
		var dt_ms := float(Time.get_ticks_usec() - t0) / 1000.0
		call_deferred("_on_worker_finished", out_floats, dt_ms)
	)


func _on_worker_finished(output_floats: PackedFloat32Array, latency_ms: float) -> void:
	_active_task_id = -1
	if output_floats.is_empty():
		sample_failed.emit("ONNX runner returned an empty output tensor.")
		return
	if not IS_IMAGE_OUTPUT:
		sample_ready.emit(null, latency_ms)
		return
	if _texture_rd != null and _pipeline_rid.is_valid():
		_dispatch_compute_blit(output_floats)
		sample_ready.emit(_texture_rd, latency_ms)
	else:
		var img := _cpu_convert_to_image(output_floats)
		sample_ready.emit(ImageTexture.create_from_image(img), latency_ms)


func _setup_compute_blit() -> void:
	if not ResourceLoader.exists(shader_path):
		return
	var shader_file: RDShaderFile = load(shader_path)
	if shader_file == null:
		return
	var spirv: RDShaderSPIRV = shader_file.get_spirv()
	_texture_rd = Texture2DRD.new()
	RenderingServer.call_on_render_thread(_setup_compute_blit_rt.bind(spirv))


func _setup_compute_blit_rt(spirv: RDShaderSPIRV) -> void:
	_rd = RenderingServer.get_rendering_device()
	if _rd == null:
		return
	_shader_rid = _rd.shader_create_from_spirv(spirv)
	_pipeline_rid = _rd.compute_pipeline_create(_shader_rid)

	var fmt := RDTextureFormat.new()
	fmt.width = OUT_WIDTH
	fmt.height = OUT_HEIGHT
	fmt.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
	fmt.usage_bits = (
		RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
		| RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
		| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	)
	_dst_tex_rid = _rd.texture_create(fmt, RDTextureView.new())
	if _texture_rd != null:
		_texture_rd.texture_rd_rid = _dst_tex_rid


func _dispatch_compute_blit(output_floats: PackedFloat32Array) -> void:
	RenderingServer.call_on_render_thread(_dispatch_compute_blit_rt.bind(output_floats.to_byte_array()))


func _dispatch_compute_blit_rt(byte_data: PackedByteArray) -> void:
	if _rd == null or not _pipeline_rid.is_valid() or not _dst_tex_rid.is_valid():
		return
	if _src_buf_rid.is_valid():
		_rd.free_rid(_src_buf_rid)
	_src_buf_rid = _rd.storage_buffer_create(byte_data.size(), byte_data)

	var u_buf := RDUniform.new()
	u_buf.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	u_buf.binding = 0
	u_buf.add_id(_src_buf_rid)

	var u_tex := RDUniform.new()
	u_tex.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
	u_tex.binding = 1
	u_tex.add_id(_dst_tex_rid)

	var uniform_set := _rd.uniform_set_create([u_buf, u_tex], _shader_rid, 0)
	var layout_code := 1 if OUTPUT_LAYOUT == "nhwc" else 0
	var adapter_code := 2 if OUTPUT_ADAPTER == "rgba_u8" else (1 if OUTPUT_ADAPTER in ["rgb01", "rgba01"] else 0)
	var push := PackedInt32Array([OUT_WIDTH, OUT_HEIGHT, OUT_CHANNELS, layout_code, adapter_code, 0, 0, 0]).to_byte_array()

	var cl := _rd.compute_list_begin()
	_rd.compute_list_bind_compute_pipeline(cl, _pipeline_rid)
	_rd.compute_list_bind_uniform_set(cl, uniform_set, 0)
	_rd.compute_list_set_push_constant(cl, push, push.size())
	_rd.compute_list_dispatch(cl, ceili(float(OUT_WIDTH) / 8.0), ceili(float(OUT_HEIGHT) / 8.0), 1)
	_rd.compute_list_end()
	_rd.free_rid(uniform_set)


func _cleanup_compute_blit() -> void:
	if _texture_rd != null:
		_texture_rd.texture_rd_rid = RID()
		_texture_rd = null
	RenderingServer.call_on_render_thread(_cleanup_compute_blit_rt)


func _cleanup_compute_blit_rt() -> void:
	if _rd == null:
		return
	for rid in [_src_buf_rid, _dst_tex_rid, _pipeline_rid, _shader_rid]:
		if rid.is_valid():
			_rd.free_rid(rid)
	_src_buf_rid = RID()
	_dst_tex_rid = RID()
	_pipeline_rid = RID()
	_shader_rid = RID()


func _cpu_convert_to_image(output_floats: PackedFloat32Array) -> Image:
	var hw := OUT_WIDTH * OUT_HEIGHT
	var rgba := PackedByteArray()
	rgba.resize(hw * 4)
	for p in range(hw):
		var r := output_floats[p * OUT_CHANNELS] if OUTPUT_LAYOUT == "nhwc" else output_floats[p]
		var g := output_floats[p * OUT_CHANNELS + 1] if (OUTPUT_LAYOUT == "nhwc" and OUT_CHANNELS >= 2) else (output_floats[hw + p] if OUT_CHANNELS >= 2 else r)
		var b := output_floats[p * OUT_CHANNELS + 2] if (OUTPUT_LAYOUT == "nhwc" and OUT_CHANNELS >= 3) else (output_floats[2 * hw + p] if OUT_CHANNELS >= 3 else r)
		var a := output_floats[p * OUT_CHANNELS + 3] if (OUTPUT_LAYOUT == "nhwc" and OUT_CHANNELS >= 4) else (output_floats[3 * hw + p] if OUT_CHANNELS >= 4 else 1.0)
		rgba[p * 4 + 0] = _to_byte(r)
		rgba[p * 4 + 1] = _to_byte(g)
		rgba[p * 4 + 2] = _to_byte(b)
		rgba[p * 4 + 3] = _to_byte(a) if OUT_CHANNELS >= 4 else 255
	return Image.create_from_data(OUT_WIDTH, OUT_HEIGHT, false, Image.FORMAT_RGBA8, rgba)


static func _to_byte(v: float) -> int:
	if OUTPUT_ADAPTER == "rgba_u8":
		return clampi(roundi(v), 0, 255)
	if OUTPUT_ADAPTER == "rgb01" or OUTPUT_ADAPTER == "rgba01":
		return clampi(roundi(v * 255.0), 0, 255)
	return clampi(roundi((clampf(v, -1.0, 1.0) * 0.5 + 0.5) * 255.0), 0, 255)
