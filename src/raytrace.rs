//! Progressive path-traced preview of the 3D view. Accumulates samples (as
//! many per frame as the GPU fits in [`FRAME_BUDGET_MS`]) and restarts whenever the camera, viewport, lighting
//! or the composited material changes. Exposure and post-processing apply
//! after accumulation, so changing them never restarts it. With denoising on,
//! the picture shown is the latest denoised one (`denoise.rs`): a view that
//! just changed gets a small, quick one, and the full size one follows once it
//! holds still.

use crate::bvh::Bvh;
use crate::denoise::{self, Denoiser, Job, State};
use crate::engine::Engine;
use crate::environment::{Environment, RADIANCE_MIPS, env_sampler};
use crate::gpu::{self, Tex};
use crate::mesh::Mesh;
use crate::post::{HDR_FORMAT, PostFx, PostSettings};
use crate::viewport::{OrbitCam, ViewMode, ViewSettings};
use eframe::{egui, egui_wgpu, wgpu};
use glam::Vec3;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RtUniform {
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    frame: [f32; 4],
    light: [f32; 4],
    params: [f32; 4],
    env: [f32; 4],
    bg: [f32; 4],
    sun: [f32; 4],
    sun_c: [f32; 4],
    batch: [f32; 4],
}

pub struct RtSettings {
    pub enabled: bool,
    pub max_samples: u32,
    pub bounces: u32,
    pub ground: bool,
    pub denoise: bool,
}

impl Default for RtSettings {
    fn default() -> Self {
        Self { enabled: false, max_samples: 512, bounces: 4, ground: true, denoise: true }
    }
}

/// Samples after which a denoised picture stops getting visibly better.
pub const DENOISED_SAMPLES: u32 = 128;

/// GPU time a frame's samples may take, leaving the rest of the frame to the UI.
const FRAME_BUDGET_MS: f32 = 10.0;
const MAX_PER_FRAME: u32 = 32;
/// Seconds ray tracing is off before its memory is freed: toggling it to compare
/// with the raster view shouldn't load the denoiser again each time.
const KEEP_OFF_S: f64 = 5.0;

/// Pixels and GPU time of the small picture of a changing view, chosen so the
/// denoiser turns it around in a few frames.
const MOTION_PIXELS: f32 = 400_000.0;
/// The same when the denoiser runs on the CPU.
const MOTION_PIXELS_CPU: f32 = 150_000.0;
const MOTION_BUDGET_MS: f32 = 12.0;
const MAX_MOTION_SAMPLES: u32 = 8;
/// Samples before the first full size denoise. Earlier ones would look worse
/// than the small picture already shown, and hold up the next view's.
const FIRST_DENOISE: u32 = 16;
/// On the CPU a full size denoise takes about a second: only start it on a
/// view that has clearly come to rest.
const FIRST_DENOISE_CPU: u32 = 64;

/// Measures the trace pass on the GPU, one measurement in flight at a time.
struct Timer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    /// Milliseconds per sample and megapixel, while a measurement is being
    /// read back.
    pending: Option<Receiver<Option<f32>>>,
}

impl Timer {
    fn new(device: &wgpu::Device) -> Option<Timer> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some("rt timer"), size: 16, usage, mapped_at_creation: false });
        Some(Timer {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("rt timer"), ty: wgpu::QueryType::Timestamp, count: 2 }),
            resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            pending: None,
        })
    }

    /// The last measurement, once it has been read back.
    fn take(&mut self) -> Option<f32> {
        let result = self.pending.as_ref()?.try_recv().ok()?;
        self.pending = None;
        result
    }

    /// Reads the pass's timestamps back after `queue.submit`.
    fn read_back(&mut self, period: f32, samples: u32, pixels: u32) {
        let (tx, rx) = channel();
        self.pending = Some(rx);
        let read = self.read.clone();
        self.read.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let ms = result.ok().and_then(|_| {
                let data = read.slice(..).get_mapped_range().ok()?;
                let t: [u64; 2] = bytemuck::pod_read_unaligned(&data);
                drop(data);
                read.unmap();
                Some(t[1].saturating_sub(t[0]) as f32 * period * 1e-6 / samples as f32 / (pixels as f32 * 1e-6))
            });
            let _ = tx.send(ms);
        });
    }
}

struct Scene {
    nodes: wgpu::Buffer,
    tri_pos: wgpu::Buffer,
    tri_nrm: wgpu::Buffer,
    tri_uv: wgpu::Buffer,
    tri_tan: wgpu::Buffer,
    ground_y: f32,
}

/// Largest size the texture sets are copied at for path tracing several.
const MAX_SET_COPY: u32 = 2048;

/// The formats of the textures the path tracer reads per set: final color
/// (sRGB-encoded), roughness, metallic, height, the baked normal map,
/// emission (sRGB-encoded), the painted normal and specular level.
const SET_FORMATS: [wgpu::TextureFormat; 8] = [
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::R8Unorm,
    wgpu::TextureFormat::R8Unorm,
    wgpu::TextureFormat::R16Float,
    crate::bake::MAP_FORMATS[3],
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::Rgba8Unorm,
    wgpu::TextureFormat::R8Unorm,
];

/// A set's textures in [`SET_FORMATS`] order.
fn set_sources(e: &Engine) -> [&crate::gpu::Tex; 8] {
    use crate::engine::{FINAL_EMISSION, FINAL_NORMAL, FINAL_SPECULAR};
    [
        e.final_tex(0),
        e.final_tex(1),
        e.final_tex(2),
        e.final_tex(3),
        e.map_tex(3),
        e.final_tex(FINAL_EMISSION),
        e.final_tex(FINAL_NORMAL),
        e.final_tex(FINAL_SPECULAR),
    ]
}

/// Several texture sets' textures, one array layer per set, at one size.
struct SetCopies {
    res: u32,
    textures: Vec<wgpu::Texture>,
    /// What each layer was copied from: (composite generation, maps version).
    copied: Vec<Option<(u64, u64)>>,
}

/// What samples are traced into, at one size.
struct Target {
    accum: wgpu::Buffer,
    /// Scene-linear average of the samples so far.
    out: Tex,
    size: [u32; 2],
    /// Sums of the albedo and normal guides; absent while denoising is off (it
    /// takes memory).
    aux: Option<wgpu::Buffer>,
}

/// The latest denoised picture, scene-linear.
struct Denoised {
    tex: Tex,
    /// The view it shows, which may be an earlier one while the view changes.
    view: u64,
    samples: u32,
    motion: bool,
}

pub struct RayTracer {
    post: PostFx,
    env_sampler: wgpu::Sampler,
    /// Post settings the display image was last made with; `None` when its
    /// source has changed since.
    shown_post: Option<(PostSettings, f32, bool)>,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    scene: Option<Scene>,
    /// At the size of the view.
    target: Option<Target>,
    /// The smaller one for views that just changed (denoising only).
    motion: Option<Target>,
    denoised: Option<Denoised>,
    /// The post-processed image shown in the viewport. It keeps the last
    /// picture until there is a new one, whatever size that has.
    display: Option<Tex>,
    /// Whether `display` holds a picture that may still be shown.
    has_picture: bool,
    copies: Option<SetCopies>,
    pub egui_id: Option<egui::TextureId>,
    /// Samples accumulated for the current view.
    pub samples: u32,
    /// Everything that invalidates the accumulation, as raw bits.
    key: Vec<u32>,
    /// Counts the changes of `key`.
    view: u64,
    /// Denoised pictures of views before this one are dropped.
    oldest_view: u64,
    timer: Option<Timer>,
    /// The last measured milliseconds per sample and megapixel.
    cost: Option<f32>,
    per_frame: u32,
    /// Where Open Image Denoise is looked for.
    pub(crate) denoise_dir: Option<PathBuf>,
    /// The OIDN devices to try, best first.
    pub(crate) denoise_devices: &'static [i32],
    denoiser: Option<Denoiser>,
    /// The buffers the next jobs read back into: full size and motion.
    staging: [Option<wgpu::Buffer>; 2],
    /// The view of the job in flight.
    job: Option<u64>,
    /// When ray tracing was switched off, while its memory is still held.
    off_since: Option<f64>,
    /// The device of the freed denoiser: asking for its name must not load it again.
    released: Option<String>,
}

fn tex(t: &Tex) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(&t.view)
}

fn storage(device: &wgpu::Device, label: &str, data: &[[f32; 4]]) -> wgpu::Buffer {
    let fallback = [[0.0f32; 4]];
    let data = if data.is_empty() { &fallback[..] } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

impl RayTracer {
    pub fn new(rs: &egui_wgpu::RenderState) -> RayTracer {
        let device = &rs.device;
        let module = gpu::shader(device, "path trace", include_str!("shaders/pathtrace.wgsl"));
        let buffer = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture_of = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension, multisampled: false },
            count: None,
        };
        let texture = |binding| texture_of(binding, wgpu::TextureViewDimension::D2Array);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("path trace"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                buffer(1, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                buffer(3, true),
                buffer(4, true),
                buffer(5, true),
                buffer(6, true),
                buffer(7, true),
                texture(8),
                texture(9),
                texture(10),
                texture(11),
                texture(12),
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_of(14, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                buffer(16, true),
                texture(17),
                texture(18),
                texture(19),
                buffer(20, false),
            ],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("path trace"),
            layout: Some(&gpu::layout(device, &bgl)),
            module: &module,
            entry_point: Some("cs_trace"),
            compilation_options: Default::default(),
            cache: None,
        });
        RayTracer {
            post: PostFx::new(rs, wgpu::TextureFormat::Rgba8UnormSrgb),
            env_sampler: env_sampler(device),
            shown_post: None,
            pipeline,
            bgl,
            sampler: gpu::linear_sampler(device, wgpu::AddressMode::ClampToEdge),
            scene: None,
            target: None,
            motion: None,
            denoised: None,
            display: None,
            has_picture: false,
            copies: None,
            egui_id: None,
            samples: 0,
            key: Vec::new(),
            view: 0,
            oldest_view: 0,
            timer: Timer::new(device),
            cost: None,
            per_frame: 1,
            denoise_dir: denoise::find_dir(),
            denoise_devices: &[denoise::DEVICE_CUDA, denoise::DEVICE_CPU],
            denoiser: None,
            staging: [None, None],
            job: None,
            off_since: None,
            released: None,
        }
    }

    /// The denoiser, loading it the first time it is asked for.
    fn denoiser(&mut self, ctx: &egui::Context) -> &mut Denoiser {
        let (dir, devices) = (&self.denoise_dir, self.denoise_devices);
        self.denoiser.get_or_insert_with(|| Denoiser::start(dir.clone(), devices, ctx.clone()))
    }

    /// The denoiser's description, or why denoising can't be used.
    pub fn denoise_status(&mut self, ctx: &egui::Context) -> Result<String, String> {
        if let (None, Some(name)) = (&self.denoiser, &self.released) {
            return Ok(name.clone());
        }
        match &self.denoiser(ctx).state {
            State::Loading => Ok("Loading Open Image Denoise".into()),
            State::Ready(name) => Ok(name.clone()),
            State::Unavailable(why) => Err(why.clone()),
        }
    }

    /// Whether the picture is denoised (also while the denoiser still loads).
    fn denoising(&self) -> bool {
        self.target.as_ref().is_some_and(|t| t.aux.is_some())
    }

    /// The samples this view stops at.
    pub fn target_samples(&self, settings: &RtSettings) -> u32 {
        if self.denoising() { settings.max_samples.min(DENOISED_SAMPLES) } else { settings.max_samples }
    }

    /// The picture to show; `None` until there is a first one.
    pub fn picture(&self) -> Option<egui::TextureId> {
        self.egui_id.filter(|_| self.has_picture)
    }

    /// The samples in what is on screen, for the view's label.
    pub fn shown_samples(&self) -> u32 {
        match &self.denoised {
            Some(d) if d.view == self.view => self.samples.max(d.samples),
            Some(d) => d.samples,
            None => self.samples,
        }
    }

    /// Forgets the picture, for when it no longer shows the scene: the view
    /// was painted on or drawn another way since.
    pub fn hide(&mut self) {
        self.has_picture = false;
        self.denoised = None;
        self.oldest_view = self.view + 1;
        self.key.clear();
        self.samples = 0;
    }

    /// Frees what is sized to the view and the denoiser's device once ray tracing
    /// has been off for a moment, or at once while `baking` needs the memory. Call
    /// every frame. The mesh stays uploaded.
    pub fn release_when_off(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState, enabled: bool, baking: bool) {
        let device_held = self.denoiser.as_ref().is_some_and(|d| !matches!(d.state, State::Unavailable(_)));
        if enabled || (self.target.is_none() && !device_held) {
            self.off_since = None;
            return;
        }
        let now = ctx.input(|i| i.time);
        let left = KEEP_OFF_S - (now - *self.off_since.get_or_insert(now));
        if left > 0.0 && !baking {
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(left));
            return;
        }
        // Nothing renders while it's off, so the worker's news is taken in here.
        self.receive(rs);
        (self.target, self.motion, self.denoised, self.staging, self.copies) = (None, None, None, [None, None], None);
        self.post.release();
        if let Some(id) = self.egui_id.take() {
            rs.renderer.write().free_texture(&id);
        }
        self.display = None;
        self.hide();
        match self.denoiser.as_ref().map(|d| &d.state) {
            // A job in flight finishes on the worker, which then ends.
            Some(State::Ready(name)) => {
                self.released = Some(name.clone());
                (self.denoiser, self.job) = (None, None);
            }
            Some(State::Unavailable(_)) => self.denoiser.as_mut().expect("matched").retire(),
            // Its name is needed first: come back for it.
            Some(State::Loading) => ctx.request_repaint_after(std::time::Duration::from_millis(500)),
            None => {}
        }
        let _ = rs.device.poll(wgpu::PollType::Poll);
    }

    /// Uploads a finished denoise job. While the view changes it is a picture
    /// of one a few frames back, which still beats none.
    fn receive(&mut self, rs: &egui_wgpu::RenderState) {
        let Some(done) = self.denoiser.as_mut().and_then(Denoiser::poll) else { return };
        self.job = None;
        self.staging[done.motion as usize] = Some(done.input);
        let Some(pixels) = done.pixels else { return };
        if !self.denoising() || done.view < self.oldest_view || self.denoised.as_ref().is_some_and(|d| done.view < d.view) {
            return;
        }
        let [w, h] = done.size;
        let tex = self.denoised.take().map(|d| d.tex).filter(|t| [t.width, t.height] == done.size).unwrap_or_else(|| {
            Tex::new(&rs.device, "rt denoised", w, h, HDR_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST)
        });
        rs.queue.write_texture(
            tex.texture.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * denoise::OUTPUT_BYTES as u32), rows_per_image: None },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.denoised = Some(Denoised { tex, view: done.view, samples: done.samples, motion: done.motion });
        self.shown_post = None;
    }

    /// Reads the sums back for the denoiser, without waiting for them.
    fn start_job(&mut self, rs: &egui_wgpu::RenderState, motion: bool, samples: u32) {
        let target = if motion { &self.motion } else { &self.target };
        let (Some(target), Some(denoiser)) = (target, &self.denoiser) else { return };
        let Some(aux) = &target.aux else { return };
        let pixels = target.size[0] as u64 * target.size[1] as u64;
        let bytes = pixels * denoise::INPUT_BYTES;
        let input = self.staging[motion as usize].take().filter(|b| b.size() == bytes).unwrap_or_else(|| {
            rs.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rt denoise readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mut encoder = rs.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&target.accum, 0, &input, 0, pixels * 16);
        encoder.copy_buffer_to_buffer(aux, 0, &input, pixels * 16, pixels * 32);
        rs.queue.submit([encoder.finish()]);
        self.job = Some(self.view);
        let jobs = denoiser.sender();
        let mut job = Job { input: input.clone(), mapped: false, size: target.size, samples, view: self.view, motion };
        input.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            job.mapped = result.is_ok();
            let _ = jobs.send(job);
        });
    }

    /// Uploads the paintable mesh with its BVH (built once per mesh load).
    pub fn set_mesh(&mut self, device: &wgpu::Device, mesh: &Mesh, bvh: &Bvh) {
        let mut tri_pos = Vec::with_capacity(bvh.order.len() * 3);
        let mut tri_nrm = Vec::with_capacity(bvh.order.len() * 3);
        let mut tri_uv = Vec::with_capacity(bvh.order.len() * 3);
        let mut tri_tan = Vec::with_capacity(bvh.order.len() * 3);
        for &t in &bvh.order {
            let set = mesh.set_of(t) as f32;
            for k in 0..3 {
                let v = &mesh.vertices[mesh.indices[t as usize * 3 + k] as usize];
                tri_pos.push([v.pos[0], v.pos[1], v.pos[2], 0.0]);
                tri_nrm.push([v.normal[0], v.normal[1], v.normal[2], 0.0]);
                tri_uv.push([v.uv[0], v.uv[1], set, 0.0]);
                tri_tan.push(v.tangent);
            }
        }
        let mut nodes = Vec::with_capacity(bvh.nodes.len() * 2);
        for n in &bvh.nodes {
            nodes.push([n.min.x, n.min.y, n.min.z, f32::from_bits(n.first)]);
            nodes.push([n.max.x, n.max.y, n.max.z, f32::from_bits(n.count)]);
        }
        self.scene = Some(Scene {
            nodes: storage(device, "rt nodes", &nodes),
            tri_pos: storage(device, "rt positions", &tri_pos),
            tri_nrm: storage(device, "rt normals", &tri_nrm),
            tri_uv: storage(device, "rt uvs", &tri_uv),
            tri_tan: storage(device, "rt tangents", &tri_tan),
            ground_y: mesh.bounds_min.y - 1e-3,
        });
        self.hide();
        self.copies = None;
    }

    /// Copies the sets that changed into one array layer each (path
    /// tracing several sets); the copies are freed when one set remains.
    fn update_copies(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, engines: &[&Engine]) {
        if engines.len() < 2 {
            self.copies = None;
            return;
        }
        let res = engines.iter().map(|e| e.res).max().unwrap_or(1).min(MAX_SET_COPY);
        let layers = engines.len() as u32;
        if self.copies.as_ref().is_none_or(|c| c.res != res || c.copied.len() != engines.len()) {
            let textures = SET_FORMATS
                .iter()
                .map(|&format| {
                    device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("path trace sets"),
                        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: layers },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: if format == wgpu::TextureFormat::Rgba8Unorm { &[wgpu::TextureFormat::Rgba8UnormSrgb] } else { &[] },
                    })
                })
                .collect();
            self.copies = Some(SetCopies { res, textures, copied: vec![None; engines.len()] });
        }
        let copies = self.copies.as_mut().expect("made above");
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut any = false;
        for (k, e) in engines.iter().enumerate() {
            let stamp = (e.generation, e.maps_version);
            if copies.copied[k] == Some(stamp) {
                continue;
            }
            copies.copied[k] = Some(stamp);
            any = true;
            let sources = set_sources(e);
            for ((src, dst), &format) in sources.iter().zip(&copies.textures).zip(&SET_FORMATS) {
                let view = dst.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: k as u32,
                    array_layer_count: Some(1),
                    ..Default::default()
                });
                e.resample_to_view(&mut encoder, src, &view, format);
            }
        }
        if any {
            queue.submit([encoder.finish()]);
        }
    }

    fn new_target(device: &wgpu::Device, size: [u32; 2], denoise: bool) -> Target {
        let buffer = |label, bytes_per_pixel| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size[0] as u64 * size[1] as u64 * bytes_per_pixel,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        Target {
            accum: buffer("rt accumulation", 16),
            aux: denoise.then(|| buffer("rt guides", 32)),
            out: Tex::new(device, "rt output", size[0], size[1], HDR_FORMAT, usage),
            size,
        }
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, size: [u32; 2], denoise: bool) {
        if !self.target.as_ref().is_some_and(|t| t.size == size && t.aux.is_some() == denoise) {
            self.target = Some(Self::new_target(device, size, denoise));
            self.key.clear();
            self.shown_post = None;
        }
        if !denoise {
            (self.motion, self.denoised, self.staging) = (None, None, [None, None]);
            return;
        }
        let pixels = if self.denoiser.as_ref().is_some_and(|d| d.on_cpu) { MOTION_PIXELS_CPU } else { MOTION_PIXELS };
        let scale = (pixels / (size[0] as f32 * size[1] as f32)).sqrt().min(1.0);
        let small = size.map(|s| ((s as f32 * scale).round() as u32).max(16));
        if self.motion.as_ref().is_none_or(|t| t.size != small) {
            self.motion = Some(Self::new_target(device, small, true));
        }
    }

    /// All samples are in (and denoised, when denoising).
    pub fn converged(&self, settings: &RtSettings) -> bool {
        let denoised = !self.denoising() || self.denoised.as_ref().is_some_and(|d| !d.motion && d.view == self.view && d.samples == self.samples);
        self.samples >= self.target_samples(settings) && denoised
    }

    /// Adds samples unless converged. Returns true while the picture is still changing.
    pub fn render(
        &mut self,
        ctx: &egui::Context,
        rs: &egui_wgpu::RenderState,
        size: [u32; 2],
        engines: &[&Engine],
        env: &Environment,
        cam: &OrbitCam,
        view: &ViewSettings,
        settings: &RtSettings,
    ) -> bool {
        let size = [size[0].clamp(16, 8192), size[1].clamp(16, 8192)];
        let denoise = settings.denoise && !matches!(self.denoiser(ctx).state, State::Unavailable(_));
        // The readback has to fit in one buffer.
        let denoise = denoise && size[0] as u64 * size[1] as u64 * denoise::INPUT_BYTES <= rs.device.limits().max_buffer_size;
        self.ensure_targets(&rs.device, size, denoise);
        self.receive(rs);
        let Some(&engine) = engines.first() else { return false };
        let Some(ground_y) = self.scene.as_ref().map(|s| s.ground_y) else { return false };

        let vp = cam.view_proj(size[0] as f32 / size[1] as f32);
        let eye: Vec3 = cam.eye();
        let use_baked = view.use_baked_normal && engines.iter().any(|e| e.has_bake);
        // Several sets are read from copies at one size (see `update_copies`).
        let res = if engines.len() > 1 { engines.iter().map(|e| e.res).max().unwrap_or(1).min(MAX_SET_COPY) } else { engine.res } as f32;
        let key: Vec<u32> = vp
            .to_cols_array()
            .iter()
            .chain(&[
                view.env_rotation,
                view.env_intensity,
                view.background as u32 as f32,
                view.bg_blur,
                view.bg_intensity,
                view.bg_color[0],
                view.bg_color[1],
                view.bg_color[2],
                view.height_strength,
                if view.key.on { 1.0 } else { 0.0 },
                view.key.azimuth,
                view.key.elevation,
                view.key.intensity,
                view.key.color[0],
                view.key.color[1],
                view.key.color[2],
                if use_baked { 1.0 } else { 0.0 },
                settings.bounces as f32,
                if settings.ground { 1.0 } else { 0.0 },
                size[0] as f32,
                size[1] as f32,
            ])
            .map(|f| f.to_bits())
            .chain(engines.iter().flat_map(|e| [e.generation as u32, (e.generation >> 32) as u32, e.maps_version as u32]))
            .chain([env.id as u32, (env.id >> 32) as u32])
            .collect();
        let moved = key != self.key;
        if moved {
            self.key = key;
            self.samples = 0;
            self.view += 1;
        }
        let measured = self.timer.as_mut().and_then(Timer::take).map(|ms| ms.max(1e-3));
        self.cost = measured.or(self.cost);
        // Samples of a picture of `size` that fit in `budget` milliseconds.
        let cost = self.cost;
        let fits = |budget: f32, size: [u32; 2]| cost.map(|ms| (budget / (ms * size[0] as f32 * size[1] as f32 * 1e-6)) as u32);
        if let Some(n) = measured.and(fits(FRAME_BUDGET_MS, size)) {
            self.per_frame = n.clamp(1, MAX_PER_FRAME).min(self.per_frame * 2);
        }

        let ready = denoise && self.denoiser.as_ref().is_some_and(|d| matches!(d.state, State::Ready(_)));
        // Whether this view has a picture, or one on the way.
        let covered = self.job == Some(self.view) || self.denoised.as_ref().is_some_and(|d| d.view == self.view);
        let scene = Inputs { engines, env, view, settings, inv_view_proj: vp.inverse(), eye, ground_y, use_baked, res };
        if ready && !covered && self.job.is_none() {
            // A small picture first, so a changing view never waits for one.
            let small = self.motion.as_ref().expect("made with the target").size;
            let count = fits(MOTION_BUDGET_MS, small).unwrap_or(2).clamp(1, MAX_MOTION_SAMPLES).min(self.target_samples(settings));
            self.trace(rs, &scene, true, 0, count);
            self.start_job(rs, true, count);
        } else if !(ready && !covered && moved) {
            // While the view changes and the denoiser is busy, full size
            // samples would only be thrown away.
            let left = self.target_samples(settings).saturating_sub(self.samples);
            // One sample for a new view, then twice as many each frame up to
            // what fits: a moving camera never waits on a long batch.
            let count = left.min(self.per_frame).min(self.samples.max(1));
            if count > 0 {
                self.trace(rs, &scene, false, self.samples, count);
                self.samples += count;
                if !denoise {
                    self.shown_post = None;
                }
            }
        }

        // The full size picture is denoised once it has enough samples, then
        // each time they double, and when it is finished. One job at a time.
        if ready && covered && !moved && self.job.is_none() && self.samples > 0 {
            let done = self.denoised.as_ref().filter(|d| !d.motion && d.view == self.view).map(|d| d.samples);
            let finished = self.samples >= self.target_samples(settings);
            let first = if self.denoiser.as_ref().is_some_and(|d| d.on_cpu) { FIRST_DENOISE_CPU } else { FIRST_DENOISE };
            let due = match done {
                None => self.samples >= first || finished,
                Some(n) => self.samples >= n * 2 || (self.samples > n && finished),
            };
            if due {
                self.start_job(rs, false, self.samples);
            }
        }
        self.update_display(rs, (view.post, view.exposure, view.mode != ViewMode::Material));
        // Keeps frames coming until the denoised picture has arrived.
        !self.converged(settings)
    }

    /// Remakes the displayed image when its source or grading changed.
    fn update_display(&mut self, rs: &egui_wgpu::RenderState, post: (PostSettings, f32, bool)) {
        if self.shown_post == Some(post) {
            return;
        }
        let source = if self.denoising() {
            self.denoised.as_ref().map(|d| &d.tex)
        } else {
            self.target.as_ref().filter(|_| self.samples > 0).map(|t| &t.out)
        };
        let Some(source) = source else { return };
        let device = &rs.device;
        let size = [source.width, source.height];
        if self.display.as_ref().is_none_or(|d| [d.width, d.height] != size) {
            let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
            let display = Tex::new(device, "rt display", size[0], size[1], wgpu::TextureFormat::Rgba8UnormSrgb, usage);
            let mut renderer = rs.renderer.write();
            match self.egui_id {
                Some(id) => renderer.update_egui_texture_from_wgpu_texture(device, &display.view, wgpu::FilterMode::Linear, id),
                None => self.egui_id = Some(renderer.register_native_texture(device, &display.view, wgpu::FilterMode::Linear)),
            }
            self.display = Some(display);
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        let display = self.display.as_ref().expect("made above");
        self.post.record(rs, &mut encoder, source, &display.view, &post.0, post.1, post.2);
        rs.queue.submit([encoder.finish()]);
        self.shown_post = Some(post);
        self.has_picture = true;
    }

    /// Traces `count` samples into one of the targets, on top of the `first`
    /// ones already there.
    fn trace(&mut self, rs: &egui_wgpu::RenderState, inputs: &Inputs, motion: bool, first: u32, count: u32) {
        let &Inputs { engines, env, view, settings, inv_view_proj, eye, ground_y, use_baked, res } = inputs;
        let Some(&engine) = engines.first() else { return };
        let target = if motion { &self.motion } else { &self.target };
        let Some(size) = target.as_ref().map(|t| t.size) else { return };
        let u = RtUniform {
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            cam_pos: eye.extend(1.0).to_array(),
            frame: [size[0] as f32, size[1] as f32, first as f32, settings.bounces as f32],
            light: [view.env_rotation, view.emission, ground_y, if settings.ground { 1.0 } else { 0.0 }],
            params: [if use_baked { 1.0 } else { 0.0 }, view.height_strength, 1.0 / res, res],
            env: [view.env_intensity, (RADIANCE_MIPS - 1) as f32, view.bg_blur, view.background as u32 as f32],
            bg: [view.bg_color[0], view.bg_color[1], view.bg_color[2], view.bg_intensity],
            sun: view.key.direction(view.env_rotation).extend(view.key.intensity).to_array(),
            sun_c: [view.key.color[0], view.key.color[1], view.key.color[2], if view.key.on { 1.0 } else { 0.0 }],
            batch: [count as f32, if self.denoising() { 1.0 } else { 0.0 }, 0.0, 0.0],
        };
        self.update_copies(&rs.device, &rs.queue, engines);
        let Some(scene) = &self.scene else { return };
        let device = &rs.device;
        let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt uniform"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let target = if motion { &self.motion } else { &self.target };
        let Some(target) = target else { return };
        // One set: its own textures, seen as one-layer arrays. Several: the copies.
        let array_view = |t: &wgpu::Texture, format: wgpu::TextureFormat| {
            t.create_view(&wgpu::TextureViewDescriptor {
                format: Some(format),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        };
        let textures: Vec<&wgpu::Texture> = match &self.copies {
            Some(c) => c.textures.iter().collect(),
            None => set_sources(engine).into_iter().map(|t| &t.texture).collect(),
        };
        // Color and emission hold sRGB-encoded values: read through sRGB views.
        let srgb = array_view(textures[0], wgpu::TextureFormat::Rgba8UnormSrgb);
        let emission = array_view(textures[5], wgpu::TextureFormat::Rgba8UnormSrgb);
        let set_views: Vec<wgpu::TextureView> = textures.iter().map(|t| array_view(t, t.format())).collect();
        // Without denoising the guides are never written: a stand-in will do.
        let stand_in;
        let aux = match &target.aux {
            Some(aux) => aux,
            None => {
                stand_in = storage(device, "rt no guides", &[]);
                &stand_in
            }
        };
        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: target.accum.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: tex(&target.out) },
            wgpu::BindGroupEntry { binding: 3, resource: scene.nodes.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: scene.tri_pos.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: scene.tri_nrm.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: scene.tri_uv.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: scene.tri_tan.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&srgb) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&set_views[1]) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&set_views[2]) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&set_views[3]) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&set_views[4]) },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&env.radiance) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&self.env_sampler) },
            wgpu::BindGroupEntry { binding: 16, resource: env.cdf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&emission) },
            wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(&set_views[6]) },
            wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&set_views[7]) },
            wgpu::BindGroupEntry { binding: 20, resource: aux.as_entire_binding() },
        ];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("path trace"),
            layout: &self.bgl,
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let timer = self.timer.as_ref().filter(|t| t.pending.is_none());
        {
            let timestamp_writes = timer.map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.queries,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        let timed = timer.is_some();
        if let Some(t) = timer {
            encoder.resolve_query_set(&t.queries, 0..2, &t.resolve, 0);
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.read, 0, 16);
        }
        rs.queue.submit([encoder.finish()]);
        if let Some(t) = self.timer.as_mut().filter(|_| timed) {
            t.read_back(rs.queue.get_timestamp_period(), count, size[0] * size[1]);
        }
    }
}

/// What a frame's samples are traced from.
#[derive(Clone, Copy)]
struct Inputs<'a> {
    engines: &'a [&'a Engine],
    env: &'a Environment,
    view: &'a ViewSettings,
    settings: &'a RtSettings,
    inv_view_proj: glam::Mat4,
    eye: Vec3,
    ground_y: f32,
    use_baked: bool,
    /// The texture sets' size.
    res: f32,
}

/// What the offscreen tests look at.
#[cfg(test)]
impl RayTracer {
    /// The image the viewport would show.
    pub(crate) fn test_display(&self) -> &Tex {
        self.display.as_ref().expect("rendered")
    }

    /// Traces one sample per frame, as it did before frames were timed.
    pub(crate) fn test_one_per_frame(&mut self) {
        self.timer = None;
    }

    /// Whether the targets and the denoiser are there.
    pub(crate) fn test_held(&self) -> (bool, bool) {
        (self.target.is_some(), self.denoiser.is_some())
    }

    /// A denoise job is in flight.
    pub(crate) fn test_job(&self) -> bool {
        self.job.is_some()
    }

    /// The samples in the denoised picture of this view.
    pub(crate) fn test_denoised(&self) -> Option<u32> {
        self.denoised.as_ref().filter(|d| d.view == self.view).map(|d| d.samples)
    }

    /// The denoised picture on screen: the view it shows, how many view
    /// changes behind that is, and its size.
    pub(crate) fn test_shown(&self) -> Option<(u64, u64, [u32; 2])> {
        self.denoised.as_ref().map(|d| (d.view, self.view - d.view, [d.tex.width, d.tex.height]))
    }
}
