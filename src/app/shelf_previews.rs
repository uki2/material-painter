//! Shelf thumbnails rendered by the real engine on a baked material ball, so
//! a smart material's swatch shows how its masks read edges, cavities, creases
//! and occlusion. Until the ball is baked the shelf shows the CPU spheres.
//!
//! All of it runs on a worker thread: scanned materials decode their images
//! and every picture is read back from the GPU, which would stall the UI for
//! hundreds of milliseconds a frame. Finished pictures are kept on disk, so
//! only the first start of a build renders them.

use super::{Shelf, add_smart_material};
use crate::bake::{self, BakeSettings, GpuBaker, Quality};
use crate::engine::{Engine, FillParams, GenKind, MatValues};
use crate::environment::{self, EnvBaker, EnvSource, Environment};
use crate::gpu::GpuMesh;
use crate::mesh::Primitive;
use crate::presets::{self, PreviewLayer};
use crate::undo::UndoStack;
use crate::viewport::{Background, OrbitCam, ViewRenderer, ViewSettings};
use eframe::{egui, egui_wgpu, wgpu};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

/// Texture resolution of the ball; thumbnails are small.
const RES: u32 = 512;
/// Rendered thumbnail size in pixels: sharp up to the largest shelf size,
/// and for the 2x hover preview at the default size.
const THUMB: u32 = 192;

#[derive(Clone, Copy)]
enum Item {
    Smart(usize),
    Material(usize),
    Generator(usize),
}

impl Item {
    fn all() -> impl Iterator<Item = Item> {
        (0..presets::SMART_MATERIALS.len())
            .map(Item::Smart)
            .chain((0..presets::MATERIALS.len()).map(Item::Material))
            .chain((0..GenKind::ALL.len()).map(Item::Generator))
    }

    /// The CPU-drawn sphere shown until the rendered picture is ready.
    fn sphere(self) -> egui::ColorImage {
        match self {
            Item::Smart(i) => {
                let layers: Vec<PreviewLayer> = presets::SMART_MATERIALS[i]
                    .layers
                    .iter()
                    .map(|l| PreviewLayer { fill: l.fill(), opacity: l.opacity, generator: l.generator() })
                    .collect();
                presets::render_preview(&layers)
            }
            Item::Material(i) => {
                presets::render_preview(&[PreviewLayer { fill: presets::MATERIALS[i].fill(), opacity: 1.0, generator: None }])
            }
            Item::Generator(i) => presets::render_generator_preview(GenKind::ALL[i]),
        }
    }

    /// The name of this item's cached picture. `build` identifies the program,
    /// which holds the presets and everything that draws them; scanned sets
    /// are files beside it, so their size and date count too.
    fn cache_name(self, build: u64) -> String {
        let mut h = DefaultHasher::new();
        build.hash(&mut h);
        THUMB.hash(&mut h);
        match self {
            Item::Smart(i) => {
                let smart = &presets::SMART_MATERIALS[i];
                ("smart", smart.name).hash(&mut h);
                for scan in smart.layers.iter().filter_map(|l| l.scan) {
                    let dir = environment::asset_dir("pbr").map(|d| d.join(scan.id));
                    for (_, file) in presets::Scan::FILES {
                        dir.as_ref().and_then(|d| stamp(&d.join(file))).hash(&mut h);
                    }
                }
            }
            Item::Material(i) => ("material", presets::MATERIALS[i].name).hash(&mut h),
            Item::Generator(i) => ("generator", GenKind::ALL[i].name()).hash(&mut h),
        }
        format!("{:016x}.png", h.finish())
    }
}

/// A file's size and modification time.
fn stamp(path: &Path) -> Option<(u64, std::time::SystemTime)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.len(), m.modified().ok()?))
}

/// Changes with every new build or update of the program.
fn build_stamp() -> Option<u64> {
    let mut h = DefaultHasher::new();
    env!("CARGO_PKG_VERSION").hash(&mut h);
    stamp(&std::env::current_exe().ok()?)?.hash(&mut h);
    Some(h.finish())
}

/// A thumbnail from its premultiplied pixels.
fn thumbnail(rgba: &[u8]) -> egui::ColorImage {
    egui::ColorImage::from_rgba_premultiplied([THUMB as usize; 2], rgba)
}

/// The cached picture at `path`, if it is there and whole.
fn load(path: &Path) -> Option<egui::ColorImage> {
    let img = image::open(path).ok()?.into_rgba8();
    (img.dimensions() == (THUMB, THUMB)).then(|| thumbnail(&img))
}

/// Keeps a rendered picture; without it the next start just renders again.
fn store(path: &Path, rgba: &[u8]) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = image::save_buffer(path, rgba, THUMB, THUMB, image::ExtendedColorType::Rgba8) {
        eprintln!("can't keep a shelf thumbnail: {e}");
    }
}

pub(super) struct ShelfPreviews {
    rx: mpsc::Receiver<(Item, egui::ColorImage)>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl ShelfPreviews {
    pub fn start(rs: &egui_wgpu::RenderState, ctx: &egui::Context) -> ShelfPreviews {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (rs, ctx, stopped) = (rs.clone(), ctx.clone(), stop.clone());
        let worker = std::thread::spawn(move || {
            let send = |item, image| {
                let _ = tx.send((item, image));
                ctx.request_repaint();
            };
            if let Err(e) = make_all(&rs, &ctx, &stopped, send) {
                eprintln!("shelf preview bake failed: {e}");
            }
        });
        ShelfPreviews { rx, stop, worker: Some(worker) }
    }

    /// Puts the pictures that arrived on the shelf. Returns false once the
    /// worker is done and this can be dropped.
    pub fn pump(&mut self, shelf: &mut Shelf) -> bool {
        loop {
            let (item, image) = match self.rx.try_recv() {
                Ok(next) => next,
                Err(mpsc::TryRecvError::Empty) => return true,
                Err(mpsc::TryRecvError::Disconnected) => return false,
            };
            let handle = match item {
                Item::Smart(i) => &mut shelf.smart[i],
                Item::Material(i) => &mut shelf.materials[i],
                Item::Generator(i) => &mut shelf.generators[i],
            };
            handle.set(image, egui::TextureOptions::LINEAR);
        }
    }
}

impl Drop for ShelfPreviews {
    /// Closing the program waits for the picture in progress, so the worker
    /// is never cut off in the middle of GPU or file work.
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The worker: cached pictures first, then spheres for the rest, then the
/// ball bake and the rendering of whatever was missing.
fn make_all(
    rs: &egui_wgpu::RenderState,
    ctx: &egui::Context,
    stop: &AtomicBool,
    send: impl Fn(Item, egui::ColorImage),
) -> Result<(), String> {
    let stopped = || stop.load(Ordering::Relaxed);
    let dir: Option<PathBuf> = crate::crash::data_dir().map(|d| d.join("shelf_thumbs"));
    let build = build_stamp();
    let mut current = std::collections::HashSet::new();
    let mut missing = Vec::new();
    for item in Item::all() {
        let path = dir.as_ref().zip(build).map(|(d, build)| d.join(item.cache_name(build)));
        current.extend(path.clone());
        match path.as_deref().and_then(load) {
            Some(image) => send(item, image),
            None => missing.push((item, path)),
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    // Pictures of older builds or assets are never read again.
    for old in dir.iter().filter_map(|d| std::fs::read_dir(d).ok()).flatten().flatten() {
        if !current.contains(&old.path()) {
            let _ = std::fs::remove_file(old.path());
        }
    }
    for (item, _) in &missing {
        if stopped() {
            return Ok(());
        }
        send(*item, item.sphere());
    }

    let (device, queue) = (&rs.device, &rs.queue);
    let mesh = Primitive::MaterialBall.build();
    let gpu_mesh = GpuMesh::new(device, &mesh);
    let settings = BakeSettings { quality: Quality::Draft, ..Default::default() };
    let scene = bake::prepare(&mesh, &settings, 0)?;
    let baker = GpuBaker::new(device);
    let mut run = baker.start(device, queue, &gpu_mesh, &scene, &settings, RES)?;
    let maps = loop {
        if stopped() {
            return Ok(());
        }
        if let Some(maps) = baker.pump(&mut run, device, queue, ctx)? {
            break maps;
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    };
    let mut engine = Engine::new(rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), RES);
    engine.set_maps(maps, run.report.clone());
    let mut views = ViewRenderer::new(rs);
    // Fixed studio lighting, so thumbnails don't change with the viewport HDRI.
    let studio = environment::decode(&EnvSource::Builtin(0)).expect("the procedural studio always decodes");
    let env = EnvBaker::new(device).upload(rs, &studio);
    for (item, path) in missing {
        if stopped() {
            break;
        }
        let rgba = render(rs, &mut engine, &env, &mut views, &gpu_mesh, item);
        if let Some(path) = path {
            store(&path, &rgba);
        }
        send(item, thumbnail(&rgba));
    }
    Ok(())
}

fn render(
    rs: &egui_wgpu::RenderState,
    engine: &mut Engine,
    env: &Environment,
    views: &mut ViewRenderer,
    mesh: &GpuMesh,
    item: Item,
) -> Vec<u8> {
    let mut undo = UndoStack::default();
    while !engine.layers.is_empty() {
        engine.delete_layer(0, &mut undo);
    }
    match item {
        Item::Smart(i) => {
            add_smart_material(engine, &mut undo, &presets::SMART_MATERIALS[i], 0, None);
        }
        Item::Material(i) => {
            let m = &presets::MATERIALS[i];
            engine.add_fill_layer(0, None, m.name.to_string(), m.fill(), &mut undo);
        }
        Item::Generator(i) => {
            // The mask in white over black, like the generator's own preview.
            let flat = |c: f32| FillParams {
                mat: MatValues { color: [c; 3], rough: 0.6, ..MatValues::default() },
                ..Default::default()
            };
            engine.add_fill_layer(0, None, "Black".into(), flat(0.06), &mut undo);
            let top = engine.add_fill_layer(1, None, "Mask".into(), flat(0.92), &mut undo);
            engine.add_mask(top, true, Some(GenKind::ALL[i].default_generator()), &mut undo);
        }
    }
    engine.composite();
    let cam = OrbitCam { yaw: 0.5, pitch: 0.32, dist: 4.05, target: glam::Vec3::new(0.0, -0.2, 0.0), ..OrbitCam::default() };
    let mut settings = ViewSettings { show_wire: false, background: Background::Transparent, ..ViewSettings::default() };
    settings.post.vignette = 0.0;
    settings.post.bloom = 0.0;
    views.render_3d(rs, [THUMB, THUMB], &[engine], env, mesh, &cam, &settings, None);
    // MSAA resolve averages edge samples with the transparent clear, so the
    // silhouette comes out premultiplied.
    crate::gpu::read_texture(&rs.device, &rs.queue, views.view3d.image())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_thumbnails_come_back_exactly() {
        let dir = std::env::temp_dir().join("MaterialPainterTest").join("thumb_cache_test");
        let path = dir.join(Item::Material(0).cache_name(1));
        let _ = std::fs::remove_file(&path);
        assert!(load(&path).is_none(), "nothing cached yet");
        // Premultiplied pixels, the soft edge included.
        let rgba: Vec<u8> = (0..THUMB * THUMB).flat_map(|i| [(i % 100) as u8, 0, 7, 128]).collect();
        store(&path, &rgba);
        assert_eq!(load(&path), Some(thumbnail(&rgba)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn each_item_and_build_has_its_own_picture() {
        let names: std::collections::HashSet<String> = Item::all().flat_map(|i| [i.cache_name(1), i.cache_name(2)]).collect();
        assert_eq!(names.len(), 2 * Item::all().count());
    }
}
