//! Intel Open Image Denoise (the denoiser Blender uses) for the path-traced
//! preview. Loaded at run time from the `oidn` folder beside the program, so
//! the app builds and runs without it. All work happens on a worker thread.

use eframe::{egui, wgpu};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

#[cfg(windows)]
const LIBRARY: &str = "OpenImageDenoise.dll";
#[cfg(target_os = "macos")]
const LIBRARY: &str = "libOpenImageDenoise.2.dylib";
#[cfg(all(unix, not(target_os = "macos")))]
const LIBRARY: &str = "libOpenImageDenoise.so.2";

// Values from OIDN 2's `oidn.h`.
pub const DEVICE_CPU: c_int = 1;
pub const DEVICE_CUDA: c_int = 3;
const FORMAT_FLOAT3: c_int = 3;
const FORMAT_HALF3: c_int = 259;
/// The fast network came with 2.3; older libraries get the balanced one.
pub const QUALITY_FAST: c_int = 4;
pub const QUALITY_BALANCED: c_int = 5;
/// What a picture that stays on screen gets: it keeps fine detail.
pub const QUALITY_HIGH: c_int = 6;

/// Bytes per pixel the path tracer reads back: color, albedo and normal sums.
pub const INPUT_BYTES: u64 = 48;
/// Bytes per pixel of the result (RGBA16F).
pub const OUTPUT_BYTES: usize = 8;

type Handle = *mut c_void;

macro_rules! api {
    ($($name:ident: fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)* }
        impl Api {
            unsafe fn load(lib: &Library) -> Result<Api, String> {
                Ok(Api { $($name: *unsafe { lib.get(concat!(stringify!($name), "\0").as_bytes()) }.map_err(|e| e.to_string())?,)* })
            }
        }
    };
}

api! {
    oidnNewDevice: fn(c_int) -> Handle;
    oidnCommitDevice: fn(Handle);
    oidnReleaseDevice: fn(Handle);
    oidnGetDeviceInt: fn(Handle, *const c_char) -> c_int;
    oidnGetDeviceError: fn(Handle, *mut *const c_char) -> c_int;
    oidnNewBuffer: fn(Handle, usize) -> Handle;
    oidnWriteBuffer: fn(Handle, usize, usize, *const c_void);
    oidnReadBuffer: fn(Handle, usize, usize, *mut c_void);
    oidnReleaseBuffer: fn(Handle);
    oidnNewFilter: fn(Handle, *const c_char) -> Handle;
    oidnSetFilterImage: fn(Handle, *const c_char, Handle, c_int, usize, usize, usize, usize, usize);
    oidnSetFilterBool: fn(Handle, *const c_char, bool);
    oidnSetFilterInt: fn(Handle, *const c_char, c_int);
    oidnCommitFilter: fn(Handle);
    oidnExecuteFilter: fn(Handle);
    oidnReleaseFilter: fn(Handle);
}

/// The `oidn` folder beside the program or above it (like `assets`, so it is
/// found from target/debug too). Never the working directory: libraries are
/// only loaded from where the program is.
pub fn find_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().skip(1).flat_map(|d| [d.join("oidn"), d.join("Resources/oidn")]).find(|d| d.is_dir())
}

fn open(path: &Path) -> Result<Library, String> {
    // The folder's own libraries must satisfy each other's imports.
    #[cfg(windows)]
    let lib = {
        use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library as Windows};
        unsafe { Windows::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH) }.map(Library::from)
    };
    #[cfg(not(windows))]
    let lib = unsafe { Library::new(path) };
    lib.map_err(|e| format!("{}: {e}", path.display()))
}

/// The committed filter and its device buffers for one image size.
struct Filter {
    size: [usize; 2],
    quality: c_int,
    filter: Handle,
    /// Color, albedo, normal, output.
    buffers: [Handle; 4],
}

/// An OIDN device. Used by one thread at a time.
pub struct Oidn {
    api: Api,
    device: Handle,
    /// The last used first. Two, as the preview alternates between a small
    /// size in motion and the full one, and building a filter is slow.
    filters: Vec<Filter>,
    pub version: [c_int; 3],
    pub device_type: c_int,
}

impl Oidn {
    /// Loads the library in `dir` and creates the first device of `types` that works.
    pub fn load(dir: &Path, types: &[c_int]) -> Result<Oidn, String> {
        let path = dir.join(LIBRARY);
        if !path.is_file() {
            return Err(format!("{LIBRARY} is missing from the oidn folder."));
        }
        // The CPU device module is loaded by OIDN itself, which would not
        // look for its TBB here: have it in memory already.
        if cfg!(windows) {
            if let Ok(tbb) = open(&dir.join("tbb12.dll")) {
                std::mem::forget(tbb);
            }
        }
        let lib = open(&path)?;
        let api = unsafe { Api::load(&lib) }?;
        // Its device modules and threads outlive any one handle: never unload.
        std::mem::forget(lib);
        let mut error = String::from("no usable device");
        for &kind in types {
            let device = unsafe { (api.oidnNewDevice)(kind) };
            if !device.is_null() {
                unsafe { (api.oidnCommitDevice)(device) };
            }
            if let Err(e) = check(&api, device) {
                error = e;
                if !device.is_null() {
                    unsafe { (api.oidnReleaseDevice)(device) };
                }
                continue;
            }
            let get = |name: &CStr| unsafe { (api.oidnGetDeviceInt)(device, name.as_ptr()) };
            let version = [get(c"versionMajor"), get(c"versionMinor"), get(c"versionPatch")];
            if version[0] != 2 {
                unsafe { (api.oidnReleaseDevice)(device) };
                return Err(format!("Open Image Denoise {} is not supported (2.x is needed).", version[0]));
            }
            return Ok(Oidn { api, device, filters: Vec::new(), version, device_type: kind });
        }
        Err(error)
    }

    pub fn name(&self) -> String {
        let device = if self.device_type == DEVICE_CUDA { "CUDA" } else { "CPU" };
        let [a, b, c] = self.version;
        format!("Open Image Denoise {a}.{b}.{c} ({device})")
    }

    /// Frees the filters past the first `keep`.
    fn release_filters(&mut self, keep: usize) {
        for f in self.filters.split_off(keep.min(self.filters.len())) {
            unsafe {
                (self.api.oidnReleaseFilter)(f.filter);
                f.buffers.iter().for_each(|&b| (self.api.oidnReleaseBuffer)(b));
            }
        }
    }

    /// Puts the filter for this size and quality first, making it if needed
    /// (committing it loads the network, which is slow).
    fn prepare(&mut self, size: [usize; 2], quality: c_int) -> Result<(), String> {
        if let Some(i) = self.filters.iter().position(|f| f.size == size && f.quality == quality) {
            self.filters[..=i].rotate_right(1);
            return Ok(());
        }
        self.release_filters(1);
        let [w, h] = size;
        let api = &self.api;
        let filter = unsafe { (api.oidnNewFilter)(self.device, c"RT".as_ptr()) };
        let bytes = [w * h * 12, w * h * 12, w * h * 12, w * h * OUTPUT_BYTES];
        let buffers = bytes.map(|n| unsafe { (api.oidnNewBuffer)(self.device, n) });
        self.filters.insert(0, Filter { size, quality, filter, buffers });
        check(api, self.device)?;
        let images = [(c"color", FORMAT_FLOAT3, 12), (c"albedo", FORMAT_FLOAT3, 12), (c"normal", FORMAT_FLOAT3, 12), (c"output", FORMAT_HALF3, OUTPUT_BYTES)];
        for ((name, format, stride), buffer) in images.into_iter().zip(buffers) {
            unsafe { (api.oidnSetFilterImage)(filter, name.as_ptr(), buffer, format, w, h, 0, stride, stride * w) };
        }
        unsafe {
            (api.oidnSetFilterBool)(filter, c"hdr".as_ptr(), true);
            (api.oidnSetFilterInt)(filter, c"quality".as_ptr(), quality);
            (api.oidnCommitFilter)(filter);
        }
        check(api, self.device)
    }

    /// Denoises scene-linear `color` guided by `albedo` and `normal` (all
    /// three floats per pixel). Returns RGBA16F pixels.
    pub fn denoise(&mut self, size: [usize; 2], color: &[f32], albedo: &[f32], normal: &[f32], quality: c_int) -> Result<Vec<u8>, String> {
        let pixels = size[0] * size[1];
        assert!([color, albedo, normal].iter().all(|i| i.len() == pixels * 3), "image sizes match");
        if let Err(e) = self.prepare(size, quality) {
            self.release_filters(0);
            return Err(e);
        }
        let f = &self.filters[0];
        // The filter leaves alpha alone: it starts as 1.0 (0x3C00 as a half).
        let mut out = [0, 0, 0, 0, 0, 0, 0x00, 0x3c].repeat(pixels);
        unsafe {
            for (image, &buffer) in [color, albedo, normal].iter().zip(&f.buffers) {
                (self.api.oidnWriteBuffer)(buffer, 0, image.len() * 4, image.as_ptr().cast());
            }
            (self.api.oidnWriteBuffer)(f.buffers[3], 0, out.len(), out.as_ptr().cast());
            (self.api.oidnExecuteFilter)(f.filter);
            (self.api.oidnReadBuffer)(f.buffers[3], 0, out.len(), out.as_mut_ptr().cast());
        }
        check(&self.api, self.device)?;
        Ok(out)
    }
}

impl Drop for Oidn {
    fn drop(&mut self) {
        self.release_filters(0);
        unsafe { (self.api.oidnReleaseDevice)(self.device) };
    }
}

fn check(api: &Api, device: Handle) -> Result<(), String> {
    let mut message = std::ptr::null();
    // A null device reports why the last one could not be made.
    let code = unsafe { (api.oidnGetDeviceError)(device, &mut message) };
    if code == 0 && !device.is_null() {
        return Ok(());
    }
    Err(if message.is_null() { format!("Open Image Denoise error {code}") } else { unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned() })
}

/// One picture to denoise: a mapped readback of the path tracer's sums.
pub struct Job {
    /// Color sums (vec4, w = samples) then albedo and normal sums (a vec4
    /// each per pixel), mapped for reading.
    pub input: wgpu::Buffer,
    pub mapped: bool,
    pub size: [u32; 2],
    pub samples: u32,
    /// The view this is a picture of.
    pub view: u64,
    /// A small, quick picture of a view that just changed.
    pub motion: bool,
}

pub struct Done {
    /// Handed back for the next job, unmapped.
    pub input: wgpu::Buffer,
    pub size: [u32; 2],
    pub samples: u32,
    pub view: u64,
    pub motion: bool,
    /// RGBA16F pixels, or `None` when the job failed.
    pub pixels: Option<Vec<u8>>,
}

enum Reply {
    Ready(String, bool),
    Failed(String),
    Done(Done),
}

pub enum State {
    Loading,
    /// The device's description.
    Ready(String),
    /// Why it can't be used.
    Unavailable(String),
}

/// The worker thread that owns the OIDN device.
pub struct Denoiser {
    jobs: Sender<Job>,
    replies: Receiver<Reply>,
    pub state: State,
    /// Denoising runs on the CPU, at around a second per full picture.
    pub on_cpu: bool,
}

impl Denoiser {
    pub fn start(dir: Option<PathBuf>, devices: &'static [c_int], ctx: egui::Context) -> Denoiser {
        let (jobs, job_rx) = channel::<Job>();
        let (reply_tx, replies) = channel();
        std::thread::spawn(move || {
            let loaded = match dir {
                Some(dir) => Oidn::load(&dir, devices).map(|oidn| Worker { dir, kind: oidn.device_type, oidn: Some(oidn), rebuilt: false, unread: false }),
                None => Err("The oidn folder is missing beside the program.".into()),
            };
            let mut worker = match loaded {
                Ok(w) => w,
                Err(e) => {
                    let _ = reply_tx.send(Reply::Failed(e));
                    ctx.request_repaint();
                    return;
                }
            };
            let ready = |w: &Worker| w.oidn.as_ref().map(|o| Reply::Ready(o.name(), o.device_type == DEVICE_CPU));
            let _ = ready(&worker).map(|r| reply_tx.send(r));
            ctx.request_repaint();
            for job in job_rx {
                let kind = worker.kind;
                let pixels = match worker.run(&job) {
                    Ok(p) => p,
                    // Ahead of the job, so it isn't started again.
                    Err(e) => {
                        let _ = reply_tx.send(Reply::Failed(format!("Denoising stopped working: {e}")));
                        None
                    }
                };
                if worker.kind != kind && pixels.is_some() {
                    let _ = ready(&worker).map(|r| reply_tx.send(r));
                }
                let done = Done { input: job.input, size: job.size, samples: job.samples, view: job.view, motion: job.motion, pixels };
                let _ = reply_tx.send(Reply::Done(done));
                ctx.request_repaint();
            }
        });
        Denoiser { jobs, replies, state: State::Loading, on_cpu: false }
    }

    /// Ends the worker, which frees its device, and keeps why it was given up.
    pub fn retire(&mut self) {
        self.jobs = channel().0;
    }

    /// Where a job goes once its buffer is mapped.
    pub fn sender(&self) -> Sender<Job> {
        self.jobs.clone()
    }

    /// Takes in the worker's news; returns a finished job.
    pub fn poll(&mut self) -> Option<Done> {
        while let Ok(reply) = self.replies.try_recv() {
            match reply {
                Reply::Ready(name, on_cpu) => (self.state, self.on_cpu) = (State::Ready(name), on_cpu),
                Reply::Failed(e) => self.state = State::Unavailable(e),
                Reply::Done(done) => return Some(done),
            }
        }
        None
    }
}

/// Makes the next so many denoise attempts, or readbacks, fail.
#[cfg(test)]
pub static FAIL_DENOISES: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
pub static FAIL_READBACKS: AtomicU32 = AtomicU32::new(0);

#[cfg(test)]
fn injected(left: &AtomicU32) -> bool {
    left.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1)).is_ok()
}

/// What the worker thread keeps between jobs. Every way of recovering is
/// tried a limited number of times, so a broken device can't keep it busy.
struct Worker {
    dir: PathBuf,
    oidn: Option<Oidn>,
    /// The device type in use.
    kind: c_int,
    /// The device has been made anew after a failure.
    rebuilt: bool,
    /// The last readback failed.
    unread: bool,
}

impl Worker {
    /// `None` when this picture is lost but the next one may work; an error
    /// when denoising has to be given up.
    fn run(&mut self, job: &Job) -> Result<Option<Vec<u8>>, String> {
        let images = match read(job) {
            Ok(images) => images,
            Err(e) if self.unread => return Err(e),
            Err(_) => {
                self.unread = true;
                return Ok(None);
            }
        };
        self.unread = false;
        let size = [job.size[0] as usize, job.size[1] as usize];
        let mut result = self.denoise(size, &images, job.motion);
        // Once per run: the same device again, from scratch.
        if result.is_err() && !self.rebuilt {
            self.rebuilt = true;
            self.reload(self.kind);
            result = self.denoise(size, &images, job.motion).or(result);
        }
        if result.is_err() && self.kind != DEVICE_CPU {
            self.reload(DEVICE_CPU);
            result = self.denoise(size, &images, job.motion).or(result);
        }
        result.map(Some)
    }

    /// Frees the device before making the new one, which may need its memory.
    fn reload(&mut self, kind: c_int) {
        self.oidn = None;
        self.oidn = Oidn::load(&self.dir, &[kind]).ok();
        self.kind = kind;
    }

    fn denoise(&mut self, size: [usize; 2], [color, albedo, normal]: &[Vec<f32>; 3], motion: bool) -> Result<Vec<u8>, String> {
        let Some(oidn) = &mut self.oidn else { return Err("No device could be made.".into()) };
        #[cfg(test)]
        if injected(&FAIL_DENOISES) {
            return Err("injected failure".into());
        }
        let quick = if oidn.version[1] >= 3 { QUALITY_FAST } else { QUALITY_BALANCED };
        oidn.denoise(size, color, albedo, normal, if motion { quick } else { QUALITY_HIGH })
    }
}

/// The color, albedo and normal averages in a job's buffer, which is unmapped.
fn read(job: &Job) -> Result<[Vec<f32>; 3], String> {
    let failed = || "The picture could not be read back from the GPU.".to_string();
    if !job.mapped {
        return Err(failed());
    }
    #[cfg(test)]
    if injected(&FAIL_READBACKS) {
        job.input.unmap();
        return Err(failed());
    }
    let pixels = job.size[0] as usize * job.size[1] as usize;
    let mut images = [vec![0.0f32; pixels * 3], vec![0.0; pixels * 3], vec![0.0; pixels * 3]];
    {
        let Ok(data) = job.input.slice(..).get_mapped_range() else {
            job.input.unmap();
            return Err(failed());
        };
        let data: &[[f32; 4]] = bytemuck::cast_slice(&data);
        let (color, aux) = data.split_at(pixels);
        let [c, a, n] = &mut images;
        for (i, (sum, aux)) in color.iter().zip(aux.chunks_exact(2)).enumerate() {
            let k = 1.0 / sum[3].max(1.0);
            for j in 0..3 {
                c[i * 3 + j] = sum[j] * k;
                a[i * 3 + j] = aux[0][j] * k;
                n[i * 3 + j] = aux[1][j] * k;
            }
        }
    }
    job.input.unmap();
    Ok(images)
}
