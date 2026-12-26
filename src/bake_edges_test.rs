//! Pictures and timings of the curvature map on generated hard-surface parts:
//! a plate with rivets, holes, grooves, raised letters and a step, a barrel
//! with grooves and rings, and a soft pad. Sheets go to
//! `target/bake_test/edges/`.
//!
//! `cargo test --bin material_painter bake_edges_test -- --ignored --nocapture`

use crate::bake::tests::{gpu_with_adapter, run_bake};
use crate::bake::{BakeSettings, GpuBaker, Quality, prepare};
use crate::engine::{Engine, MAPS};
use crate::gpu::{GpuMesh, read_texture};
use crate::mesh::Mesh;
use crate::viewport::{OrbitCam, ViewMode, ViewRenderer, ViewSettings};
use eframe::wgpu;
use glam::{Vec2, Vec3};
use std::fmt::Write;
use std::path::{Path, PathBuf};

fn out_dir() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/edges");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Triangles with a normal and UV per corner, written as OBJ.
#[derive(Default)]
struct Soup {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    uv: Vec<Vec2>,
}

impl Soup {
    /// A grid over `0..=nx` by `0..=ny` points. `split` gives sharp creases:
    /// corner normals average only the faces within 40 degrees; otherwise
    /// `normal` supplies them.
    fn grid(
        &mut self,
        (nx, ny): (usize, usize),
        point: impl Fn(usize, usize) -> (Vec3, Vec2),
        normal: Option<&dyn Fn(usize, usize) -> Vec3>,
    ) {
        let at = |i: usize, j: usize| j * (nx + 1) + i;
        let points: Vec<(Vec3, Vec2)> = (0..=ny).flat_map(|j| (0..=nx).map(move |i| (i, j))).map(|(i, j)| point(i, j)).collect();
        let mut tris = Vec::with_capacity(nx * ny * 2);
        for j in 0..ny {
            for i in 0..nx {
                let q = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                tris.push([q[0], q[1], q[2]]);
                tris.push([q[0], q[2], q[3]]);
            }
        }
        // Area-weighted face normals, and the faces around each point.
        let face: Vec<Vec3> = tris.iter().map(|t| (points[t[1]].0 - points[t[0]].0).cross(points[t[2]].0 - points[t[0]].0)).collect();
        let mut around = vec![Vec::new(); points.len()];
        for (f, t) in tris.iter().enumerate() {
            for &v in t {
                around[v].push(f);
            }
        }
        for (f, t) in tris.iter().enumerate() {
            let own = face[f].normalize_or_zero();
            for &v in t {
                let n = match normal {
                    Some(normal) => normal(v % (nx + 1), v / (nx + 1)),
                    None => around[v].iter().map(|&g| face[g]).filter(|g| g.normalize_or_zero().dot(own) > 0.766).sum(),
                };
                self.pos.push(points[v].0);
                self.nrm.push(n.normalize_or_zero());
                self.uv.push(points[v].1);
            }
        }
    }

    fn write(&self, name: &str) -> PathBuf {
        let mut s = String::new();
        for i in 0..self.pos.len() {
            let (p, n, t) = (self.pos[i], self.nrm[i], self.uv[i]);
            writeln!(s, "v {:.6} {:.6} {:.6}\nvn {:.5} {:.5} {:.5}\nvt {:.6} {:.6}", p.x, p.y, p.z, n.x, n.y, n.z, t.x, t.y).unwrap();
        }
        for i in (0..self.pos.len()).step_by(3) {
            let (a, b, c) = (i + 1, i + 2, i + 3);
            writeln!(s, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}").unwrap();
        }
        let path = out_dir().join(name);
        std::fs::write(&path, s).unwrap();
        path
    }
}

/// 0 outside to 1 inside a shape `d` away (negative inside), over one cell.
fn inside(d: f32, cell: f32) -> f32 {
    (0.5 - d / cell).clamp(0.0, 1.0)
}

fn segment(p: Vec2, a: (f32, f32), b: (f32, f32)) -> f32 {
    let (a, b) = (Vec2::new(a.0, a.1), Vec2::new(b.0, b.1));
    let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
    p.distance(a + (b - a) * t)
}

/// The receiver plate's relief over x -1..1, y 0.1..1.1.
fn relief(p: Vec2, cell: f32) -> f32 {
    let mut h = 0.0f32;
    // Flat rivets, domed rivets, holes (small and large).
    for k in 0..5 {
        let c = Vec2::new(-0.85 + 0.12 * k as f32, 0.95);
        h += 0.015 * inside(p.distance(c) - 0.025, cell);
        let d = p.distance(c - Vec2::new(0.0, 0.14)) / 0.03;
        h += 0.018 * (1.0 - d * d).max(0.0).sqrt();
    }
    for (x, y, r) in [(-0.1, 0.9, 0.05), (0.08, 0.9, 0.02), (0.18, 0.9, 0.01), (-0.1, 0.72, 0.09)] {
        h -= 0.04 * inside(p.distance(Vec2::new(x, y)) - r, cell);
    }
    // Grooves of three widths.
    for (y, w) in [(0.55, 0.012), (0.49, 0.006), (0.44, 0.003)] {
        h -= 0.012 * inside(segment(p, (-0.9, y), (0.3, y)) - w, cell);
    }
    // Raised letters "MP" and a small row of them.
    for (origin, s) in [(Vec2::new(-0.85, 0.18), 0.2), (Vec2::new(-0.35, 0.22), 0.07)] {
        let q = (p - origin) / s;
        let strokes: [((f32, f32), (f32, f32)); 8] = [
            ((0.0, 0.0), (0.0, 1.0)),
            ((0.0, 1.0), (0.35, 0.5)),
            ((0.35, 0.5), (0.7, 1.0)),
            ((0.7, 1.0), (0.7, 0.0)),
            ((1.05, 0.0), (1.05, 1.0)),
            ((1.05, 1.0), (1.55, 1.0)),
            ((1.55, 1.0), (1.55, 0.55)),
            ((1.55, 0.55), (1.05, 0.55)),
        ];
        let d = strokes.iter().map(|&(a, b)| segment(q, a, b) * s).fold(f32::MAX, f32::min);
        h += 0.008 * inside(d - 0.07 * s, cell);
    }
    // A raised block with a sharp step, and a chamfered one.
    let block = |c: Vec2, half: Vec2| {
        let q = (p - c).abs() - half;
        q.x.max(q.y)
    };
    h += 0.04 * inside(block(Vec2::new(0.65, 0.8), Vec2::new(0.22, 0.16)), cell);
    h += 0.03 * (-block(Vec2::new(0.65, 0.33), Vec2::new(0.22, 0.12)) / 0.04).clamp(0.0, 1.0);
    h
}

fn plate_uv(x: f32, y: f32) -> Vec2 {
    Vec2::new((x + 1.0) * 0.5, 0.5 + (y - 0.1) * 0.49)
}

fn plate(s: &mut Soup, nx: usize, ny: usize) {
    let cell = 2.0 / nx as f32;
    s.grid(
        (nx, ny),
        |i, j| {
            let (x, y) = (-1.0 + 2.0 * i as f32 / nx as f32, 0.1 + j as f32 / ny as f32);
            (Vec3::new(x, y, relief(Vec2::new(x, y), cell)), plate_uv(x, y))
        },
        None,
    );
}

/// The barrel along x -1..0.2, axis at y -0.4: `detail` adds grooves and rings.
fn barrel(s: &mut Soup, nx: usize, around: usize, detail: bool) {
    let cell = 1.2 / nx as f32;
    let point = move |i: usize, j: usize| {
        let x = -1.0 + 1.2 * i as f32 / nx as f32;
        let a = j as f32 / around as f32 * std::f32::consts::TAU;
        let mut r = 0.22;
        if detail {
            let band = |c: f32, w: f32| inside((x - c).abs() - w, cell);
            r += -0.02 * band(-0.75, 0.02) - 0.012 * band(-0.66, 0.006) + 0.015 * band(-0.45, 0.05) + 0.05 * band(-0.1, 0.12);
        }
        let uv = Vec2::new((x + 1.0) * 0.5, 0.49 * j as f32 / around as f32 + 0.005);
        (Vec3::new(x, -0.4 + r * a.cos(), r * a.sin()), uv)
    };
    if detail {
        s.grid((nx, around), point, None);
    } else {
        let n = move |_: usize, j: usize| {
            let a = j as f32 / around as f32 * std::f32::consts::TAU;
            Vec3::new(0.0, a.cos(), a.sin())
        };
        s.grid((nx, around), point, Some(&n));
    }
}

/// A smooth pad of large triangles over x 0.4..1, y -0.7..-0.1. `slivers`
/// displaces a few points while keeping the smooth normals: faces folding past
/// the hard-edge angle that shade smooth, as sculpted meshes have them.
fn pad(s: &mut Soup, n: usize, slivers: bool) {
    let height = |u: f32, v: f32| {
        0.14 * (std::f32::consts::PI * u).sin() * (std::f32::consts::PI * v).sin()
            + 0.012 * (9.0 * u).sin() * (7.0 * v).sin()
    };
    let at = move |i: usize, j: usize| {
        let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
        Vec3::new(0.4 + 0.6 * u, -0.7 + 0.6 * v, height(u, v))
    };
    let normal = move |i: usize, j: usize| {
        let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
        let e = 1e-3;
        let du = (height(u + e, v) - height(u - e, v)) / (2.0 * e * 0.6);
        let dv = (height(u, v + e) - height(u, v - e)) / (2.0 * e * 0.6);
        Vec3::new(-du, -dv, 1.0)
    };
    s.grid(
        (n, n),
        |i, j| {
            let mut p = at(i, j);
            if slivers && [(7, 9), (15, 14), (11, 19)].contains(&(i, j)) {
                p.z += 0.02;
            }
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            (p, Vec2::new(0.62 + 0.37 * u, 0.005 + 0.37 * v))
        },
        Some(&normal),
    );
}

/// The low poly and the detailed high poly.
fn parts() -> (Mesh, PathBuf) {
    let mut low = Soup::default();
    low.grid(
        (1, 1),
        |i, j| {
            let (x, y) = (-1.0 + 2.0 * i as f32, 0.1 + j as f32);
            (Vec3::new(x, y, 0.0), plate_uv(x, y))
        },
        None,
    );
    barrel(&mut low, 1, 32, false);
    pad(&mut low, 8, false);
    let low = Mesh::load_file(&low.write("parts_low.obj")).expect("low poly");
    let mut high = Soup::default();
    plate(&mut high, 640, 320);
    barrel(&mut high, 480, 160, true);
    pad(&mut high, 24, true);
    (low, high.write("parts_high.obj"))
}

fn curvature(device: &wgpu::Device, queue: &wgpu::Queue, mesh: &Mesh, settings: &BakeSettings, res: u32) -> (Vec<u8>, f32) {
    let gpu_mesh = GpuMesh::new(device, mesh);
    let (maps, report, _) = run_bake(device, queue, mesh, &gpu_mesh, settings, res);
    let t = read_texture(device, queue, &maps.maps[0]);
    let comp = MAPS[1].comp;
    (t.chunks_exact(4).map(|c| c[comp]).collect(), report.seconds().unwrap_or(0.0))
}

/// The same crop of every panel side by side, red bars between, `zoom` times
/// as large (or, below 1, shrunk by skipping texels).
fn sheet(file: &str, panels: &[&[u8]], res: usize, (x, y, w, h): (usize, usize, usize, usize), zoom: f32) {
    let (pw, ph) = ((w as f32 * zoom) as usize, (h as f32 * zoom) as usize);
    let width = panels.len() * pw + (panels.len() - 1) * 6;
    let mut out = vec![0u8; width * ph * 3];
    for row in 0..ph {
        for col in 0..width {
            let (p, c) = (col / (pw + 6), col % (pw + 6));
            let px = if c >= pw {
                [255, 0, 0]
            } else {
                let sx = x + (c as f32 / zoom) as usize;
                let sy = y + (row as f32 / zoom) as usize;
                [panels[p][sy * res + sx]; 3]
            };
            out[(row * width + col) * 3..][..3].copy_from_slice(&px);
        }
    }
    image::save_buffer(out_dir().join(file), &out, width as u32, ph as u32, image::ExtendedColorType::Rgb8).unwrap();
}

/// Thin lines (width 0) | soft edges | the same detail as a low poly alone,
/// which bakes as Blender does: the look to match.
#[test]
#[ignore]
fn curvature_edge_sheets() {
    let (_, _, device, queue) = gpu_with_adapter();
    let (low, high) = parts();
    let res = 1024;
    let mut base = BakeSettings { high_poly: Some(high.clone()), front: 0.08, rear: 0.08, ..Default::default() };
    base.apply_quality(Quality::Draft);
    base.aa = 3;
    base.maps = 1 << 1;
    let (old, old_s) = curvature(&device, &queue, &low, &BakeSettings { edge_width: 0.0, ..base.clone() }, res);
    let (new, new_s) = curvature(&device, &queue, &low, &base, res);
    let own = Mesh::load_file(&high).expect("high poly as its own low poly");
    let alone = BakeSettings { maps: 1 << 1, ..Default::default() };
    let (reference, _) = curvature(&device, &queue, &own, &alone, res);
    println!("  curvature only: {old_s:.2}s lines, {new_s:.2}s soft edges");
    let panels = [&old[..], &new[..], &reference[..]];
    let n = res as usize;
    sheet("all.png", &panels, n, (0, 0, n, n), 0.375);
    // Crops in texels (the plate is the top half): rivets, holes, letters,
    // grooves, blocks, barrel, pad.
    for (name, crop, zoom) in [
        ("rivets", (40, 40, 320, 170), 3.0),
        ("holes", (390, 60, 260, 200), 3.0),
        ("letters", (40, 340, 380, 150), 3.0),
        ("grooves", (30, 260, 320, 100), 3.0),
        ("blocks", (700, 60, 280, 420), 2.0),
        ("barrel", (75, 700, 450, 200), 2.0),
        ("pad", (630, 630, 394, 394), 2.0),
    ] {
        let (x, y, w, h): (usize, usize, usize, usize) = crop;
        sheet(&format!("{name}.png"), &panels, n, (x, y, w.min(n - x), h.min(n - y)), zoom);
    }
    for (name, map) in [("lines", &old), ("soft", &new), ("alone", &reference)] {
        let share = |f: &dyn Fn(u8) -> bool| 100.0 * map.iter().filter(|&&v| f(v)).count() as f32 / map.len() as f32;
        println!("  {name}: {:.2}% light (>0.7), {:.2}% dark (<0.3)", share(&|v| v > 178), share(&|v| v < 77));
    }
}

/// Wear from a smart material that reads curvature and edge maps, on both.
#[test]
#[ignore]
fn curvature_edge_wear() {
    let rs = crate::preview_test::render_state();
    let (low, high) = parts();
    let gpu_mesh = GpuMesh::new(&rs.device, &low);
    let res = 512;
    let smart = crate::presets::SMART_MATERIALS.iter().find(|s| s.name == "Painted Steel Worn").unwrap();
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let center = (low.bounds_min + low.bounds_max) * 0.5;
    for (name, width) in [("lines", 0.0), ("soft", 0.4)] {
        let mut s = BakeSettings { high_poly: Some(high.clone()), front: 0.08, rear: 0.08, edge_width: width, ..Default::default() };
        s.apply_quality(Quality::Draft);
        let mut engine = Engine::new(&rs, &gpu_mesh, (low.bounds_min, low.bounds_max), res);
        let (maps, report, _) = run_bake(&rs.device, &rs.queue, &low, &gpu_mesh, &s, res);
        engine.set_maps(maps, report);
        crate::app::add_smart_material(&mut engine, &mut crate::undo::UndoStack::default(), smart, 0, None);
        engine.composite();
        for (view, target, dist, yaw, pitch) in [
            ("full", center, 3.2, 0.2, 0.3),
            ("plate", center + Vec3::new(-0.4, 0.45, 0.0), 1.3, 0.4, 0.45),
            ("barrel", center + Vec3::new(-0.4, -0.45, 0.0), 1.2, -0.3, 0.3),
        ] {
            // Front on to the plate, which faces +Z.
            let cam = OrbitCam { target, dist, yaw, pitch, ..Default::default() };
            let settings = ViewSettings { mode: ViewMode::Material, ..Default::default() };
            views.render_3d(&rs, [960, 640], &[&engine], &env, &gpu_mesh, &cam, &settings, None);
            let img = views.view3d.image();
            let bytes = read_texture(&rs.device, &rs.queue, img);
            let file = out_dir().join(format!("wear_{view}_{name}.png"));
            image::save_buffer(&file, &bytes, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
        }
    }
}

/// Seconds of the slowest tile the bake submits after its first call, stopping
/// at one that comes near the driver's time limit.
fn worst_tile(device: &wgpu::Device, queue: &wgpu::Queue, low: &Mesh, settings: &BakeSettings, res: u32) -> f32 {
    let gpu_mesh = GpuMesh::new(device, low);
    let scene = prepare(low, settings, 0).expect("scene");
    let baker = GpuBaker::new(device);
    let ctx = eframe::egui::Context::default();
    let mut run = baker.start(device, queue, &gpu_mesh, &scene, settings, res).expect("bake");
    device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
    let mut worst = 0.0f32;
    for i in 0..10_000 {
        let started = std::time::Instant::now();
        let done = baker.pump(&mut run, device, queue, &ctx).expect("bake").is_some();
        device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
        if started.elapsed().as_millis() > 50 {
            println!("    pump {i}: {} ms, done {done}", started.elapsed().as_millis());
        }
        worst = worst.max(started.elapsed().as_secs_f32());
        if done || worst > 0.8 {
            break;
        }
    }
    worst
}

/// How much the soft edges add on a 250k and a 1.3M triangle high poly.
#[test]
#[ignore]
fn curvature_edge_timing() {
    let (_, _, device, queue) = gpu_with_adapter();
    let (low, _) = parts();
    let res = 512;
    // About 100k, 300k, 600k and 1.3M triangles, smallest first: a submission
    // near the driver's time limit stops the test before a heavier one runs.
    for (nx, ny, around, along) in [(200, 100, 256, 128), (400, 200, 384, 192), (600, 300, 512, 240), (1000, 500, 640, 256)] {
        let mut dense = Soup::default();
        plate(&mut dense, nx, ny);
        barrel(&mut dense, around, along, true);
        pad(&mut dense, 24, true);
        let tris = dense.pos.len() / 3;
        let high = dense.write("dense_high.obj");
        let settings = |width| {
            let mut s = BakeSettings { high_poly: Some(high.clone()), front: 0.08, rear: 0.08, edge_width: width, maps: 1 << 1, ..Default::default() };
            s.apply_quality(Quality::High);
            s
        };
        let worst = worst_tile(&device, &queue, &low, &settings(0.4), 1024);
        println!("  {tris} tris: worst submission {:.0} ms", worst * 1000.0);
        assert!(worst < 0.4, "{tris} tris: too near the driver's time limit");
        for width in [0.0, 0.4, 2.0, 0.0, 0.4] {
            let start = std::time::Instant::now();
            let (_, seconds) = curvature(&device, &queue, &low, &settings(width), res);
            println!("  {tris} tris, edge width {width}: {:.2}s whole, {seconds:.2}s passes", start.elapsed().as_secs_f32());
        }
    }
}

/// A low poly alone bakes the same whatever the edge width; the printed
/// digest compares builds.
#[test]
#[ignore]
fn low_only_bake_fingerprint() {
    let (_, _, device, queue) = gpu_with_adapter();
    let (_, high) = parts();
    let own = Mesh::load_file(&high).expect("mesh");
    let mut digest = Vec::new();
    for width in [0.0, 2.0] {
        let mut s = BakeSettings { edge_width: width, ..Default::default() };
        s.apply_quality(Quality::Draft);
        let gpu_mesh = GpuMesh::new(&device, &own);
        let (maps, _, _) = run_bake(&device, &queue, &own, &gpu_mesh, &s, 1024);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (k, map) in maps.maps.iter().enumerate() {
            let mut m = 0xcbf2_9ce4_8422_2325u64;
            for b in read_texture(&device, &queue, map) {
                m = (m ^ b as u64).wrapping_mul(0x0100_0000_01b3);
            }
            println!("  map {k}: {m:016x}");
            h = (h ^ m).wrapping_mul(0x0100_0000_01b3);
        }
        digest.push(h);
    }
    println!("  low-only digest {:016x}", digest[0]);
    assert_eq!(digest[0], digest[1], "edge width changed a low-poly bake");
}

/// A thick model's gentle curves stay near mid-gray with soft edges instead
/// of washing out toward white: a ball, curvature 1 all over.
#[test]
#[ignore]
fn curvature_edge_broad_contrast() {
    let (_, _, device, queue) = gpu_with_adapter();
    let ball = crate::mesh::Primitive::Sphere.build();
    let mut soup = Soup::default();
    for &i in &ball.indices {
        let v = &ball.vertices[i as usize];
        soup.pos.push(Vec3::from_array(v.pos));
        soup.nrm.push(Vec3::from_array(v.normal));
        soup.uv.push(Vec2::from_array(v.uv));
    }
    let high = soup.write("ball_high.obj");
    let mean = |width: f32| {
        let s = BakeSettings { high_poly: Some(high.clone()), edge_width: width, maps: 1 << 1, ..Default::default() };
        let (map, _) = curvature(&device, &queue, &ball, &s, 256);
        // The middle row, well inside the sphere's one island.
        let row = &map[128 * 256 + 32..128 * 256 + 224];
        row.iter().map(|&v| v as f32 / 255.0).sum::<f32>() / row.len() as f32
    };
    let (lines, soft) = (mean(0.0), mean(0.4));
    println!("  ball curvature: {lines:.3} lines, {soft:.3} soft edges");
    assert!((0.6..0.66).contains(&lines), "as before: {lines}");
    assert!((0.515..0.55).contains(&soft), "calmer: {soft}");
}
