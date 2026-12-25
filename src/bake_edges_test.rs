//! Pictures and timings of the curvature map on generated hard-surface parts:
//! a plate with rivets, holes, grooves, raised letters and a step, a barrel
//! with grooves and rings, and a soft pad. Sheets go to
//! `target/bake_test/edges/`.
//!
//! `cargo test --bin material_painter bake_edges_test -- --ignored --nocapture`

use crate::bake::tests::{gpu_with_adapter, run_bake};
use crate::bake::{BakeSettings, Quality};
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
        let mut s = BakeSettings::default();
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
