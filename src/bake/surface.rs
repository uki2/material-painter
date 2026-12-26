//! The surface pass's tiles. Bevelling a low poly alone visits every triangle within
//! the rounding radius of each texel, so on a dense mesh one 256 px tile can outlast
//! the GPU time limit (the driver resets and the app dies). Such a bake takes smaller
//! tiles, fed one at a time by [`GpuBaker::pump`]; the maps come out the same.

use super::{BakeReport, BakeUniform, GpuBaker, TILE};
use eframe::wgpu;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// The pass number of a surface tile in [`super::BakeRun::tiles`].
pub(super) const PASS: u32 = u32::MAX;

/// Estimated triangles within the radius of a texel above which the tiles shrink. A
/// 256 px tile then takes up to about half a second on an RTX 3050 (measured: 0.1 s at
/// 140 triangles on a bumpy square, 0.2 s at 170 on a sphere with its poles).
const HEAVY: f32 = 380.0;

/// The tile size for a bake that bevels at `radius` among these triangle corners.
pub(super) fn tile_size(tri_pos: &[[f32; 4]], radius: f32) -> u32 {
    if radius <= 0.0 || tri_pos.len() < 30_000 {
        return TILE;
    }
    // Triangles by cells as wide as the radius; a disk of it covers about pi of them.
    let mut cells = HashMap::<[i32; 3], u32>::new();
    for t in tri_pos.chunks_exact(3) {
        let cell = std::array::from_fn(|k| ((t[0][k] + t[1][k] + t[2][k]) / (3.0 * radius)).floor() as i32);
        *cells.entry(cell).or_default() += 1;
    }
    let mut counts: Vec<u32> = cells.into_values().collect();
    // Near the densest, not the single worst cell: a sphere's pole is a few slivers.
    let dense = (counts.len() - 1) * 99 / 100;
    let reach = std::f32::consts::PI * *counts.select_nth_unstable(dense).1 as f32;
    match reach {
        r if r <= HEAVY => TILE,
        r if r <= HEAVY * 4.0 => 128,
        r if r <= HEAVY * 16.0 => 64,
        _ => 32,
    }
}

/// A resource the surface pass binds. The handles keep it alive until the last tile.
pub(super) enum Bound {
    View(wgpu::TextureView),
    Buffer(wgpu::Buffer),
}

/// What the surface pass needs besides each tile's uniform.
pub(super) struct Surface {
    pub bind: Vec<(u32, Bound)>,
    pub counters: wgpu::Buffer,
    pub size: u32,
}

impl Surface {
    /// Submits the tile at `x`, `y`.
    pub fn tile(&self, baker: &GpuBaker, device: &wgpu::Device, queue: &wgpu::Queue, uniform: &BakeUniform, res: u32, [x, y]: [u32; 2]) {
        let mut u = *uniform;
        u.e = [x as f32, y as f32, 0.0, 1.0];
        let ubuf = GpuBaker::uniform_buffer(device, &u);
        let mut entries = vec![(0, ubuf.as_entire_binding())];
        entries.extend(self.bind.iter().map(|(binding, bound)| {
            let resource = match bound {
                Bound::View(v) => wgpu::BindingResource::TextureView(v),
                Bound::Buffer(b) => b.as_entire_binding(),
            };
            (*binding, resource)
        }));
        let group = GpuBaker::group(device, &baker.surface.1, entries);
        let mut encoder = device.create_command_encoder(&Default::default());
        GpuBaker::dispatch(&mut encoder, &baker.surface.0, &group, self.size.min(res - x), self.size.min(res - y));
        queue.submit([encoder.finish()]);
    }

    /// Reads the texel counts into the report, once every tile has been submitted.
    pub fn read_counters(&self, device: &wgpu::Device, queue: &wgpu::Queue, report: &Arc<BakeReport>) {
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake counters readback"),
            size: 12,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.counters, 0, &readback, 0, 12);
        queue.submit([encoder.finish()]);
        let report = report.clone();
        let rb = readback.clone();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            if r.is_ok() {
                if let Ok(data) = rb.slice(..).get_mapped_range() {
                    let c: &[u32] = bytemuck::cast_slice(&data);
                    report.valid_texels.store(c[0], Ordering::Relaxed);
                    report.missed_texels.store(c[1], Ordering::Relaxed);
                    report.filled_texels.store(c[2], Ordering::Relaxed);
                }
                rb.unmap();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bake::tests::gpu_with_adapter;
    use crate::bake::{ALL_MAPS, BakeSettings, CustomKind, prepare};
    use crate::gpu::{GpuMesh, read_texture};
    use crate::mesh::Mesh;

    /// A bumpy square or a UV sphere of about `tris` triangles.
    fn dense(sphere: bool, tris: usize) -> Mesh {
        let n = (tris as f64 / 2.0).sqrt().round() as u32;
        let (mut pos, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new());
        for y in 0..=n {
            for x in 0..=n {
                let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
                pos.push(if sphere {
                    let (a, b) = (u * std::f32::consts::TAU, v * std::f32::consts::PI);
                    glam::Vec3::new(b.sin() * a.cos(), b.cos(), -b.sin() * a.sin())
                } else {
                    glam::Vec3::new(u * 2.0 - 1.0, 0.03 * (u * 40.0).sin() * (v * 40.0).sin(), v * 2.0 - 1.0)
                });
                uv.push(glam::Vec2::new(u, v));
            }
        }
        for y in 0..n {
            for x in 0..n {
                let a = y * (n + 1) + x;
                let (b, c, d) = (a + 1, a + n + 1, a + n + 2);
                idx.extend([a, c, b, b, c, d]);
            }
        }
        Mesh::from_parts("Dense".into(), pos, None, uv, idx)
    }

    #[test]
    fn only_dense_rounded_meshes_get_small_tiles() {
        let soup = |n: usize, spread: f32| -> Vec<[f32; 4]> {
            (0..n * 3).map(|i| [(i / 3 % 100) as f32 * spread, (i / 300) as f32 * spread, 0.0, 0.0]).collect()
        };
        assert_eq!(tile_size(&soup(100_000, 0.04), 0.008), TILE, "spread out");
        assert_eq!(tile_size(&soup(100_000, 0.0001), 0.0), TILE, "nothing to bevel");
        assert_eq!(tile_size(&soup(5_000, 0.0), 0.04), TILE, "a small mesh");
        assert_eq!(tile_size(&soup(100_000, 0.0001), 0.04), 32, "all within reach");
    }

    #[test]
    #[ignore]
    fn surface_tiles_of_any_size_bake_the_same() {
        let (_, adapter, device, queue) = gpu_with_adapter();
        let mesh = dense(true, 20_000);
        let gpu_mesh = GpuMesh::new(&device, &mesh);
        let mut settings = BakeSettings { round_edges: 1.0, maps: ALL_MAPS, aa: 1, ao_rays: 4, thickness_rays: 4, sky_rays: 4, ..Default::default() };
        // The software GPU of the Linux CI crashes in custom-map bakes, whatever the tiles.
        if adapter.get_info().device_type != wgpu::DeviceType::Cpu {
            settings.add_custom(CustomKind::ALL[0]);
        }
        let scene = prepare(&mesh, &settings, 0).expect("scene");
        let baker = GpuBaker::new(&device);
        let bake = |tile: u32| {
            let ctx = eframe::egui::Context::default();
            let mut run = baker.start_tiled(&device, &queue, &gpu_mesh, &scene, &settings, 512, tile).expect("bake");
            let mut maps = None;
            for _ in 0..10_000 {
                maps = baker.pump(&mut run, &device, &queue, &ctx).expect("bake");
                device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
                if maps.is_some() {
                    break;
                }
            }
            let maps = maps.expect("the bake finishes");
            let report = &run.report;
            let counts = [report.valid_texels.load(Ordering::Relaxed), report.missed_texels.load(Ordering::Relaxed)];
            let pixels: Vec<Vec<u8>> = maps.maps.iter().chain(&maps.custom).map(|t| read_texture(&device, &queue, t)).collect();
            (counts, pixels)
        };
        let whole = bake(TILE);
        assert!(whole.0[0] > 0, "texels counted");
        for tile in [64, 32] {
            let tiled = bake(tile);
            assert_eq!(tiled.0, whole.0, "{tile}: texel counts");
            for (k, (a, b)) in tiled.1.iter().zip(&whole.1).enumerate() {
                assert!(a == b, "{tile} px: map {k} differs");
            }
        }
    }

    /// Times single surface tiles of dense meshes, smallest first, and stops before
    /// one that could take near a second. The 100k cases are the yardstick between cards.
    #[test]
    #[ignore]
    fn surface_tile_times() {
        let (_, adapter, device, queue) = gpu_with_adapter();
        if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
            println!("a software GPU: its times say nothing, skipped");
            return;
        }
        let cases = [(false, 100_000, 2.0), (true, 100_000, 2.0), (false, 1_000_000, 0.4), (false, 1_000_000, 2.0), (true, 1_000_000, 0.4), (true, 1_000_000, 2.0)];
        for (sphere, tris, pct) in cases {
            let mesh = dense(sphere, tris);
            let gpu_mesh = GpuMesh::new(&device, &mesh);
            let settings = BakeSettings { round_edges: pct, maps: ALL_MAPS & !0b111_1111, ..Default::default() };
            let scene = prepare(&mesh, &settings, 0).expect("scene");
            let chosen = tile_size(&scene.tri_pos, settings.round_radius());
            println!("sphere {sphere} {tris} tris {pct}%: chooses {chosen} px");
            let baker = GpuBaker::new(&device);
            let ctx = eframe::egui::Context::default();
            // 255 is a 256 px tile through the pumped path.
            for tile in [32, 64, 128, 255] {
                let mut run = baker.start_tiled(&device, &queue, &gpu_mesh, &scene, &settings, 2048, tile).expect("bake");
                // The first row (a sphere's pole) and the middle one.
                run.tiles = [0, 1024].iter().flat_map(|&y| (0..3).map(move |i| [768 + i * 256, y, PASS])).collect();
                run.surface_tiles = run.tiles.len();
                device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
                let mut worst = 0.0f32;
                for _ in 0..run.tiles.len() {
                    let started = std::time::Instant::now();
                    baker.pump(&mut run, &device, &queue, &ctx).expect("bake");
                    device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
                    worst = worst.max(started.elapsed().as_secs_f32());
                    if worst > 0.8 {
                        break;
                    }
                }
                println!("  {tile} px: worst {:.0} ms", worst * 1000.0);
                if worst > 0.3 {
                    break;
                }
            }
        }
    }
}
