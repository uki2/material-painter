//! Offscreen previews: bake a mesh, render the real 3D viewport from several
//! cameras in several view modes and write the frames to
//! `target/bake_test/preview/*.png`. Nothing touches a window. Without
//! `MP_PREVIEW_MESH` the rounded cube is used.
//!
//! `MP_PREVIEW_MESH=path.fbx cargo test --bin material_painter preview -- --ignored --nocapture`

use crate::bake::BakeSettings;
use crate::bake::tests::{gpu_with_adapter, run_bake};
use crate::engine::{Engine, MAPS};
use crate::gpu::{GpuMesh, read_texture};
use crate::mesh::Mesh;
use crate::presets;
use crate::viewport::{OrbitCam, ViewMode, ViewRenderer, ViewSettings};
use eframe::{egui, egui_wgpu, wgpu};
use glam::Vec3;
use std::path::Path;
use std::sync::Arc;

pub(crate) fn render_state() -> egui_wgpu::RenderState {
    let (instance, adapter, device, queue) = gpu_with_adapter();
    let target_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let renderer = egui_wgpu::Renderer::new(&device, target_format, Default::default());
    egui_wgpu::RenderState {
        available_adapters: vec![adapter.clone()],
        adapter,
        instance,
        device,
        queue,
        target_format,
        renderer: Arc::new(egui::mutex::RwLock::new(renderer)),
    }
}

fn map_mode(name: &str) -> ViewMode {
    ViewMode::Map(MAPS.iter().position(|m| m.name == name).unwrap_or_else(|| panic!("no map {name}")))
}

#[test]
#[ignore]
fn preview_mesh() {
    let mesh = match std::env::var("MP_PREVIEW_MESH").as_deref() {
        Ok("ball") => crate::mesh::Primitive::MaterialBall.build(),
        Ok(path) => Mesh::load_file(Path::new(path)).unwrap_or_else(|e| panic!("{path}: {e}")),
        Err(_) => crate::mesh::Primitive::RoundedCube.build(),
    };
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 2048;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &BakeSettings::default(), res);
    engine.set_maps(maps, report);

    // A smart material that leans on the edge, cavity and AO maps.
    let smart_name = std::env::var("MP_PREVIEW_SMART").unwrap_or_else(|_| "Painted Steel Worn".into());
    let smart = presets::SMART_MATERIALS.iter().find(|s| s.name == smart_name).unwrap_or_else(|| panic!("no smart material {smart_name}"));
    crate::app::add_smart_material(&mut engine, &mut crate::undo::UndoStack::default(), smart, 0, None);
    engine.composite();

    // Cameras: the whole mesh, then close-ups of both ends of its long axis.
    let (lo, hi) = (mesh.bounds_min, mesh.bounds_max);
    let ext = hi - lo;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        Vec3::X
    } else if ext.y >= ext.z {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let center = (lo + hi) * 0.5;
    let half = ext.dot(axis) * 0.5;
    let side_yaw = if axis == Vec3::X { 0.0 } else { std::f32::consts::FRAC_PI_2 };
    let cams = [
        ("full", OrbitCam { target: center, dist: 3.4, yaw: side_yaw + 0.3, pitch: 0.25, ..Default::default() }),
        ("end_a", OrbitCam { target: center + axis * half * 0.75, dist: 1.1, yaw: side_yaw + 0.6, pitch: 0.35, ..Default::default() }),
        ("end_b", OrbitCam { target: center - axis * half * 0.75, dist: 1.1, yaw: side_yaw - 0.5, pitch: 0.3, ..Default::default() }),
    ];
    let modes = [
        ("material", ViewMode::Material),
        ("ao", map_mode("Ambient Occlusion")),
        ("curvature", map_mode("Curvature")),
        ("edge", map_mode("Edge Distance")),
        ("cavity", map_mode("Cavity")),
        ("normal", map_mode("Normal")),
    ];

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/preview");
    std::fs::create_dir_all(&dir).unwrap();
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let size = [960, 640];
    for (cname, cam) in &cams {
        for (mname, mode) in &modes {
            let settings = ViewSettings { mode: *mode, ..Default::default() };
            views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, cam, &settings, None);
            let img = views.view3d.image();
            let bytes = read_texture(&rs.device, &rs.queue, img);
            let file = dir.join(format!("{cname}_{mname}.png"));
            image::save_buffer(&file, &bytes, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
        }
    }
    println!("  previews in {}", dir.display());
}


/// Every kind of edit, undone back to the start and redone to the end, must
/// reproduce the exact layer stack at each step.
#[test]
#[ignore]
fn undo_redo_roundtrip() {
    use crate::engine::{Blend, Content, FillParams, GenKind};
    use crate::undo::UndoStack;

    let rs = render_state();
    let mesh = crate::mesh::Primitive::RoundedCube.build();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 256);
    let mut undo = UndoStack::default();

    // (ids, names, opacity, blend, has mask, has generator, is fill)
    let snapshot = |e: &Engine| -> Vec<(u64, String, u32, Blend, bool, bool, bool)> {
        e.layers
            .iter()
            .map(|l| {
                let m = l.mask.as_ref();
                (l.id, l.name.clone(), l.opacity.to_bits(), l.blend, m.is_some(), m.is_some_and(|m| m.generator.is_some()), matches!(l.content, Content::Fill(_)))
            })
            .collect()
    };
    let mut states = vec![snapshot(&engine)];
    let mut step = |e: &mut Engine, u: &mut UndoStack, f: &dyn Fn(&mut Engine, &mut UndoStack)| {
        f(e, u);
        e.commit_props(u);
        states.push(snapshot(e));
    };
    step(&mut engine, &mut undo, &|e, u| {
        e.add_paint_layer(0, None, None, u);
    });
    step(&mut engine, &mut undo, &|e, u| {
        e.add_fill_layer(1, None, "Fill".into(), FillParams::default(), u);
    });
    let smart = &presets::SMART_MATERIALS[0];
    step(&mut engine, &mut undo, &|e, u| {
        crate::app::add_smart_material(e, u, smart, 2, None);
    });
    step(&mut engine, &mut undo, &|e, _| {
        e.layers[0].opacity = 0.25;
        e.layers[0].blend = Blend::Multiply;
        e.layers[1].name = "Renamed".into();
    });
    step(&mut engine, &mut undo, &|e, u| {
        e.move_layer(0, 3, u);
    });
    step(&mut engine, &mut undo, &|e, u| e.add_mask(0, true, None, u));
    step(&mut engine, &mut undo, &|e, u| e.add_mask(1, true, Some(GenKind::ALL[0].default_generator()), u));
    step(&mut engine, &mut undo, &|e, u| e.remove_mask(0, u));
    step(&mut engine, &mut undo, &|e, u| {
        e.duplicate_layer(2, u);
    });
    step(&mut engine, &mut undo, &|e, u| e.clear_layer(4, u));
    step(&mut engine, &mut undo, &|e, u| e.delete_layer(1, u));
    step(&mut engine, &mut undo, &|e, u| e.delete_layer(0, u));

    let n = states.len() - 1;
    println!("  labels: {:?}", undo.undo.iter().map(|e| e.label.as_str()).collect::<Vec<_>>());
    assert_eq!(undo.undo.len(), n, "one history entry per step: {:?}", undo.undo.iter().map(|e| &e.label).collect::<Vec<_>>());
    for i in (0..n).rev() {
        engine.undo(&mut undo);
        assert_eq!(snapshot(&engine), states[i], "undo back to step {i}");
    }
    for (i, state) in states.iter().enumerate().skip(1) {
        engine.redo(&mut undo);
        assert_eq!(&snapshot(&engine), state, "redo to step {i}");
    }
    println!("  {} steps undone and redone: {:?}", n, undo.undo.iter().map(|e| e.label.as_str()).collect::<Vec<_>>());
}

/// Every built-in export template, in every format, from a baked and
/// painted rounded cube: files exist, decode, have the right size and
/// channel count, and padding fills the space between UV islands.
#[test]
#[ignore]
fn export_templates() {
    use crate::export::{self, Depth, Format, Padding, Settings};
    let mesh = Arc::new(crate::mesh::Primitive::RoundedCube.build());
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 512;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &BakeSettings::default(), res);
    engine.set_maps(maps, report);
    let smart = presets::SMART_MATERIALS.iter().find(|s| s.name == "Painted Steel Worn").unwrap();
    crate::app::add_smart_material(&mut engine, &mut crate::undo::UndoStack::default(), smart, 0, None);
    engine.composite();
    let snap = export::snapshot(&engine, &rs.device, &rs.queue, mesh.clone());

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/export");
    let _ = std::fs::remove_dir_all(&root);
    for (fi, format) in Format::ALL.into_iter().enumerate() {
        for (ti, t) in export::builtin_templates().iter().enumerate() {
            // Every template in PNG; the other formats with two templates.
            if format != Format::Png && ti > 1 {
                continue;
            }
            let settings = Settings {
                folder: root.join(format.ext()).join(format!("{ti}")),
                mesh_name: "Cube".into(),
                project_name: "Test".into(),
                set_name: "Cube".into(),
                udim: None,
                set_count: 1,
                format,
                depth: *format.depths().last().unwrap(),
                size: (fi % 2 == 1).then_some(256),
                padding: if ti == 1 { Padding::Transparent } else { Padding::Infinite },
                normal_strength: 1.0,
                use_baked_normal: true,
            };
            let files = export::export(&snap, t, &settings).unwrap_or_else(|e| panic!("{} {}: {e}", t.name, format.name()));
            // This cube emits nothing and keeps the default specular: its
            // emission and specular level maps are left out.
            let optional = |c: &export::Chan| matches!(c.src, export::Source::Emission | export::Source::SpecularLevel);
            let maps: Vec<_> = t.maps.iter().filter(|m| !m.chans.iter().any(optional)).collect();
            assert_eq!(files.len(), maps.len());
            for (f, m) in files.iter().zip(maps) {
                let img = image::open(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
                let size = settings.size.unwrap_or(res);
                assert_eq!((img.width(), img.height()), (size, size), "{}", f.display());
                // Opacity in alpha is left out on this opaque cube.
                let opacity_alpha = m.layout == export::Layout::Rgba && m.chans[3].src == export::Source::Opacity;
                let want = match (m.layout, format) {
                    (export::Layout::Rgba, _) if opacity_alpha => 3,
                    (export::Layout::Rgba, Format::Jpeg) => 3,
                    (export::Layout::Gray, Format::Exr) => 3,
                    (l, _) => l.channels(),
                };
                assert_eq!(img.color().channel_count() as usize, want, "{}", f.display());
            }
        }
    }
    // Infinite padding leaves no untouched black between islands of the
    // base color (the cube's islands are surrounded by empty UV space).
    let base = image::open(root.join("png/0/T_Cube_BaseColor.png")).unwrap().to_rgb8();
    let black = base.pixels().filter(|p| p.0 == [0, 0, 0]).count();
    assert!(black < (res * res / 200) as usize, "{black} black texels after padding");
    let _ = Depth::U8;
}

/// A stroke across the rounded cube with each brush projection (and once
/// with grain), then every fill projection: each must put paint on the mesh
/// and comparable amounts of it. Frames go to `target/bake_test/paint/`.
#[test]
#[ignore]
fn paint_projections() {
    use crate::app::{BrushProjection, resolve_stamps};
    use crate::engine::{BrushPaint, FillParams, MatValues, Projection, StampUniform};
    use crate::undo::{StrokeTarget, UndoStack};
    use glam::Vec2;

    let mesh = crate::mesh::Primitive::RoundedCube.build();
    let bvh = crate::bvh::Bvh::from_mesh(&mesh);
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 512;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let mut undo = UndoStack::default();
    engine.add_paint_layer(0, None, None, &mut undo);

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/paint");
    std::fs::create_dir_all(&dir).unwrap();
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let cam = OrbitCam { target: (mesh.bounds_min + mesh.bounds_max) * 0.5, ..Default::default() };
    let size = [640u32, 480u32];
    let settings = ViewSettings::default();
    let save = |views: &ViewRenderer, name: &str| {
        let img = views.view3d.image();
        let bytes = read_texture(&rs.device, &rs.queue, img);
        image::save_buffer(dir.join(format!("{name}.png")), &bytes, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
    };
    let red_texels = |engine: &Engine| {
        let bytes = read_texture(&rs.device, &rs.queue, engine.final_tex(0));
        bytes.chunks(4).filter(|p| p[0] > 150 && p[1] < 90).count()
    };
    let extent = (mesh.bounds_max - mesh.bounds_min).max_element();

    let mut counts = Vec::new();
    for (name, projection, grain) in [
        ("screen", BrushProjection::Screen, false),
        ("surface", BrushProjection::Surface, false),
        ("uv", BrushProjection::Uv, false),
        ("surface_grain", BrushProjection::Surface, true),
    ] {
        engine.clear_layer(0, &mut undo);
        if grain {
            let px = crate::textures::TEXTURES[0].render(256);
            engine.set_brush_grain(Some((&px, 256)));
        }
        views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, &cam, &settings, None);
        assert!(engine.begin_stroke(0, StrokeTarget::Content, [true, false, false, false, false, false, false, false], false));
        let radius = 28.0;
        let raw: Vec<([f32; 4], f32)> = (0..60).map(|i| ([180.0 + i as f32 * 5.0, 250.0, 1.0, 0.0], 1.0)).collect();
        let fsize = Vec2::new(size[0] as f32, size[1] as f32);
        let stamps = resolve_stamps(&mesh, &bvh, &cam, fsize, projection, 1, radius, &raw);
        assert!(!stamps.is_empty(), "{name}: no stamps hit the mesh");
        let su = StampUniform {
            view_proj: cam.view_proj(fsize.x / fsize.y).to_cols_array_2d(),
            cam_pos: cam.eye().extend(1.0).to_array(),
            view: [fsize.x, fsize.y, 0.0, 0.0],
            view2d: [0.0; 4],
            brush: [radius, 0.6, 1.0, 1.0],
            clip: [crate::viewport::NEAR, crate::viewport::FAR, 0.0, 0.0],
            proj: [projection as u32 as f32, 0.0, 85f32.to_radians().cos(), 0.0],
        };
        let paint = BrushPaint {
            mat: MatValues { enabled: [true, false, false, false, false, false, false, false], color: [0.9, 0.1, 0.05], ..Default::default() },
            mask_value: 1.0,
            opacity: 1.0,
            erase: false,
            grain: if grain { [1.0, 3.0 / extent, 0.0, 0.0] } else { [0.0; 4] },
            ..Default::default()
        };
        engine.stroke_step(&stamps, su, views.view3d.depth_view(), &paint, None);
        engine.end_stroke();
        engine.composite();
        views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, &cam, &settings, None);
        save(&views, name);
        let n = red_texels(&engine);
        println!("  {name}: {} stamps, {n} painted texels", stamps.len());
        counts.push(n);
    }
    let (screen, surface, uv, grained) = (counts[0], counts[1], counts[2], counts[3]);
    assert!(screen > 500, "screen projection painted {screen} texels");
    // Same brush circle on screen: the surface and UV discs cover a
    // similar area (the surface one more, as it wraps the bevels).
    for (name, n) in [("surface", surface), ("uv", uv)] {
        assert!(n * 3 > screen && n < screen * 4, "{name} painted {n} texels vs screen {screen}");
    }
    assert!(grained < surface, "grain should hold back some paint ({grained} vs {surface})");

    // Fill projections with an image.
    engine.delete_layer(0, &mut undo);
    let png = {
        use image::ImageEncoder;
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(&crate::textures::TEXTURES[0].render(256), 256, 256, image::ExtendedColorType::L8)
            .unwrap();
        png
    };
    let img = engine.decode_fill_image("grain.png".into(), Arc::new(png)).unwrap();
    for p in Projection::ALL {
        let fill = FillParams { projection: p, ..FillParams::default() };
        let idx = engine.add_fill_layer(0, None, p.name().into(), fill, &mut undo);
        engine.set_fill_image(idx, 0, Some(img.clone()), &mut undo);
        engine.composite();
        views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, &cam, &settings, None);
        save(&views, &format!("fill_{}", p.key()));
        let bytes = read_texture(&rs.device, &rs.queue, engine.final_tex(0));
        let lit = bytes.chunks(4).filter(|px| px[0] > 20).count();
        assert!(lit > 1000, "{}: image didn't show ({lit} texels)", p.name());
        engine.delete_layer(idx, &mut undo);
    }
    println!("  frames in {}", dir.display());
}

/// GPU time of one painting frame at 4K: stamping + applying a stroke step,
/// then recompositing a smart material stack with a paint layer on top.
/// `cargo test --bin material_painter perf_4k -- --ignored --nocapture`
#[test]
#[ignore]
fn perf_4k() {
    use crate::app::{BrushProjection, resolve_stamps};
    use crate::engine::{BrushPaint, MatValues, StampUniform};
    use crate::undo::{StrokeTarget, UndoStack};
    use glam::Vec2;
    use std::time::Instant;

    let mesh = crate::mesh::Primitive::RoundedCube.build();
    let bvh = crate::bvh::Bvh::from_mesh(&mesh);
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 4096;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let mut undo = UndoStack::default();
    let smart = presets::SMART_MATERIALS.iter().find(|s| s.name == "Painted Steel Worn").unwrap();
    crate::app::add_smart_material(&mut engine, &mut undo, smart, 0, None);
    let top = engine.layers.len();
    engine.add_paint_layer(top, None, None, &mut undo);
    // A second paint layer under the smart material: painting it keeps the
    // stack below in a cache, as more passes follow it.
    engine.add_paint_layer(0, None, None, &mut undo);
    let top = top + 1;
    println!("  {} layers", engine.layers.len());
    let wait = |rs: &egui_wgpu::RenderState| {
        rs.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    engine.composite();
    wait(&rs);

    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let cam = OrbitCam { target: (mesh.bounds_min + mesh.bounds_max) * 0.5, ..Default::default() };
    let size = [1600u32, 1000u32];
    let settings = ViewSettings::default();
    views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, &cam, &settings, None);
    wait(&rs);

    let fsize = Vec2::new(size[0] as f32, size[1] as f32);
    let su = StampUniform {
        view_proj: cam.view_proj(fsize.x / fsize.y).to_cols_array_2d(),
        cam_pos: cam.eye().extend(1.0).to_array(),
        view: [fsize.x, fsize.y, 0.0, 0.0],
        view2d: [0.0; 4],
        brush: [35.0, 0.6, 1.0, 0.0],
        clip: [crate::viewport::NEAR, crate::viewport::FAR, 0.0, 0.0],
        proj: [0.0, 0.0, 85f32.to_radians().cos(), 0.0],
    };
    let paint = BrushPaint {
        mat: MatValues { enabled: [true, true, true, false, false, false, false, false], color: [0.9, 0.1, 0.05], ..Default::default() },
        mask_value: 1.0,
        opacity: 1.0,
        erase: false,
        grain: [0.0; 4],
        ..Default::default()
    };
    for (name, layer) in [("top layer", top), ("bottom layer", 0)] {
    assert!(engine.begin_stroke(layer, StrokeTarget::Content, [true, true, true, false, false, false, false, false], false));
    let frames = 30;
    let (mut t_stroke, mut t_comp, mut t_view) = (0.0, 0.0, 0.0);
    for f in 0..frames {
        let raw: Vec<([f32; 4], f32)> = (0..6).map(|i| ([500.0 + (f * 6 + i) as f32 * 3.0, 500.0, 1.0, 0.0], 1.0)).collect();
        let stamps = resolve_stamps(&mesh, &bvh, &cam, fsize, BrushProjection::Screen, 0, 35.0, &raw);
        let t = Instant::now();
        let region = crate::app::stroke_region(&mesh, &bvh, &cam, fsize, BrushProjection::Screen, 0, 35.0, &stamps);
        engine.stroke_step(&stamps, su, views.view3d.depth_view(), &paint, region);
        wait(&rs);
        t_stroke += t.elapsed().as_secs_f64();
        let t = Instant::now();
        engine.composite();
        wait(&rs);
        t_comp += t.elapsed().as_secs_f64();
        let t = Instant::now();
        views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, &cam, &settings, None);
        wait(&rs);
        t_view += t.elapsed().as_secs_f64();
    }
    // Stroke frames recomposite from the painted layer up: the result must
    // match a full composite exactly.
    let partial: Vec<Vec<u8>> = (0..4).map(|c| read_texture(&rs.device, &rs.queue, engine.final_tex(c))).collect();
    engine.mark_dirty();
    engine.composite();
    for c in 0..4 {
        assert!(read_texture(&rs.device, &rs.queue, engine.final_tex(c)) == partial[c], "{name}: channel {c} differs from a full composite");
    }
    engine.end_stroke();
    let ms = |t: f64| t * 1000.0 / frames as f64;
    println!(
        "  {name}, per frame at {res}: stroke {:.2} ms, composite {:.2} ms, 3D view {:.2} ms",
        ms(t_stroke),
        ms(t_comp),
        ms(t_view)
    );
    }
}

/// Every built-in graph node compiles and renders, fed by noise where it has
/// inputs; the starter graph produces its outputs. Thumbnails go to
/// `target/bake_test/graph/`.
#[test]
#[ignore]
fn graph_nodes_render() {
    use crate::graph::{Graph, Library, Runtime, Value};

    let rs = render_state();
    let mesh = crate::mesh::Primitive::RoundedCube.build();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 256);
    let lib = Library::load(None);
    let mut rt = Runtime::new(&rs.device, &rs.queue);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/graph");
    std::fs::create_dir_all(&dir).unwrap();
    let picture = dir.join("input.png");
    image::save_buffer(&picture, &crate::textures::TEXTURES[0].render(64), 64, 64, image::ExtendedColorType::L8).unwrap();
    let maps = |m: usize| engine.mesh_map(m);

    let half = |b: &[u8]| {
        let h = u16::from_le_bytes([b[0], b[1]]);
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
        let v = if e == 0 { m / 1024.0 * 2f32.powi(-14) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
        if s == 1 { -v } else { v }
    };
    let texture_defs: Vec<_> = lib.defs.iter().filter(|d| !d.shading).collect();
    let mut sheet = image::RgbaImage::new(128 * 6, 128 * texture_defs.len().div_ceil(6) as u32);
    for (k, def) in texture_defs.into_iter().enumerate() {
        let mut g = Graph::new(&def.name);
        g.res = 128;
        let noise = g.add("noise", [0.0; 2]);
        let n = g.add(&def.id, [0.0; 2]);
        for inp in &def.inputs {
            g.connect(noise, n, &inp.name);
        }
        if def.params.iter().any(|p| p.kind == crate::graph::ParamKind::Image) {
            g.node_mut(n).unwrap().params.insert("image".into(), Value::Image(Some(picture.clone())));
        }
        let surface = engine.graph_surface();
        rt.evaluate(&rs.device, &rs.queue, &g, &lib, &maps, Some(&surface), 0, false);
        // Images decode on a worker: render again once they're in.
        rt.wait_images(&rs.device, &rs.queue);
        rt.evaluate(&rs.device, &rs.queue, &g, &lib, &maps, Some(&surface), 0, false);
        assert!(rt.errors.is_empty(), "{}: {:?}", def.id, rt.errors);
        let tex = rt.output(n).unwrap_or_else(|| panic!("{} rendered nothing", def.id));
        let bytes = read_texture(&rs.device, &rs.queue, tex);
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for (i, px) in bytes.chunks(8).enumerate() {
            let c = [0, 1, 2, 3].map(|j| half(&px[j * 2..]));
            assert!(c.iter().all(|v| v.is_finite()), "{}: non-finite output", def.id);
            lo = lo.min(c[0]);
            hi = hi.max(c[0]);
            let (x, y) = ((i % 128) as u32, (i / 128) as u32);
            let u8c = c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8);
            sheet.put_pixel((k % 6) as u32 * 128 + x, (k / 6) as u32 * 128 + y, image::Rgba([u8c[0], u8c[1], u8c[2], 255]));
        }
        println!("  {:<18} red range {lo:.3}..{hi:.3}", def.id);
    }
    sheet.save(dir.join("nodes.png")).unwrap();

    // The starter graph feeds base color and roughness.
    let g = Graph::starter("Starter");
    rt.evaluate(&rs.device, &rs.queue, &g, &lib, &maps, None, 0, false);
    assert!(rt.errors.is_empty(), "{:?}", rt.errors);
    let outs = g.outputs(&lib);
    assert!(rt.output(outs[0].unwrap()).is_some() && rt.output(outs[1].unwrap()).is_some());
    // Nothing changed: nothing re-renders.
    assert!(!rt.evaluate(&rs.device, &rs.queue, &g, &lib, &maps, None, 0, false));

    // Through a fill layer: the composite shows the graph's base color, and
    // a graph's output written into a mask varies across it.
    let mut engine = engine;
    let mut undo = crate::undo::UndoStack::default();
    let fill = crate::engine::FillParams { graph: Some(1), ..Default::default() };
    let idx = engine.add_fill_layer(0, None, "Graph".into(), fill, &mut undo);
    let out = |u: usize| outs[u].and_then(|n| rt.output(n).cloned());
    engine.set_graph_images(idx, [out(0), out(1), out(2), out(3), None, None, None, None], "Starter");
    engine.composite();
    let color = read_texture(&rs.device, &rs.queue, engine.final_tex(0));
    let distinct: std::collections::HashSet<[u8; 3]> = color.chunks(4).map(|p| [p[0], p[1], p[2]]).collect();
    assert!(distinct.len() > 50, "base color shows {} distinct colors", distinct.len());
    engine.add_mask(idx, true, None, &mut undo);
    engine.set_graph_mask(idx, rt.output(outs[1].unwrap()).unwrap());
    let mask = read_texture(&rs.device, &rs.queue, engine.layers[idx].mask.as_ref().unwrap().paint.as_ref().unwrap());
    let (lo, hi) = mask.iter().fold((255u8, 0u8), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    assert!(hi > lo + 40, "mask range {lo}..{hi}");
    // Custom nodes: a valid one compiles; a broken one reports the
    // compiler's message instead of failing the device.
    let user = dir.join("user_nodes");
    let _ = std::fs::remove_dir_all(&user);
    let mut ulib = Library::load(Some(user.clone()));
    let id = ulib.save_user("tint", &crate::graph::template("Tint")).unwrap();
    assert!(rt.compile(&rs.device, ulib.find(&id).unwrap()).is_ok());
    let broken = crate::graph::template("Broken").replace("c.rgb * params.amount", "c.rgb * undefined_thing");
    let id = ulib.save_user("broken", &broken).unwrap();
    let err = rt.compile(&rs.device, ulib.find(&id).unwrap()).unwrap_err();
    assert!(err.contains("undefined_thing"), "{err}");
    // The location reads as a line of the user's file.
    let def = ulib.find(&id).unwrap();
    let want = broken.lines().position(|l| l.contains("undefined_thing")).unwrap() + 1;
    let mapped = def.map_error(&err);
    assert!(mapped.contains(&format!("line {want}:")), "expected line {want} in: {mapped}");
    println!("  broken node reports: {}", err.lines().find(|l| l.contains("undefined_thing")).unwrap_or(""));
    let img = engine.final_tex(0);
    image::save_buffer(dir.join("composited.png"), &color, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
}

/// The ready-made material graphs render cleanly; their base colors go to
/// `target/bake_test/graph/presets.png`.
#[test]
#[ignore]
fn graph_presets_render() {
    use crate::graph::{Library, Runtime, presets::PRESETS};
    let rs = render_state();
    let mesh = crate::mesh::Primitive::RoundedCube.build();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 256);
    let lib = Library::load(None);
    let maps = |m: usize| engine.mesh_map(m);
    let mut sheet = image::RgbaImage::new(256 * PRESETS.len() as u32, 256);
    for (k, p) in PRESETS.iter().enumerate() {
        let mut g = (p.build)();
        g.res = 256;
        let mut rt = Runtime::new(&rs.device, &rs.queue);
        rt.evaluate(&rs.device, &rs.queue, &g, &lib, &maps, None, 0, false);
        assert!(rt.errors.is_empty(), "{}: {:?}", p.name, rt.errors);
        let base = g.outputs(&lib)[0].unwrap();
        let thumb = rt.thumb(base).unwrap();
        let bytes = read_texture(&rs.device, &rs.queue, thumb);
        let img = image::RgbaImage::from_raw(thumb.width, thumb.height, bytes).unwrap();
        image::imageops::overlay(&mut sheet, &img, k as i64 * 256, 0);
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/graph");
    std::fs::create_dir_all(&dir).unwrap();
    sheet.save(dir.join("presets.png")).unwrap();
}

/// Screenshots of the real UI, rendered offscreen by egui_kittest (no
/// window): every workspace, written to `target/bake_test/ui/`.
#[test]
#[ignore]
fn ui_screenshots() {
    use crate::app::{PainterApp, Workspace};
    // A hung frame would otherwise leave the test (and its GPU memory) running.
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_secs(600));
        eprintln!("ui_screenshots: still running after 10 minutes, giving up");
        std::process::exit(101);
    });
    use egui_kittest::kittest::Queryable;
    // The same device request as the app: the adapter's full limits.
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1300.0])
        .with_pixels_per_point(1.0)
        // A screenshot test, not an accessibility audit.
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(8);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();
    // The welcome window opens at startup.
    harness.render().expect("renders").save(dir.join("welcome.png")).unwrap();
    // Its entries light up under the pointer.
    harness.get_by_label_contains("Open project").hover();
    harness.run_steps(2);
    harness.render().expect("renders").save(dir.join("welcome_hover.png")).unwrap();
    harness.state_mut().test_close_welcome();
    harness.run_steps(2);
    harness.state_mut().test_show_seams();
    harness.run_steps(3);
    harness.render().expect("renders").save(dir.join("seams.png")).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    for (name, ws) in [("paint", Workspace::Paint), ("designer", Workspace::Designer), ("shader", Workspace::ShaderMaker)] {
        harness.state_mut().set_workspace(ws);
        harness.run_steps(6);
        harness.render().expect("renders").save(dir.join(format!("{name}.png"))).unwrap();
    }
    // The shelf's plain materials, grouped by type.
    harness.state_mut().set_workspace(Workspace::Paint);
    harness.state_mut().test_shelf_materials();
    harness.run_steps(6);
    harness.render().expect("renders").save(dir.join("shelf_types.png")).unwrap();
    // A graph open on the canvas, and the paint workspace showing its layer.
    harness.state_mut().set_workspace(Workspace::Designer);
    harness.state_mut().test_add_preset(1);
    harness.run_steps(10);
    harness.render().expect("renders").save(dir.join("designer_graph.png")).unwrap();
    // The export window keeps its size over many frames (it used to grow
    // to the full width of the screen).
    harness.state_mut().set_workspace(Workspace::Paint);
    harness.state_mut().test_open_export();
    harness.run_steps(30);
    harness.render().expect("renders").save(dir.join("export.png")).unwrap();
    // HDRI pictures in the Preview tab.
    let ctx = harness.ctx.clone();
    harness.state_mut().test_show_hdris(&ctx);
    harness.run_steps(4);
    harness.render().expect("renders").save(dir.join("hdri.png")).unwrap();
    // The asset library (network: waits for the catalog, then thumbnails).
    let start = std::time::Instant::now();
    while !harness.state_mut().test_open_library() && start.elapsed().as_secs() < 60 {
        harness.run_steps(1);
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let start = std::time::Instant::now();
    while start.elapsed().as_secs() < 8 {
        harness.run_steps(1);
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    harness.render().expect("renders").save(dir.join("library.png")).unwrap();
    // A downloaded material dropped on the mesh.
    harness.state_mut().test_add_downloaded();
    harness.run_steps(10);
    harness.render().expect("renders").save(dir.join("library_layer.png")).unwrap();
    // A smart material saved from the stack and applied again keeps its structure.
    let ctx = harness.ctx.clone();
    let [before, after] = harness.state_mut().test_smart_roundtrip(&ctx);
    println!("  smart material (layers, masks, generators, filters, images, folders): saved {before:?}, applied {after:?}");
    assert_eq!(before, after, "the smart material round-trips");
    harness.run_steps(10);
    harness.render().expect("renders").save(dir.join("smart_roundtrip.png")).unwrap();
    // The path tool: a stitch path in each view, previewed, then applied.
    for (name, in_3d) in [("path_3d", true), ("path_2d", false)] {
        harness.state_mut().test_path_setup(in_3d);
        harness.run_steps(4);
        harness.render().expect("renders").save(dir.join(format!("{name}_preview.png"))).unwrap();
        let status = harness.state_mut().test_path_apply();
        println!("  {name}: {status}");
        assert!(status.starts_with("Painted"), "{status}");
        harness.run_steps(6);
        harness.render().expect("renders").save(dir.join(format!("{name}.png"))).unwrap();
    }
    // A preview shader: Toon on the 3D view, and its graph in the Material Designer.
    harness.state_mut().set_workspace(Workspace::Paint);
    let toon = harness.state_mut().test_preview_preset(0);
    harness.run_steps(6);
    assert_eq!(harness.state_mut().test_preview_error(), None, "the Toon preview shader compiles in the app");
    harness.render().expect("renders").save(dir.join("preview_shader.png")).unwrap();
    harness.state_mut().test_open_graph(toon);
    harness.run_steps(8);
    harness.render().expect("renders").save(dir.join("preview_shader_graph.png")).unwrap();
    // A bake that leaves out AO and edge distance: shelf badges and mask notes.
    harness.state_mut().set_workspace(Workspace::Paint);
    let missing = (1 << 0) | (1 << 5);
    let start = std::time::Instant::now();
    while !harness.state_mut().test_bake_without(&ctx, missing) && start.elapsed().as_secs() < 120 {
        harness.run_steps(1);
    }
    harness.state_mut().test_show_missing();
    harness.run_steps(8);
    harness.render().expect("renders").save(dir.join("missing_maps.png")).unwrap();
    harness.state_mut().test_show_custom();
    harness.run_steps(8);
    harness.render().expect("renders").save(dir.join("bake_custom.png")).unwrap();
    // A mask reading a custom map: the map picker and the short inputs list.
    harness.state_mut().test_custom_mask();
    harness.run_steps(8);
    harness.render().expect("renders").save(dir.join("mask_custom.png")).unwrap();
}

/// Mask filters change what a layer covers: a white mask shows the layer
/// everywhere, Invert hides it, noise breakup eats into it, blur on a flat
/// mask changes nothing.
#[test]
#[ignore]
fn mask_filters_apply() {
    use crate::engine::{FillParams, FilterKind, MaskFilter, MatValues};
    let rs = render_state();
    let mesh = crate::mesh::Primitive::RoundedCube.build();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 256);
    let mut undo = crate::undo::UndoStack::default();
    let fill = FillParams { mat: MatValues { enabled: [true, false, false, false, false, false, false, false], color: [1.0, 0.0, 0.0], ..Default::default() }, ..Default::default() };
    let idx = engine.add_fill_layer(0, None, "Red".into(), fill, &mut undo);
    engine.add_mask(idx, true, None, &mut undo);
    let red = |e: &mut Engine| {
        e.composite();
        let px = read_texture(&rs.device, &rs.queue, e.final_tex(0));
        let red = px.chunks(4).filter(|p| p[0] > 200 && p[1] < 60).count();
        red as f32 / (px.len() / 4) as f32
    };
    let full = red(&mut engine);
    assert!(full > 0.95, "white mask: {full}");
    let set = |e: &mut Engine, filters: Vec<MaskFilter>| {
        e.layers[idx].mask.as_mut().unwrap().filters = filters;
        e.mark_dirty();
    };
    set(&mut engine, vec![MaskFilter::new(FilterKind::Blur)]);
    let blurred = red(&mut engine);
    assert!(blurred > 0.95, "blurred white mask: {blurred}");
    set(&mut engine, vec![MaskFilter::new(FilterKind::Invert)]);
    let inverted = red(&mut engine);
    assert!(inverted < 0.01, "inverted: {inverted}");
    let mut noise = MaskFilter::new(FilterKind::Noise);
    noise.a = 1.0;
    set(&mut engine, vec![noise]);
    let broken = red(&mut engine);
    assert!(broken > 0.05 && broken < 0.9, "noise breakup: {broken}");
    // Switched off, the filter does nothing.
    let mut off = MaskFilter::new(FilterKind::Invert);
    off.enabled = false;
    set(&mut engine, vec![off]);
    assert!(red(&mut engine) > 0.95);
    println!("  red coverage: white {full:.2}, blur {blurred:.2}, invert {inverted:.2}, noise {broken:.2}");

    // Mask layers blend over the base mask.
    use crate::engine::{GenKind, MaskBlend, MaskLayer, MaskSource};
    let stack = |e: &mut Engine, layers: Vec<MaskLayer>| {
        let m = e.layers[idx].mask.as_mut().unwrap();
        m.filters.clear();
        m.layers = layers;
        e.mark_dirty();
    };
    let ml = |source, blend| MaskLayer { source, blend, opacity: 1.0, enabled: true };
    stack(&mut engine, vec![ml(MaskSource::Fill(0.0), MaskBlend::Multiply)]);
    assert!(red(&mut engine) < 0.01, "multiplied by black");
    stack(&mut engine, vec![ml(MaskSource::Fill(1.0), MaskBlend::Subtract)]);
    assert!(red(&mut engine) < 0.01, "white subtracted");
    stack(&mut engine, vec![ml(MaskSource::Fill(0.0), MaskBlend::Normal), ml(MaskSource::Generator(GenKind::Clouds.default_generator()), MaskBlend::Add)]);
    let clouds = red(&mut engine);
    assert!(clouds > 0.05 && clouds < 0.95, "clouds added over black: {clouds}");
    let mut off = ml(MaskSource::Fill(0.0), MaskBlend::Multiply);
    off.enabled = false;
    stack(&mut engine, vec![off]);
    assert!(red(&mut engine) > 0.95, "a switched-off mask layer does nothing");
    println!("  mask layers: clouds over black covers {clouds:.2}");
}

/// Every built-in shading node compiles into a preview shader on the GPU
/// (one small graph each), and every preset renders: images in
/// `target/bake_test/shading/`.
#[test]
#[ignore]
fn preview_shaders_compile_and_render() {
    use crate::graph::{Graph, Library, shading};
    let rs = render_state();
    let mesh = crate::mesh::Primitive::MaterialBall.build();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 1024;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &BakeSettings::default(), res);
    engine.set_maps(maps, report);
    let smart = presets::SMART_MATERIALS.iter().find(|s| s.name == "Painted Steel Worn").expect("smart material");
    crate::app::add_smart_material(&mut engine, &mut crate::undo::UndoStack::default(), smart, 0, None);
    engine.composite();
    let lib = Library::load(None);
    let mut views = ViewRenderer::new(&rs);

    // Each node alone, its output into the Shader Output.
    let mut failures = Vec::new();
    for def in lib.defs.iter().filter(|d| d.shading && d.id != shading::OUTPUT) {
        let mut g = Graph::new(&def.name);
        let n = g.add(&def.id, [0.0, 0.0]);
        let o = g.add(shading::OUTPUT, [200.0, 0.0]);
        g.connect(n, o, "color");
        let compiled = shading::compile(&g, &lib).unwrap_or_else(|e| panic!("{}: {e}", def.name));
        if let Err(e) = views.set_custom_shader(&rs.device, Some(&compiled.code)) {
            failures.push(format!("{}: {e}", def.name));
        }
    }
    assert!(failures.is_empty(), "shading nodes that don't compile:\n{}", failures.join("\n"));

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/shading");
    std::fs::create_dir_all(&dir).unwrap();
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let cam = OrbitCam { dist: 3.2, yaw: 0.5, pitch: 0.3, ..Default::default() };
    let settings = ViewSettings::default();
    let mut shots: Vec<(String, Option<Graph>)> = vec![("Default".into(), None)];
    shots.extend(shading::presets().into_iter().map(|g| (g.name.clone(), Some(g))));
    for (name, graph) in &shots {
        match graph {
            Some(g) => {
                let compiled = shading::compile(g, &lib).unwrap();
                views.set_custom_shader(&rs.device, Some(&compiled.code)).unwrap_or_else(|e| panic!("{name}: {e}"));
                views.set_custom_params(&rs.queue, &shading::param_values(&compiled, g, &lib));
            }
            None => views.set_custom_shader(&rs.device, None).unwrap(),
        }
        views.render_3d(&rs, [640, 640], &[&engine], &env, &gpu_mesh, &cam, &settings, None);
        let img = views.view3d.image();
        let bytes = read_texture(&rs.device, &rs.queue, img);
        let file = dir.join(format!("{}.png", name.replace(' ', "_").replace('+', "and")));
        image::save_buffer(&file, &bytes, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
        println!("  {name} -> {}", file.display());
    }
}

/// Reads a project's mesh (`MP_PROJECT=path.mpp`), reports what's wrong with
/// it (degenerate and flipped UV triangles, overlapping UVs, ...), bakes it
/// with the project's bake settings and writes every map to
/// `target/bake_test/project/`. For diagnosing bake artifacts.
#[test]
#[ignore]
fn project_bake() {
    use glam::Vec2;
    let Ok(path) = std::env::var("MP_PROJECT") else {
        println!("set MP_PROJECT to a .mpp file");
        return;
    };
    let (mesh, manifest) = load_project_mesh(&path);

    // ---- mesh health
    let tris = mesh.indices.len() / 3;
    let (mut degenerate, mut uv_degenerate, mut outside) = (0, 0, 0);
    let mut uv_area = 0.0f64;
    let mut signs = [0usize; 2];
    let res = 2048usize;
    let mut cover = vec![0u16; res * res];
    for t in mesh.indices.chunks_exact(3) {
        let v = [t[0], t[1], t[2]].map(|i| &mesh.vertices[i as usize]);
        let p = v.map(|v| Vec3::from_array(v.pos));
        let uv = v.map(|v| Vec2::from_array(v.uv));
        if (p[1] - p[0]).cross(p[2] - p[0]).length() < 1e-10 {
            degenerate += 1;
        }
        let a = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]);
        uv_area += (a.abs() * 0.5) as f64;
        if a.abs() < 1e-12 {
            uv_degenerate += 1;
        } else {
            signs[(a < 0.0) as usize] += 1;
        }
        if uv.iter().any(|u| u.x < 0.0 || u.y < 0.0 || u.x > 1.0 || u.y > 1.0) {
            outside += 1;
        }
        // Rasterize to count texels covered more than once (overlapping UVs).
        let px = uv.map(|u| u * res as f32);
        let lo = px[0].min(px[1]).min(px[2]).max(Vec2::ZERO);
        let hi = px[0].max(px[1]).max(px[2]).min(Vec2::splat(res as f32 - 1.0));
        if lo.x > hi.x || lo.y > hi.y {
            continue;
        }
        for y in lo.y as usize..=hi.y as usize {
            for x in lo.x as usize..=hi.x as usize {
                let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let e = |a: Vec2, b: Vec2| (b - a).perp_dot(q - a);
                let (w0, w1, w2) = (e(px[1], px[2]), e(px[2], px[0]), e(px[0], px[1]));
                if (w0 > 0.0 && w1 > 0.0 && w2 > 0.0) || (w0 < 0.0 && w1 < 0.0 && w2 < 0.0) {
                    cover[y * res + x] = cover[y * res + x].saturating_add(1);
                }
            }
        }
    }
    let flipped = signs[0].min(signs[1]);
    let covered = cover.iter().filter(|&&c| c > 0).count();
    let overlapped = cover.iter().filter(|&&c| c > 1).count();
    // Seams: vertices sharing a position but not a UV.
    let mut by_pos: std::collections::HashMap<[u32; 3], Vec<[u32; 2]>> = Default::default();
    for v in &mesh.vertices {
        by_pos.entry(v.pos.map(f32::to_bits)).or_default().push(v.uv.map(f32::to_bits));
    }
    let seam_verts = by_pos.values().filter(|uvs| uvs.iter().any(|u| *u != uvs[0])).count();
    println!("  mesh: {tris} tris, {} verts ({} unique positions, {seam_verts} on UV seams)", mesh.vertices.len(), by_pos.len());
    println!("  degenerate tris: {degenerate} (3D), {uv_degenerate} (UV); flipped UV tris: {flipped} of {}; tris with UVs outside 0-1: {outside}", signs[0] + signs[1]);
    println!(
        "  UV area used: {:.1}%; texels covered {:.1}%, of which overlapping {:.2}% ({overlapped} texels at {res}^2)",
        uv_area * 100.0,
        covered as f64 / (res * res) as f64 * 100.0,
        overlapped as f64 / covered.max(1) as f64 * 100.0
    );
    let ov: Vec<u8> = cover.iter().map(|&c| match c {
        0 => 0,
        1 => 90,
        _ => 255,
    }).collect();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/project");
    std::fs::create_dir_all(&dir).unwrap();
    image::save_buffer(dir.join("uv_coverage.png"), &ov, res as u32, res as u32, image::ExtendedColorType::L8).unwrap();

    // ---- bake with the project's settings
    let bv = &manifest["bake"];
    let mut settings = BakeSettings::default();
    if let Some(q) = bv["quality"].as_str().and_then(|q| crate::bake::Quality::ALL.into_iter().find(|x| format!("{x:?}") == q)) {
        settings.apply_quality(q);
    }
    let fl = |k: &str, d: f32| bv[k].as_f64().map_or(d, |v| v as f32);
    settings.ao_distance = fl("ao_distance", settings.ao_distance);
    settings.cavity_distance = fl("cavity_distance", settings.cavity_distance);
    settings.thickness_distance = fl("thickness_distance", settings.thickness_distance);
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let bake_res: u32 = std::env::var("MP_BAKE_RES").ok().and_then(|r| r.parse().ok()).unwrap_or(2048);
    let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &settings, bake_res);
    let packed: Vec<Vec<u8>> = maps.maps.iter().map(|t| read_texture(&rs.device, &rs.queue, t)).collect();
    let fmt: Vec<_> = maps.maps.iter().map(|t| t.format).collect();
    for mi in MAPS.iter() {
        let (bytes, f) = (&packed[mi.tex], fmt[mi.tex]);
        let px = |i: usize| -> [f32; 4] {
            match f {
                wgpu::TextureFormat::Rgba16Float => {
                    let b = &bytes[i * 8..i * 8 + 8];
                    [0, 1, 2, 3].map(|k| crate::gpu::f16_to_f32(u16::from_le_bytes([b[k * 2], b[k * 2 + 1]])))
                }
                _ => [0, 1, 2, 3].map(|k| bytes[i * 4 + k] as f32 / 255.0),
            }
        };
        let n = (bake_res * bake_res) as usize;
        let img: Vec<u8> = (0..n).map(|i| (px(i)[mi.comp].clamp(0.0, 1.0) * 255.0) as u8).collect();
        let name = mi.name.to_lowercase().replace(' ', "_");
        image::save_buffer(dir.join(format!("map_{name}.png")), &img, bake_res, bake_res, image::ExtendedColorType::L8).unwrap();
    }
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), bake_res);
    engine.set_maps(maps, report);
    engine.composite();
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let center = (mesh.bounds_min + mesh.bounds_max) * 0.5;
    for (cname, yaw) in [("front", 0.0f32), ("back", std::f32::consts::PI), ("side", 1.3)] {
        let cam = OrbitCam { target: center, dist: 3.0, yaw, pitch: 0.15, ..Default::default() };
        for mname in ["Ambient Occlusion", "Curvature", "Normal", "Cavity", "Edge Distance", "Thickness"] {
            let mode = ViewMode::all().into_iter().find(|v| v.name() == mname).unwrap_or(ViewMode::Material);
            views.render_3d(&rs, [900, 900], &[&engine], &env, &gpu_mesh, &cam, &ViewSettings { mode, ..Default::default() }, None);
            let img = views.view3d.image();
            let bytes = read_texture(&rs.device, &rs.queue, img);
            let file = dir.join(format!("view_{cname}_{}.png", mname.to_lowercase().replace(' ', "_")));
            image::save_buffer(&file, &bytes, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
        }
    }
    println!("  wrote {}", dir.display());
}

/// Custom bake maps, as many as a project wants: eight fluid flows from
/// different directions next to one of each other kind (twelve maps, three
/// textures). Each bakes something plausible, flows from opposite
/// directions differ, a mask reads one of the later maps by id, and the views
/// show them by id. Images in `target/bake_test/custom/`.
/// `MP_PREVIEW_MESH=path` bakes that mesh instead of the material ball.
#[test]
#[ignore]
fn custom_maps_bake() {
    use crate::bake::CustomKind;
    use crate::engine::{CustomInput, FillParams, GenKind, MatValues};
    let mesh = match std::env::var("MP_PREVIEW_MESH") {
        Ok(path) => Mesh::load_file(Path::new(&path)).unwrap_or_else(|e| panic!("{path}: {e}")),
        Err(_) => crate::mesh::Primitive::MaterialBall.build(),
    };
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 512;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/custom");
    std::fs::create_dir_all(&dir).unwrap();
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let center = (mesh.bounds_min + mesh.bounds_max) * 0.5;

    let mut settings = BakeSettings::default();
    settings.apply_quality(crate::bake::Quality::Draft);
    // Eight fluid flows: from above, then from seven directions around and below.
    for (k, (az, el)) in [(0.0, 90.0), (0.0, 30.0), (90.0, 30.0), (180.0, 30.0), (270.0, 30.0), (45.0, 0.0), (225.0, 0.0), (0.0, -90.0)].into_iter().enumerate() {
        let i = settings.add_custom(CustomKind::Flow);
        let c = &mut settings.custom[i];
        (c.azimuth, c.elevation) = (az, el);
        c.name = format!("Rain {}", k + 1);
    }
    for kind in [CustomKind::Exposure, CustomKind::Deposit, CustomKind::Contact, CustomKind::Point] {
        let i = settings.add_custom(kind);
        if kind == CustomKind::Point {
            settings.custom[i].point = [mesh.bounds_max.x, center.y, mesh.bounds_max.z];
        }
    }
    let ids: Vec<u32> = settings.custom.iter().map(|c| c.id).collect();
    assert_eq!(ids.len(), 12);
    assert_eq!(ids.iter().collect::<std::collections::HashSet<_>>().len(), 12, "ids are unique");

    let start = std::time::Instant::now();
    let (baked, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &settings, res);
    println!("  12 custom maps at {res}²: {:.2}s", start.elapsed().as_secs_f32());
    assert_eq!(report.custom, ids, "every map baked, in order");
    assert_eq!(baked.custom.len(), 3, "four maps a texture");

    // Every map, from its texture channel.
    let textures: Vec<Vec<[f32; 4]>> = baked
        .custom
        .iter()
        .map(|t| {
            read_texture(&rs.device, &rs.queue, t)
                .chunks_exact(8)
                .map(|b| [0, 1, 2, 3].map(|k| crate::gpu::f16_to_f32(u16::from_le_bytes([b[k * 2], b[k * 2 + 1]]))))
                .collect()
        })
        .collect();
    let values = |i: usize| -> Vec<f32> { textures[i / 4].iter().map(|t| t[i % 4]).collect() };
    for (i, c) in settings.custom.iter().enumerate() {
        let v = values(i);
        let max = v.iter().copied().fold(0.0f32, f32::max);
        let lit = v.iter().filter(|&&x| x > 0.02).count() as f32 / v.len() as f32;
        println!("    {:>2} {:<22} max {max:.2}, {:.1}% lit", i + 1, c.name, lit * 100.0);
        assert!(max > 0.3, "{} reaches bright values (max {max})", c.name);
        assert!(lit < 0.98, "{} isn't uniformly lit ({lit})", c.name);
    }
    // Rain from above and fluid from below wet different places.
    let (above, below) = (values(0), values(7));
    let differ = above.iter().zip(&below).filter(|(a, b)| (*a - *b).abs() > 0.2).count() as f32 / above.len() as f32;
    println!("    above vs below differ on {:.0}%", differ * 100.0);
    assert!(differ > 0.05, "flows from opposite directions differ");

    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    engine.set_maps(baked, report);
    // A red fill masked by the eleventh map (Contact, in the third texture).
    let contact = ids[10];
    let mut undo = crate::undo::UndoStack::default();
    let fill = FillParams { mat: MatValues { color: [0.8, 0.1, 0.05], ..Default::default() }, ..Default::default() };
    let idx = engine.add_fill_layer(0, None, "Custom".into(), fill, &mut undo);
    let mut g = GenKind::CustomMap.default_generator();
    g.custom[0] = CustomInput { id: contact, weight: 1.0 };
    engine.add_mask(idx, true, Some(g), &mut undo);
    assert!(engine.missing_custom(&g).is_empty(), "the mask's map was baked");
    let mut gone = g;
    gone.custom[0].id = 999;
    assert_eq!(engine.missing_custom(&gone), vec![999], "a removed map is reported missing");
    engine.composite();
    let px = read_texture(&rs.device, &rs.queue, engine.final_tex(0));
    let red = px.chunks(4).filter(|p| p[0] > 150 && p[1] < 90).count() as f32 / (px.len() / 4) as f32;
    println!("    contact mask covers {:.1}% in red", red * 100.0);
    assert!(red > 0.002 && red < 0.6, "the mask reads the eleventh map ({red})");

    let mut modes: Vec<(String, ViewMode)> = vec![("material".into(), ViewMode::Material)];
    for c in &settings.custom {
        modes.push((c.name.to_lowercase().replace(' ', "_"), ViewMode::Custom(c.id)));
    }
    let cam = OrbitCam { target: center, dist: 3.2, yaw: 0.35, pitch: 0.25, ..Default::default() };
    let mut sheet = image::RgbaImage::new(4 * 300, 4 * 300);
    for (k, (mname, mode)) in modes.iter().enumerate() {
        views.render_3d(&rs, [600, 600], &[&engine], &env, &gpu_mesh, &cam, &ViewSettings { mode: *mode, ..Default::default() }, None);
        let img = views.view3d.image();
        let px = read_texture(&rs.device, &rs.queue, img);
        image::save_buffer(dir.join(format!("many_{k:02}_{mname}.png")), &px, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
        let small = image::imageops::resize(&image::RgbaImage::from_raw(img.width, img.height, px).unwrap(), 300, 300, image::imageops::FilterType::Triangle);
        image::imageops::replace(&mut sheet, &small, (k as i64 % 4) * 300, (k as i64 / 4) * 300);
    }
    sheet.save(dir.join("many_sheet.png")).unwrap();
    println!("  wrote {}", dir.display());
}

/// The live bake preview: adding custom maps bakes a quick preview, then a
/// sharper one (no restarts while nothing changes), a settings change bakes
/// again, and
/// closing the bake window ends it. Waits are time-bounded so a regression fails
/// instead of hanging.
#[test]
#[ignore]
fn live_bake_preview() {
    use crate::app::PainterApp;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1300.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_welcome();
    // A full bake first (leaving AO out), as when tuning an existing bake.
    let ctx = harness.ctx.clone();
    let mut frames = 0;
    while !harness.state_mut().test_bake_without(&ctx, 1) {
        harness.run_steps(1);
        frames += 1;
        assert!(frames < 2000, "the full bake finishes");
    }
    println!("  full bake after {frames} frames");
    harness.state_mut().test_show_custom();
    let wait = |harness: &mut egui_kittest::Harness<'_, PainterApp>, what: &str| {
        // Bounded by time: the sharpest preview step takes seconds, however
        // fast offscreen frames go.
        let start = std::time::Instant::now();
        let mut frames = 0;
        while start.elapsed().as_secs() < 60 {
            if harness.state().test_preview_shown() {
                println!("  {what}: preview after {frames} frames ({:.1}s), {} starts", start.elapsed().as_secs_f32(), harness.state().test_preview_starts());
                return;
            }
            harness.run_steps(1);
            frames += 1;
        }
        panic!("{what}: no preview after 60 s ({} starts)", harness.state().test_preview_starts());
    };
    wait(&mut harness, "custom maps added");
    let starts = harness.state().test_preview_starts();
    assert!(starts <= 4, "one preparation, a quick preview and two sharper ones ({starts} starts)");
    harness.run_steps(20);
    assert_eq!(harness.state().test_preview_starts(), starts, "no restarts while nothing changes");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();
    harness.render().expect("renders").save(dir.join("bake_live_preview.png")).unwrap();

    // Dragging the gizmo's handle sideways tips the fluid's direction away
    // from straight above, and the preview follows.
    let before = harness.state().test_custom(0).unwrap();
    let from = harness.state().test_gizmo_handle().expect("the flow gizmo is on screen");
    let to = from + egui::vec2(160.0, 40.0);
    let pointer = |harness: &mut egui_kittest::Harness<'_, PainterApp>, event: egui::Event| {
        harness.input_mut().events.push(event);
        harness.run_steps(1);
    };
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    pointer(&mut harness, egui::Event::PointerMoved(from));
    pointer(&mut harness, button(from, true));
    for i in 1..=8 {
        pointer(&mut harness, egui::Event::PointerMoved(from + (to - from) * (i as f32 / 8.0)));
    }
    pointer(&mut harness, button(to, false));
    let after = harness.state().test_custom(0).unwrap();
    println!("  gizmo drag: elevation {:.1} -> {:.1}, compass {:.1} -> {:.1}", before.elevation, after.elevation, before.azimuth, after.azimuth);
    assert!(after.elevation < before.elevation - 5.0, "dragging the handle tipped the direction");
    wait(&mut harness, "direction dragged");
    harness.render().expect("renders").save(dir.join("bake_live_gizmo.png")).unwrap();

    harness.state_mut().test_set_bake_window(false);
    harness.run_steps(2);
    assert!(harness.state().test_preview_ended(), "closing the bake window ends the preview");
}

/// Seams in custom maps: the live preview's quick (512²) and refined
/// (1024²) bakes and a full bake of the same Wind Deposits setup, rendered close up on the material ball's
/// base. Images in `target/bake_test/custom/seams_*.png`.
#[test]
#[ignore]
fn custom_map_seams() {
    use crate::bake::CustomKind;
    // MP_PROJECT=path.mpp: a real mesh, usually cut into many UV islands.
    let mesh = match std::env::var("MP_PROJECT") {
        Ok(path) => load_project_mesh(&path).0,
        Err(_) => crate::mesh::Primitive::MaterialBall.build(),
    };
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/custom");
    std::fs::create_dir_all(&dir).unwrap();
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let mut full = BakeSettings::default();
    full.apply_quality(crate::bake::Quality::Ultra);
    let i = full.add_custom(CustomKind::Deposit);
    let c = &mut full.custom[i];
    (c.azimuth, c.spread, c.distance) = (60.0, 50.0, 0.6);
    full.add_custom(CustomKind::Flow);
    let ids: Vec<u32> = full.custom.iter().map(|c| c.id).collect();
    let center = (mesh.bounds_min + mesh.bounds_max) * 0.5;
    for (name, settings, res) in [("preview", full.preview(), 512), ("refined", full.preview(), 1024), ("full", full.clone(), 2048)] {
        let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &settings, res);
        seam_report(&rs, &mesh, &maps.maps, res, name);
        let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 2048);
        engine.set_maps(maps, report);
        engine.composite();
        for (cname, yaw, pitch) in [("right", 0.9f32, 0.35f32), ("left", -0.6, 0.35)] {
            let cam = OrbitCam { target: center - Vec3::Y * 0.4, dist: 2.2, yaw, pitch, ..Default::default() };
            for (slot, map) in [(0, "deposit"), (1, "flow")] {
                views.render_3d(&rs, [900, 700], &[&engine], &env, &gpu_mesh, &cam, &ViewSettings { mode: ViewMode::Custom(ids[slot]), ..Default::default() }, None);
                let img = views.view3d.image();
                let px = read_texture(&rs.device, &rs.queue, img);
                image::save_buffer(dir.join(format!("seams_{map}_{name}_{cname}.png")), &px, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
            }
        }
    }
}

/// A project file's mesh and its manifest (for tests that bake a real project).
fn load_project_mesh(path: &str) -> (Mesh, serde_json::Value) {
    let data = std::fs::read(&path).expect("project file");
    let u64_at = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().unwrap()) as usize;
    let len = u64_at(8);
    let manifest: serde_json::Value = serde_json::from_slice(&data[16..16 + len]).unwrap();
    let mut at = 16 + len;
    let count = u64_at(at);
    at += 8;
    let mut blobs = Vec::new();
    for _ in 0..count {
        let n = u64_at(at);
        blobs.push(lz4_flex::decompress_size_prepended(&data[at + 8..at + 8 + n]).unwrap());
        at += 8 + n;
    }
    let m = &manifest["mesh"];
    let blob = |k: &str| &blobs[m[k].as_u64().unwrap() as usize];
    let vertices: Vec<crate::mesh::Vertex> = bytemuck::pod_collect_to_vec(blob("vertices"));
    let indices: Vec<u32> = bytemuck::pod_collect_to_vec(blob("indices"));
    let c: Vec<f32> = m["center"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let mesh = Mesh::from_saved("project".into(), vertices, indices, Vec3::new(c[0], c[1], c[2]), m["scale"].as_f64().unwrap() as f32);

    (mesh, manifest)
}

/// How much each scalar map jumps across UV seams: along every seam edge,
/// the value just inside the island on one side against the other side
/// (the same surface point), next to how much it changes between two texels
/// inside one island. A map without seams has both about equal.
fn seam_report(rs: &egui_wgpu::RenderState, mesh: &Mesh, maps: &[crate::gpu::Tex], res: u32, name: &str) {
    use crate::engine::MapKind;
    use glam::Vec2;
    let planes: Vec<Vec<[f32; 4]>> = maps
        .iter()
        .map(|t| {
            let bytes = read_texture(&rs.device, &rs.queue, t);
            match t.format {
                wgpu::TextureFormat::Rgba16Float => bytes
                    .chunks_exact(8)
                    .map(|b| [0, 1, 2, 3].map(|k| crate::gpu::f16_to_f32(u16::from_le_bytes([b[k * 2], b[k * 2 + 1]]))))
                    .collect(),
                _ => bytes.chunks_exact(4).map(|b| [0, 1, 2, 3].map(|k| b[k] as f32 / 255.0)).collect(),
            }
        })
        .collect();
    let at = |plane: &[[f32; 4]], comp: usize, uv: Vec2| -> f32 {
        let x = ((uv.x * res as f32) as i32).clamp(0, res as i32 - 1) as usize;
        let y = ((uv.y * res as f32) as i32).clamp(0, res as i32 - 1) as usize;
        plane[y * res as usize + x][comp]
    };
    // Edges by their two (quantized) end positions, with the UVs each
    // triangle gives them and the triangle's UV centroid.
    let key = |p: [f32; 3]| (Vec3::from_array(p) * 1e4).round().as_ivec3().to_array();
    let mut edges: std::collections::HashMap<([i32; 3], [i32; 3]), Vec<(Vec2, Vec2, Vec2)>> = Default::default();
    for t in mesh.indices.chunks_exact(3) {
        let v = [t[0], t[1], t[2]].map(|i| &mesh.vertices[i as usize]);
        let centroid = (Vec2::from_array(v[0].uv) + Vec2::from_array(v[1].uv) + Vec2::from_array(v[2].uv)) / 3.0;
        for k in 0..3 {
            let (a, b) = (v[k], v[(k + 1) % 3]);
            let (ka, kb) = (key(a.pos), key(b.pos));
            let (ua, ub) = (Vec2::from_array(a.uv), Vec2::from_array(b.uv));
            let entry = if ka <= kb { ((ka, kb), (ua, ub)) } else { ((kb, ka), (ub, ua)) };
            edges.entry(entry.0).or_default().push((entry.1.0, entry.1.1, centroid));
        }
    }
    let texel = 1.0 / res as f32;
    let mut samples: Vec<(Vec2, Vec2, Vec2)> = Vec::new(); // side A, side B, A further in
    for list in edges.values() {
        if list.len() != 2 {
            continue;
        }
        let ((a0, a1, ca), (b0, b1, cb)) = (list[0], list[1]);
        if a0.distance(b0) < texel && a1.distance(b1) < texel {
            continue; // not a seam
        }
        if a0.distance(a1) < 4.0 * texel || b0.distance(b1) < 4.0 * texel {
            continue; // too short to sample
        }
        for t in [0.3f32, 0.5, 0.7] {
            let (pa, pb) = (a0.lerp(a1, t), b0.lerp(b1, t));
            let ina = (ca - pa).normalize_or_zero();
            let inb = (cb - pb).normalize_or_zero();
            samples.push((pa + ina * 2.0 * texel, pb + inb * 2.0 * texel, pa + ina * 4.0 * texel));
        }
    }
    println!("  {name}: {} seam samples at {res}^2; mean |jump| across seams vs between texels inside an island:", samples.len());
    for m in MAPS.iter().filter(|m| m.kind == MapKind::Scalar) {
        let plane = &planes[m.tex];
        let (mut across, mut inside) = (0.0f64, 0.0f64);
        for &(a, b, a2) in &samples {
            across += (at(plane, m.comp, a) - at(plane, m.comp, b)).abs() as f64;
            inside += (at(plane, m.comp, a) - at(plane, m.comp, a2)).abs() as f64;
        }
        let n = samples.len().max(1) as f64;
        println!("    {:<18} across {:.4}  inside {:.4}  ratio {:.1}", m.name, across / n, inside / n, across / inside.max(1e-9));
    }
}

/// Close-ups of the material ball's base with UV seams drawn over the
/// custom maps and AO, to see whether lines in a map sit on the seams.
/// Images in `target/bake_test/custom/closeup_*.png`.
#[test]
#[ignore]
fn custom_map_closeups() {
    use crate::bake::CustomKind;
    let mesh = crate::mesh::Primitive::MaterialBall.build();
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/custom");
    std::fs::create_dir_all(&dir).unwrap();
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let mut s = BakeSettings::default();
    s.apply_quality(crate::bake::Quality::Standard);
    let i = s.add_custom(CustomKind::Deposit);
    let d = &mut s.custom[i];
    (d.azimuth, d.spread, d.distance) = (270.0, 50.0, 0.6);
    s.add_custom(CustomKind::Flow);
    s.add_custom(CustomKind::Exposure);
    let ids: Vec<u32> = s.custom.iter().map(|c| c.id).collect();
    let (maps, report, low_pos) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &s, 2048);
    // The flow map (second channel of the first custom texture) and the island mask, in UV space.
    let f = read_texture(&rs.device, &rs.queue, &maps.custom[0]);
    let flow: Vec<u8> = f.chunks_exact(8).map(|b| (crate::gpu::f16_to_f32(u16::from_le_bytes([b[2], b[3]])).clamp(0.0, 1.0) * 255.0) as u8).collect();
    image::save_buffer(dir.join("uv_flow.png"), &flow, 2048, 2048, image::ExtendedColorType::L8).unwrap();
    let lp = read_texture(&rs.device, &rs.queue, &low_pos);
    let mask: Vec<u8> = lp.chunks_exact(16).map(|b| (f32::from_le_bytes([b[12], b[13], b[14], b[15]]).clamp(0.0, 1.0) * 255.0) as u8).collect();
    image::save_buffer(dir.join("uv_islands.png"), &mask, 2048, 2048, image::ExtendedColorType::L8).unwrap();
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 2048);
    engine.set_maps(maps, report);
    engine.composite();
    let base = Vec3::new(mesh.bounds_max.x * 0.8, mesh.bounds_min.y + (mesh.bounds_max.y - mesh.bounds_min.y) * 0.2, mesh.bounds_max.z * 0.8);
    let cam = OrbitCam { target: base, dist: 1.1, yaw: 0.75, pitch: 0.45, ..Default::default() };
    for (name, mode) in [
        ("deposit", ViewMode::Custom(ids[0])),
        ("flow", ViewMode::Custom(ids[1])),
        ("exposure", ViewMode::Custom(ids[2])),
        ("ao", map_mode("Ambient Occlusion")),
        ("sky", map_mode("Sky Exposure")),
    ] {
        for seams in [false, true] {
            let settings = ViewSettings { mode, show_seams_3d: seams, ..Default::default() };
            views.render_3d(&rs, [800, 800], &[&engine], &env, &gpu_mesh, &cam, &settings, None);
            let img = views.view3d.image();
            let px = read_texture(&rs.device, &rs.queue, img);
            let file = dir.join(format!("closeup_{name}{}.png", if seams { "_seams" } else { "" }));
            image::save_buffer(&file, &px, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
        }
    }
}

/// Layer thumbnails show what the layer and its mask really do: a fill's
/// color, a mask that inverts or breaks up with noise, a painted mask, and
/// they follow changes. Images in `target/bake_test/thumbs/`.
#[test]
#[ignore]
fn layer_thumbnails() {
    use crate::engine::{FillParams, FilterKind, GenKind, MaskFilter, MatValues};
    let rs = render_state();
    let mesh = crate::mesh::Primitive::MaterialBall.build();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 512);
    let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &BakeSettings::default(), 512);
    engine.set_maps(maps, report);
    let mut undo = crate::undo::UndoStack::default();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/thumbs");
    std::fs::create_dir_all(&dir).unwrap();
    let stats = |engine: &Engine, tex: &crate::gpu::Tex, name: &str| -> (f32, f32, [f32; 3]) {
        let px = read_texture(&rs.device, &rs.queue, tex);
        image::save_buffer(dir.join(format!("{name}.png")), &px, tex.width, tex.height, image::ExtendedColorType::Rgba8).unwrap();
        let n = (px.len() / 4) as f32;
        let lum: Vec<f32> = px.chunks(4).map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / (3.0 * 255.0)).collect();
        let mean = lum.iter().sum::<f32>() / n;
        let var = lum.iter().map(|l| (l - mean) * (l - mean)).sum::<f32>() / n;
        let rgb = [0, 1, 2].map(|k| px.chunks(4).map(|p| p[k] as f32 / 255.0).sum::<f32>() / n);
        let _ = engine;
        (mean, var.sqrt(), rgb)
    };

    // A red fill with color variation, masked by edge wear.
    let fill = FillParams { mat: MatValues { color: [0.8, 0.1, 0.05], ..Default::default() }, color_var: 0.4, ..Default::default() };
    let idx = engine.add_fill_layer(0, None, "Red".into(), fill, &mut undo);
    engine.add_mask(idx, true, Some(GenKind::EdgeWear.default_generator()), &mut undo);
    let id = engine.layers[idx].id;
    engine.composite();
    let (content, mask) = engine.thumb_textures(id);
    let (_, spread, rgb) = stats(&engine, content.expect("fill thumbnail"), "fill_content");
    println!("  fill: rgb {rgb:?}, spread {spread:.3}");
    assert!(rgb[0] > rgb[1] * 2.0 && rgb[0] > rgb[2] * 2.0, "the fill thumbnail is red: {rgb:?}");
    assert!(spread > 0.01, "color variation shows ({spread})");
    let (wear, wear_spread, _) = stats(&engine, mask.expect("mask thumbnail"), "mask_edge_wear");
    println!("  edge wear mask: mean {wear:.3}, spread {wear_spread:.3}");
    assert!(wear > 0.01 && wear < 0.6 && wear_spread > 0.05, "edge wear covers the edges, not everything");

    // An Invert filter flips it.
    engine.layers[idx].mask.as_mut().unwrap().filters = vec![MaskFilter::new(FilterKind::Invert)];
    engine.mark_dirty();
    engine.composite();
    let (inverted, _, _) = stats(&engine, engine.thumb_textures(id).1.unwrap(), "mask_inverted");
    // Off the islands both are the same dark gray (0.16); on them they sum to
    // white. The fill thumbnail's alpha says how much is on them.
    let covered = {
        let px = read_texture(&rs.device, &rs.queue, engine.thumb_textures(id).0.unwrap());
        px.chunks(4).map(|p| p[3] as f32 / 255.0).sum::<f32>() / (px.len() / 4) as f32
    };
    let expected = covered + 2.0 * 0.16 * (1.0 - covered);
    println!("  inverted: mean {inverted:.3}; islands cover {:.0}%", covered * 100.0);
    assert!((wear + inverted - expected).abs() < 0.05, "inverting the mask inverts its thumbnail ({wear:.3} + {inverted:.3}, expected {expected:.3})");

    // A new fill color shows.
    if let crate::engine::Content::Fill(f) = &mut engine.layers[idx].content {
        f.mat.color = [0.05, 0.2, 0.9];
    }
    engine.mark_dirty();
    engine.composite();
    let (_, _, blue) = stats(&engine, engine.thumb_textures(id).0.unwrap(), "fill_blue");
    assert!(blue[2] > blue[0] * 2.0, "the thumbnail follows the fill's color: {blue:?}");
}

/// What darkens crevices in the 3D view: the same gray material ball with
/// the baked AO at full and at the default view strength, without AO, and
/// without the key light.
/// Images in `target/bake_test/viewport/`.
#[test]
#[ignore]
fn viewport_crevices() {
    use crate::engine::{FillParams, MatValues};
    let mesh = crate::mesh::Primitive::MaterialBall.build();
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/viewport");
    std::fs::create_dir_all(&dir).unwrap();
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let mut views = ViewRenderer::new(&rs);
    let center = (mesh.bounds_min + mesh.bounds_max) * 0.5;
    let cam = OrbitCam { target: center - Vec3::Y * 0.3, dist: 2.4, yaw: 0.5, pitch: 0.3, ..Default::default() };
    let make = |baked: bool| {
        let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 1024);
        if baked {
            let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &BakeSettings::default(), 1024);
            engine.set_maps(maps, report);
        }
        let fill = FillParams { mat: MatValues { color: [0.7, 0.7, 0.7], rough: 0.5, ..Default::default() }, ..Default::default() };
        engine.add_fill_layer(0, None, "Gray".into(), fill, &mut crate::undo::UndoStack::default());
        engine.composite();
        engine
    };
    let (baked, plain) = (make(true), make(false));
    for (name, engine, key, ao) in [
        ("baked_full", &baked, true, 1.0),
        ("baked_default", &baked, true, ViewSettings::default().ao_strength),
        ("noao", &plain, true, 1.0),
        ("baked_nokey", &baked, false, 1.0),
    ] {
        let mut s = ViewSettings::default();
        s.key.on = key;
        s.ao_strength = ao;
        views.render_3d(&rs, [900, 900], &[engine], &env, &gpu_mesh, &cam, &s, None);
        let img = views.view3d.image();
        let px = read_texture(&rs.device, &rs.queue, img);
        let mean = px.chunks(4).map(|p| p[0] as f32).sum::<f32>() / (px.len() / 4) as f32;
        println!("  {name}: mean {mean:.1}");
        image::save_buffer(dir.join(format!("{name}.png")), &px, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
    }
}

/// Opening Substance 3D Painter projects of your own (`MP_SPP=a.spp;b.spp`): the flattened
/// result as a visible paint layer, the rebuilt stack hidden next to it, the report up.
/// Screenshots in `target/bake_test/spp/`. Nothing runs without the variable (no Painter file
/// ships with the tests; `spp_import`'s unit tests use a synthetic one).
#[test]
#[ignore]
fn open_spp_projects() {
    use crate::app::PainterApp;
    let Ok(paths) = std::env::var("MP_SPP") else {
        println!("set MP_SPP to .spp files of your own");
        return;
    };
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_welcome();
    // MP_PREFS: a preferences.json to run with (bake quality, default size) instead of the defaults.
    if let Some(json) = std::env::var("MP_PREFS").ok().and_then(|p| std::fs::read_to_string(p).ok()) {
        harness.state_mut().test_user_prefs(&json);
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/spp");
    std::fs::create_dir_all(&dir).unwrap();
    for (k, path) in paths.split(';').filter(|p| !p.is_empty()).enumerate() {
        let ctx = harness.ctx.clone();
        harness.state_mut().test_open_spp(Path::new(path), &ctx);
        let start = std::time::Instant::now();
        while !harness.state().test_spp_done() && start.elapsed().as_secs() < 120 {
            harness.run_steps(1);
        }
        assert!(harness.state().test_spp_done(), "{path}: the import finished");
        let layers = harness.state().test_layers();
        println!("  {path}:");
        for (name, kind, visible) in &layers {
            println!("    {kind:<12} {} {name}", if *visible { "shown " } else { "hidden" });
        }
        let flat = layers.iter().find(|(n, ..)| n == "Painter result (flattened)").expect("the flattened layer");
        assert_eq!((flat.1, flat.2), ("paint", true), "the flattened result is a visible paint layer");
        if let Some(folder) = layers.iter().find(|(n, ..)| n == "Painter layers (rebuilt)") {
            assert!(!folder.2, "the rebuilt stack starts hidden");
        }
        // Every texture set came in, each with its flattened result.
        let sets = harness.state().test_sets();
        for (name, res, layers) in &sets {
            println!("    set {name}: {res}², {} layers", layers.len());
            assert!(layers.iter().any(|l| l == "Painter result (flattened)"), "{name} has its flattened layer");
        }
        // Let the bakes land (every set's, one after another), then picture it with the report.
        let mut steps = 0;
        while harness.state().test_baking() && steps < 20_000 {
            harness.run_steps(1);
            steps += 1;
        }
        assert!(!harness.state().test_baking(), "{path}: the bakes finished");
        harness.run_steps(2);
        for (name, parts) in harness.state().test_vram() {
            let total: u64 = parts.iter().map(|p| p.1).sum();
            println!("    vram {name}: {total} MB {parts:?}");
        }
        harness.render().expect("renders").save(dir.join(format!("spp_{k}.png"))).unwrap();
        // How close the rebuilt stack alone comes to Painter's own result.
        for (name, diff) in harness.state_mut().test_spp_compare(&dir) {
            println!("    rebuilt vs Painter, {name}: base color {:.3}, roughness {:.3}, metallic {:.3}", diff[0], diff[1], diff[2]);
        }
        if std::env::var("MP_SPP_QUICK").is_ok() {
            continue;
        }
        // The path tracer reads every set.
        harness.state_mut().test_ray_trace(true);
        harness.run_steps(8);
        harness.render().expect("renders").save(dir.join(format!("spp_{k}_raytraced.png"))).unwrap();
        harness.state_mut().test_ray_trace(false);
        // Saved and opened again, every set keeps its size and layers.
        let ctx = harness.ctx.clone();
        let project = dir.join(format!("spp_{k}.mpp"));
        harness.state_mut().test_save_and_reopen(&project, &ctx).expect("saves and reopens");
        harness.run_steps(2);
        assert_eq!(harness.state().test_sets(), sets, "{path}: the project round-trips");
        let _ = std::fs::remove_file(&project);
    }
}

/// A mesh laid out in UDIM tiles (`MP_UDIM=<obj or fbx>`): a texture set per tile, each
/// baked, the frame in `target/bake_test/udim/`, the tiles surviving save and reopen, and
/// the exported files named <name>.<tile>.
#[test]
#[ignore]
fn udim_mesh() {
    use crate::app::PainterApp;
    let Ok(path) = std::env::var("MP_UDIM") else {
        println!("set MP_UDIM to a mesh laid out in UDIM tiles");
        return;
    };
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_welcome();
    let mesh = Mesh::load_file(Path::new(&path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    let ctx = harness.ctx.clone();
    harness.state_mut().test_load_mesh(mesh, &ctx);
    let tiles = harness.state().test_udims();
    println!("  sets: {:?}", harness.state().test_sets().iter().map(|s| s.0.clone()).collect::<Vec<_>>());
    assert!(tiles.len() > 1 && tiles.iter().all(Option::is_some), "a set per tile: {tiles:?}");
    let mut steps = 0;
    while harness.state().test_baking() && steps < 20_000 {
        harness.run_steps(1);
        steps += 1;
    }
    assert!(!harness.state().test_baking(), "every tile baked");
    harness.run_steps(2);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/udim");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    harness.render().expect("renders").save(dir.join("udim.png")).unwrap();
    // Saved and reopened, the tiles stay.
    let sets = harness.state().test_sets();
    let project = dir.join("udim.mpp");
    harness.state_mut().test_save_and_reopen(&project, &ctx).expect("saves and reopens");
    harness.run_steps(2);
    assert_eq!(harness.state().test_sets(), sets);
    assert_eq!(harness.state().test_udims(), tiles);
    // Each tile's files end in its number.
    let files = harness.state_mut().test_export(&dir.join("textures")).expect("exports");
    for tile in tiles.iter().flatten() {
        let ending = format!(".{tile}.png");
        assert!(files.iter().any(|f| f.to_string_lossy().ends_with(&ending)), "a file for {tile}: {files:?}");
    }
    println!("  {} files, e.g. {:?}", files.len(), files.iter().take(4).map(|f| f.file_name().unwrap()).collect::<Vec<_>>());
}

/// Two texture sets on one plane (left and right halves of the UV square):
/// a stroke across the whole plane paints only the edited set's half, and
/// the 3D view draws each half with its own set. The frame goes to
/// `target/bake_test/texture_sets.png`.
#[test]
#[ignore]
fn texture_sets_paint_apart() {
    use crate::app::{BrushProjection, resolve_stamps};
    use crate::engine::{BrushPaint, FillParams, MatValues, StampUniform};
    use crate::undo::{StrokeTarget, UndoStack};
    use glam::Vec2;

    let mesh = crate::mesh::set_tests::split_plane();
    let bvh = crate::bvh::Bvh::from_mesh(&mesh);
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 256;
    let mut left = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    left.set_triangles(mesh.sets[0].index_range(), &gpu_mesh).expect("uv maps");
    let mut right = left.try_sibling(&gpu_mesh, mesh.sets[1].index_range(), res).expect("texture set");
    let mut undo = UndoStack::default();
    left.add_paint_layer(0, None, None, &mut undo);
    let blue = MatValues { color: [0.05, 0.1, 0.9], ..Default::default() };
    right.add_fill_layer(0, None, "Blue".into(), FillParams { mat: blue, ..Default::default() }, &mut undo);

    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    // Looking straight down at the plane.
    let cam = OrbitCam { pitch: 1.5, dist: 3.2, ..Default::default() };
    let size = [512u32, 512u32];
    let settings = ViewSettings::default();
    views.render_3d(&rs, size, &[&left, &right], &env, &gpu_mesh, &cam, &settings, None);

    // A stroke across the middle of the view, over both halves.
    assert!(left.begin_stroke(0, StrokeTarget::Content, [true, false, false, false, false, false, false, false], false));
    let radius = 40.0;
    let raw: Vec<([f32; 4], f32)> = (0..90).map(|i| ([30.0 + i as f32 * 5.0, 256.0, 1.0, 0.0], 1.0)).collect();
    let fsize = Vec2::new(size[0] as f32, size[1] as f32);
    let stamps = resolve_stamps(&mesh, &bvh, &cam, fsize, BrushProjection::Screen, 0, radius, &raw);
    assert!(!stamps.is_empty(), "the stroke hits the plane");
    let su = StampUniform {
        view_proj: cam.view_proj(fsize.x / fsize.y).to_cols_array_2d(),
        cam_pos: cam.eye().extend(1.0).to_array(),
        view: [fsize.x, fsize.y, 0.0, 0.0],
        view2d: [0.0; 4],
        // No mirroring (brush.w).
        brush: [radius, 0.6, 1.0, 0.0],
        clip: [crate::viewport::NEAR, crate::viewport::FAR, 0.0, 0.0],
        proj: [BrushProjection::Screen as u32 as f32, 0.0, 85f32.to_radians().cos(), 0.0],
    };
    let paint = BrushPaint {
        mat: MatValues { enabled: [true, false, false, false, false, false, false, false], color: [0.9, 0.1, 0.05], ..Default::default() },
        mask_value: 1.0,
        opacity: 1.0,
        erase: false,
        grain: [0.0; 4],
        ..Default::default()
    };
    left.stroke_step(&stamps, su, views.view3d.depth_view(), &paint, None);
    left.end_stroke();
    left.composite();
    right.composite();

    // Red texels of the left set, by side of the UV square (past the
    // dilation margin on the right).
    let bytes = read_texture(&rs.device, &rs.queue, left.final_tex(0));
    let (mut on_left, mut on_right) = (0, 0);
    for (i, p) in bytes.chunks(4).enumerate() {
        let x = (i as u32 % res) as f32 / res as f32;
        if p[0] > 150 && p[1] < 90 {
            if x < 0.5 {
                on_left += 1;
            } else if x > 0.5 + 16.0 / res as f32 {
                on_right += 1;
            }
        }
    }
    println!("  painted texels: {on_left} in the left set's half, {on_right} past it");
    assert!(on_left > 500, "the left set took paint ({on_left})");
    assert_eq!(on_right, 0, "paint stays in the edited set");

    views.render_3d(&rs, size, &[&left, &right], &env, &gpu_mesh, &cam, &settings, None);
    let img = views.view3d.image();
    let px = read_texture(&rs.device, &rs.queue, img);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    image::save_buffer(dir.join("texture_sets.png"), &px, img.width, img.height, image::ExtendedColorType::Rgba8).unwrap();
    let rgb = |p: &[u8]| (p[0] as i32, p[1] as i32, p[2] as i32);
    let bluish = px.chunks(4).map(rgb).filter(|&(r, g, b)| b > r + 40 && b > g + 40).count();
    let reddish = px.chunks(4).map(rgb).filter(|&(r, g, b)| r > g + 60 && r > b + 60).count();
    println!("  view: {bluish} blue pixels (right set), {reddish} red (the stroke)");
    assert!(bluish > 5000, "the right set draws with its own textures ({bluish})");
    assert!(reddish > 500, "the stroke shows ({reddish})");

    // Hidden, the right set isn't drawn; highlighted, the left one turns toward the accent.
    let looks = |views: &mut ViewRenderer, l: [crate::viewport::SetLook; 2]| {
        views.set_looks = l.to_vec();
        views.render_3d(&rs, size, &[&left, &right], &env, &gpu_mesh, &cam, &settings, None);
        read_texture(&rs.device, &rs.queue, views.view3d.image())
    };
    use crate::viewport::SetLook;
    let hidden = looks(&mut views, [SetLook::default(), SetLook { hidden: true, highlight: 0.0 }]);
    let bluish_hidden = hidden.chunks(4).filter(|p| p[2] as i32 > p[0] as i32 + 40 && p[2] as i32 > p[1] as i32 + 40).count();
    println!("  right set hidden: {bluish_hidden} blue pixels");
    assert!(bluish_hidden < bluish / 20, "a hidden set isn't drawn ({bluish_hidden})");
    let lit = looks(&mut views, [SetLook { hidden: false, highlight: 1.0 }, SetLook { hidden: true, highlight: 0.0 }]);
    image::save_buffer(dir.join("texture_sets_highlight.png"), &lit, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
    // How far the image leans toward the accent (blue over red), summed.
    let lean = |px: &[u8]| px.chunks(4).map(|p| (p[2] as i64 - p[0] as i64).max(0)).sum::<i64>();
    println!("  left set highlighted: lean {} (before {})", lean(&lit), lean(&hidden));
    assert!(lean(&lit) > lean(&hidden) + 1_000_000, "the highlight tints the set");
}

/// A smart material dropped as a layer folder and edited through its live
/// graph: the graph shows the layers, layer edits show in it, graph edits
/// reach the layers (as undoable edits), and the artist's own nodes wired
/// into a layer's mask become its mask graph. Frames go to
/// `target/bake_test/ui/folder_graph*.png`.
#[test]
#[ignore]
fn smart_folder_live_graph() {
    use crate::app::PainterApp;
    use crate::engine::Content;
    use crate::graph::smart::NODE_CHANNEL;
    use crate::graph::{Role, Value};
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();

    let k = presets::SMART_MATERIALS.iter().position(|s| s.layers.iter().filter(|l| l.generator().is_some()).count() >= 2).unwrap();
    let folder = harness.state_mut().test_add_smart_folder(k);
    let doc = harness.state_mut().test_open_folder_graph(folder).expect("a live graph");
    harness.run_steps(3);
    let folder_id = harness.state_mut().test_engine_mut().layers[folder].id;
    // (index, id, enabled channels, smart mask) of the fill layers inside.
    let kids = |h: &mut egui_kittest::Harness<'_, PainterApp>| -> Vec<(usize, u64, [bool; crate::engine::CHANNELS], bool)> {
        let e = h.state_mut().test_engine_mut();
        e.layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.parent == Some(folder_id))
            .filter_map(|(i, l)| match &l.content {
                Content::Fill(f) => Some((i, l.id, f.mat.enabled, l.mask.as_ref().is_some_and(|m| m.generator.is_some()))),
                _ => None,
            })
            .collect()
    };
    let layers = kids(&mut harness);
    {
        let g = harness.state_mut().test_graph_mut(doc).unwrap().clone();
        for (_, id, enabled, masked) in &layers {
            for (nk, ch) in NODE_CHANNEL.iter().enumerate() {
                assert_eq!(g.tagged(*id, Role::Channel(nk)).is_some(), enabled[*ch], "a node per channel the layer writes");
            }
            assert_eq!(g.tagged(*id, Role::Mask).is_some(), *masked, "a Smart Mask node per smart mask");
        }
    }
    harness.render().expect("renders").save(dir.join("folder_graph.png")).unwrap();

    // A layer edited in the layer stack shows in the graph.
    let (top_idx, top, ..) = *layers.iter().rev().find(|l| l.2[0]).expect("a layer with base color");
    harness.state_mut().test_engine_mut().layers[top_idx].opacity = 0.4;
    harness.run_steps(2);
    {
        let g = harness.state_mut().test_graph_mut(doc).unwrap();
        let n = g.tagged(top, Role::Channel(0)).expect("base color node");
        assert_eq!(g.node(n).unwrap().params.get("opacity"), Some(&Value::Float(0.4)), "the graph follows the layer");
    }

    // An edit in the graph reaches the layer, as an undoable edit.
    let serial = harness.state().test_undo_serial();
    {
        let g = harness.state_mut().test_graph_mut(doc).unwrap();
        let n = g.tagged(top, Role::Channel(0)).unwrap();
        g.node_mut(n).unwrap().params.insert("color".into(), Value::Color([0.9, 0.1, 0.1]));
    }
    harness.run_steps(2);
    match &harness.state_mut().test_engine_mut().layers[top_idx].content {
        Content::Fill(f) => assert_eq!(f.mat.color, [0.9, 0.1, 0.1], "the layer follows the graph"),
        _ => panic!("still a fill layer"),
    }
    assert_ne!(harness.state().test_undo_serial(), serial, "recorded for undo");

    // A blur of the smart mask wired into the layer's mask: a mask graph.
    let (m_idx, m_id, ..) = *layers.iter().find(|l| l.3).unwrap();
    let blur = {
        let g = harness.state_mut().test_graph_mut(doc).unwrap();
        let smart = g.tagged(m_id, Role::Mask).unwrap();
        let blur = g.add("blur", [0.0, -600.0]);
        assert!(g.connect(smart, blur, "input"));
        let first = (0..5).find_map(|nk| g.tagged(m_id, Role::Channel(nk))).unwrap();
        assert!(g.connect(blur, first, "mask"));
        blur
    };
    let mut steps = 0;
    while harness.state_mut().test_engine_mut().layers[m_idx].mask.as_ref().is_none_or(|m| m.paint.is_none()) && steps < 200 {
        harness.run_steps(1);
        steps += 1;
    }
    {
        let mask = harness.state_mut().test_engine_mut().layers[m_idx].mask.as_ref().unwrap();
        assert!(mask.graph.is_some() && mask.generator.is_none(), "the mask is a graph now");
        assert!(mask.paint.is_some(), "and it rendered");
        let g = harness.state_mut().test_graph_mut(doc).unwrap();
        for nk in 0..5 {
            if let Some(n) = g.tagged(m_id, Role::Channel(nk)) {
                assert_eq!(g.node(n).unwrap().links.get("mask"), Some(&blur), "every channel of the layer reads it");
            }
        }
    }
    harness.render().expect("renders").save(dir.join("folder_graph_custom_mask.png")).unwrap();

    // Undo brings the smart mask back, in the layer and in the graph.
    harness.state_mut().test_undo_step();
    harness.run_steps(2);
    let generator = harness.state_mut().test_engine_mut().layers[m_idx].mask.as_ref().and_then(|m| m.generator);
    assert!(generator.is_some(), "the smart mask is back");
    let g = harness.state_mut().test_graph_mut(doc).unwrap();
    let smart = g.tagged(m_id, Role::Mask).expect("a Smart Mask node again");
    let first = (0..5).find_map(|nk| g.tagged(m_id, Role::Channel(nk))).unwrap();
    assert_eq!(g.node(first).unwrap().links.get("mask"), Some(&smart));
    let tags = g.tags.len();

    // Saved with the project: the folder keeps its graph, tags and all.
    let file = dir.join("folder_graph.mpp");
    let ctx = harness.ctx.clone();
    harness.state_mut().test_save_and_reopen(&file, &ctx).expect("saves and opens");
    harness.run_steps(2);
    let e = harness.state_mut().test_engine_mut();
    let fi = e.layers.iter().position(|l| l.id == folder_id).expect("the folder");
    let Content::Folder(f) = &e.layers[fi].content else { panic!("still a folder") };
    let doc = f.graph.expect("its graph");
    assert_eq!(harness.state_mut().test_graph_mut(doc).expect("loaded").tags.len(), tags);
}

/// The polygon fill toolbar (every selection mode, box and lasso) and the
/// texture set list (hide, highlight, flash on click), offscreen. Frames go to
/// `target/bake_test/ui/poly_tool.png` and `texture_set_list.png`.
#[test]
#[ignore]
fn texture_set_list_and_poly_tool() {
    use crate::app::PainterApp;
    use egui_kittest::kittest::Queryable;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    let ctx = harness.ctx.clone();
    harness.state_mut().test_load_mesh(crate::mesh::set_tests::split_plane(), &ctx);
    harness.state_mut().test_poly_tool(crate::polyfill::FillMode::Loop, true);
    harness.run_steps(3);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();
    harness.render().expect("renders").save(dir.join("poly_tool.png")).unwrap();
    assert!(harness.query_all_by_label_contains("Face loop").count() > 0, "the active mode is named");

    // Shift+drag a box over the 3D view fills the faces inside on release,
    // with the 2D view open too (each view runs its input every frame).
    harness.state_mut().test_poly_tool(crate::polyfill::FillMode::Triangle, false);
    harness.run_steps(2);
    let rect = harness.state().test_view_rect().expect("the 3D view");
    let before = harness.state().test_undo_serial();
    let shift = egui::Modifiers::SHIFT;
    let event = |h: &mut egui_kittest::Harness<'_, PainterApp>, e: egui::Event| h.input_mut().events.push(e);
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: shift };
    let (from, to) = (rect.center() - egui::vec2(60.0, 60.0), rect.center() + egui::vec2(60.0, 60.0));
    event(&mut harness, egui::Event::ModifiersChanged(shift));
    event(&mut harness, egui::Event::PointerMoved(from));
    harness.run_steps(1);
    event(&mut harness, button(from, true));
    for i in 1..=10 {
        event(&mut harness, egui::Event::PointerMoved(from + (to - from) * (i as f32 / 10.0)));
        harness.run_steps(1);
    }
    harness.render().expect("renders").save(dir.join("poly_box_drag.png")).unwrap();
    event(&mut harness, button(to, false));
    harness.run_steps(2);
    event(&mut harness, egui::Event::ModifiersChanged(egui::Modifiers::NONE));
    harness.run_steps(1);
    assert_ne!(harness.state().test_undo_serial(), before, "Shift+drag box filled faces");

    // The texture set list: hiding a set takes it out of picking.
    harness.get_by_label_contains("Texture Set").click();
    harness.run_steps(2);
    let all = harness.state().test_pickable();
    assert!(harness.query_all_by_label_contains("Left").count() > 0, "the sets are listed");
    harness.get_by_label_contains("Right").click();
    harness.run_steps(1);
    assert_eq!(harness.state().test_set_state(), [(false, false), (false, true)], "the picked set flashes");
    harness.render().expect("renders").save(dir.join("texture_set_list.png")).unwrap();

    // A material dragged from the shelf lands in the set under the pointer,
    // not the edited one (Right): here, Left.
    assert_eq!(harness.state().test_active_set(), 1);
    let left = (0..40)
        .map(|i| egui::pos2(rect.left() + rect.width() * (i as f32 + 0.5) / 40.0, rect.center().y))
        .find(|p| harness.state_mut().test_set_at(*p) == Some(0))
        .expect("Left shows in the 3D view");
    let layers = |h: &egui_kittest::Harness<'_, PainterApp>| h.state().test_sets().iter().map(|s| s.2.len()).collect::<Vec<_>>();
    let before = layers(&harness);
    let plain = egui::Modifiers::NONE;
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: plain };
    // Pressed on a tile (outside the view), dragged over the view, released.
    let tile = egui::pos2(rect.left() - 40.0, rect.top() + 10.0);
    event(&mut harness, egui::Event::PointerMoved(tile));
    harness.run_steps(1);
    event(&mut harness, button(tile, true));
    harness.run_steps(1);
    harness.state().test_drag_material(&ctx);
    for i in 1..=5 {
        event(&mut harness, egui::Event::PointerMoved(tile + (left - tile) * (i as f32 / 5.0)));
        harness.run_steps(1);
    }
    harness.render().expect("renders").save(dir.join("drop_on_set.png")).unwrap();
    event(&mut harness, button(left, false));
    harness.run_steps(3);
    assert_eq!(harness.state().test_active_set(), 0, "the set under the pointer is edited");
    let after = layers(&harness);
    assert_eq!(after[0], before[0] + 1, "the material went into Left");
    assert_eq!(after[1], before[1], "Right kept its layers");
    harness.state_mut().set_hidden_for_test(1, true);
    harness.run_steps(2);
    assert!(harness.state().test_pickable() < all, "a hidden set isn't pickable");
    harness.render().expect("renders").save(dir.join("texture_set_hidden.png")).unwrap();
}

/// Shelf items dragged onto the layer list and the fill layer's Images rows,
/// offscreen: a generator masks the row's layer, a smart material lands as a
/// folder beside it, a material as a fill, and a texture feeds the channel
/// row it's dropped on. Frames go to `target/bake_test/ui/drop_*.png`.
#[test]
#[ignore]
fn shelf_drops_on_layers_and_images() {
    use crate::app::{PainterApp, ShelfItem};
    use egui_kittest::kittest::{NodeT, Queryable};
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    harness.run_steps(2);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();
    let ctx = harness.ctx.clone();

    // A drag as the shelf starts one: pressed on a tile, moved, released on `to`.
    let drag = |h: &mut egui_kittest::Harness<'_, PainterApp>, item: ShelfItem, to: egui::Pos2, shot: &str| {
        let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE };
        // An empty spot of the menu bar: no widget there starts a drag of its own.
        let tile = egui::pos2(700.0, 18.0);
        h.input_mut().events.push(egui::Event::PointerMoved(tile));
        h.run_steps(1);
        h.input_mut().events.push(button(tile, true));
        h.run_steps(1);
        h.state().test_drag(&ctx, item);
        for i in 1..=5 {
            h.input_mut().events.push(egui::Event::PointerMoved(tile + (to - tile) * (i as f32 / 5.0)));
            h.run_steps(1);
        }
        h.render().expect("renders").save(dir.join(shot)).unwrap();
        h.input_mut().events.push(button(to, false));
        h.run_steps(3);
    };
    let row = |h: &egui_kittest::Harness<'_, PainterApp>, name: &str| h.get_by_label(name).rect();
    // The dock tab, by its icon and title (not the shelf hint naming Layers).
    harness
        .query_all_by_label_contains("Layers")
        .find(|n| n.accesskit_node().label().is_some_and(|l| l.ends_with(" Layers")))
        .expect("the Layers tab")
        .click();
    harness.run_steps(2);
    let layers = harness.state().test_layers();
    let first = layers.last().expect("a layer").0.clone();

    // A generator on a row masks that layer.
    let r = row(&harness, &first);
    drag(&mut harness, ShelfItem::Generator(crate::engine::GenKind::EdgeWear), r.center(), "drop_generator.png");
    let top = harness.state().test_layers().len() - 1;
    assert!(harness.state().test_layer_sources()[top].0, "the generator masks the row's layer");

    // A smart material above a row lands as a folder.
    let n = harness.state().test_layers().len();
    let r = row(&harness, &first);
    drag(&mut harness, ShelfItem::Smart(0), egui::pos2(r.center().x, r.top() + 4.0), "drop_smart.png");
    let after = harness.state().test_layers();
    assert!(after.len() > n, "the smart material's layers were added");
    assert!(after.iter().any(|l| l.1 == "folder"), "as a folder");

    // A material dropped on the top row becomes a fill (selected), and a
    // texture on its Color row feeds the color.
    let name = after.last().unwrap().0.clone();
    let r = row(&harness, &name);
    drag(&mut harness, ShelfItem::Material(0), egui::pos2(r.center().x, r.top() + 4.0), "drop_material.png");
    let top = harness.state().test_layers().len() - 1;
    assert_eq!(harness.state().test_layers()[top].1, "fill", "the material is a fill on top");
    harness.run_steps(2);
    let load = harness.query_all_by_label_contains("Load image").next().expect("the Images rows show").rect();
    drag(&mut harness, ShelfItem::Texture(0), load.center(), "drop_texture.png");
    assert_eq!(harness.state().test_layer_sources()[top].1, [0], "the texture feeds the color");
    // The fill's channels include normal and specular, with image rows of their own.
    assert!(harness.query_by_label("specular").is_some() && harness.query_by_label("normal").is_some(), "channel toggles");
    assert_eq!(harness.query_all_by_label_contains("Load image").count(), 7, "one image row per channel without an image");
    harness.render().expect("renders").save(dir.join("drop_fill_channels.png")).unwrap();
}

/// The bake window's cage tools, offscreen: the probe colors the cage,
/// Auto-fix fits it so nothing misses, and the cage brush pushes it out under
/// a drag over the model. Frames go to `target/bake_test/ui/cage_*.png`.
#[test]
#[ignore]
fn cage_paint_and_auto_fix() {
    use crate::app::PainterApp;
    use egui_kittest::kittest::Queryable;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    // A sphere, and a high poly bulging past the front distance where x > 0.5.
    let low = crate::mesh::Primitive::Sphere.build();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();
    let obj = dir.join("cage_bulge_high.obj");
    let mut s = String::new();
    for v in &low.vertices {
        let p = glam::Vec3::from_array(v.pos);
        let p = p * if p.x > 0.5 { 1.3 } else { 1.03 } / low.scale + low.center;
        s.push_str(&format!("v {} {} {}\n", p.x, p.y, p.z));
    }
    for t in low.indices.chunks_exact(3) {
        s.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
    }
    std::fs::write(&obj, s).unwrap();
    let ctx = harness.ctx.clone();
    harness.state_mut().test_load_mesh(low, &ctx);
    harness.state_mut().test_cage_setup(obj, 0.08, false);
    // The probe runs on a worker thread; it repaints when it lands.
    let mut steps = 0;
    while harness.state().test_cage_missed().is_none() && steps < 20_000 {
        harness.run_steps(1);
        steps += 1;
    }
    // Where frames are slow the probe can land on the bake window's first one,
    // which egui keeps invisible.
    harness.run_steps(3);
    let before = harness.state().test_cage_missed().expect("probed");
    harness.render().expect("renders").save(dir.join("cage_probe.png")).unwrap();
    println!("  cage: {:.1}% missed before the fix", before * 100.0);
    assert!(before > 0.05, "the bulge misses");

    harness.get_by_label_contains("Auto-fix").click();
    harness.run_steps(3);
    let after = harness.state().test_cage_missed().expect("still probed");
    harness.render().expect("renders").save(dir.join("cage_fixed.png")).unwrap();
    println!("  cage: {:.1}% missed after Auto-fix, multipliers {:?}", after * 100.0, harness.state().test_cage_paint_range());
    assert!(after < before * 0.2, "Auto-fix reaches the bulge ({after})");

    // Reset, then paint the cage out over the middle of the model.
    harness.get_by_label("Reset").click();
    harness.run_steps(2);
    assert!(harness.state().test_cage_paint_range().is_none(), "reset");
    harness.get_by_label_contains("Paint cage").click();
    harness.run_steps(2);
    let rect = harness.state().test_view_rect().expect("the 3D view");
    let at = rect.center();
    let event = |h: &mut egui_kittest::Harness<'_, PainterApp>, e: egui::Event| h.input_mut().events.push(e);
    let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    event(&mut harness, egui::Event::PointerMoved(at));
    harness.run_steps(1);
    event(&mut harness, button(at, true));
    for i in 0..20 {
        event(&mut harness, egui::Event::PointerMoved(at + egui::vec2(i as f32, 0.0)));
        harness.run_steps(1);
    }
    harness.render().expect("renders").save(dir.join("cage_painting.png")).unwrap();
    event(&mut harness, button(at + egui::vec2(20.0, 0.0), false));
    harness.run_steps(2);
    harness.render().expect("renders").save(dir.join("cage_painted.png")).unwrap();
    let (_, hi) = harness.state().test_cage_paint_range().expect("painted");
    println!("  cage brush: most raised multiplier {hi:.2}");
    assert!(hi > 1.05, "dragging pushed the cage out");

    // Shift+drag over the same spot puts the cage back to the front distance.
    let shift = egui::Modifiers::SHIFT;
    let shift_button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: shift };
    event(&mut harness, egui::Event::ModifiersChanged(shift));
    event(&mut harness, egui::Event::PointerMoved(at));
    harness.run_steps(1);
    event(&mut harness, shift_button(at, true));
    for i in 0..60 {
        event(&mut harness, egui::Event::ModifiersChanged(shift));
        event(&mut harness, egui::Event::PointerMoved(at + egui::vec2((i % 20) as f32, 0.0)));
        harness.run_steps(1);
    }
    event(&mut harness, shift_button(at, false));
    harness.run_steps(2);
    event(&mut harness, egui::Event::ModifiersChanged(egui::Modifiers::NONE));
    let (_, hi_after) = harness.state().test_cage_paint_range().expect("still painted");
    println!("  cage brush: most raised multiplier after Shift+drag {hi_after:.2}");
    assert!(hi_after < 1.0 + (hi - 1.0) * 0.3, "Shift+drag puts the cage back ({hi:.2} -> {hi_after:.2})");
}

/// Opacity: a fill at opacity 0 makes its texture set see-through (the view
/// shows what a hidden set shows: the backdrop), a brush stroke on the
/// opacity channel paints the opaque set see-through along the stroke, and
/// exports carry opacity as the base color's alpha. Frames go to
/// `target/bake_test/transparency_*.png`.
#[test]
#[ignore]
fn transparency_paints_shows_and_exports() {
    use crate::app::{BrushProjection, resolve_stamps};
    use crate::engine::{BrushPaint, CHANNELS, FillParams, MatValues, OPACITY, StampUniform};
    use crate::undo::{StrokeTarget, UndoStack};
    use crate::viewport::SetLook;
    use glam::Vec2;

    let mesh = Arc::new(crate::mesh::set_tests::split_plane());
    let bvh = crate::bvh::Bvh::from_mesh(&mesh);
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 256;
    let mut left = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    left.set_triangles(mesh.sets[0].index_range(), &gpu_mesh).expect("uv maps");
    let mut right = left.try_sibling(&gpu_mesh, mesh.sets[1].index_range(), res).expect("texture set");
    let mut undo = UndoStack::default();
    // Left: opaque red, with a paint layer on top. Right: blue at opacity 0.
    let red = MatValues { color: [0.9, 0.1, 0.05], ..Default::default() };
    left.add_fill_layer(0, None, "Red".into(), FillParams { mat: red, ..Default::default() }, &mut undo);
    left.add_paint_layer(1, None, None, &mut undo);
    let mut glass = MatValues { color: [0.05, 0.1, 0.9], opacity: 0.0, ..Default::default() };
    glass.enabled[OPACITY] = true;
    right.add_fill_layer(0, None, "Glass".into(), FillParams { mat: glass, ..Default::default() }, &mut undo);
    assert!(right.uses_opacity() && !left.uses_opacity());
    left.composite();
    right.composite();
    // The final color's alpha is the opacity.
    let alpha = |e: &Engine| read_texture(&rs.device, &rs.queue, e.final_tex(0)).chunks(4).map(|p| p[3]).collect::<Vec<u8>>();
    assert!(alpha(&right).iter().all(|&a| a == 0), "the glass fill is see-through");
    assert!(alpha(&left).iter().all(|&a| a == 255), "the red fill is opaque");

    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let cam = OrbitCam { pitch: 1.5, dist: 3.2, ..Default::default() };
    let size = [512u32, 512u32];
    let settings = ViewSettings::default();
    let frame = |views: &mut ViewRenderer, left: &Engine, right: &Engine, looks: Vec<SetLook>| {
        views.set_looks = looks;
        views.render_3d(&rs, size, &[left, right], &env, &gpu_mesh, &cam, &settings, None);
        read_texture(&rs.device, &rs.queue, views.view3d.image())
    };
    let see_through = frame(&mut views, &left, &right, Vec::new());
    let hidden = frame(&mut views, &left, &right, vec![SetLook::default(), SetLook { hidden: true, highlight: 0.0 }]);
    let diff = see_through.iter().zip(&hidden).map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs()).max().unwrap_or(0);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    image::save_buffer(dir.join("transparency_glass.png"), &see_through, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
    println!("  see-through set vs hidden set: largest difference {diff}");
    assert!(diff <= 2, "opacity 0 shows what's behind, as if hidden ({diff})");

    // A stroke on the left set's opacity channel only: see-through along it.
    let mut only_opacity = [false; CHANNELS];
    only_opacity[OPACITY] = true;
    assert!(left.begin_stroke(1, StrokeTarget::Content, only_opacity, false));
    let radius = 30.0;
    let raw: Vec<([f32; 4], f32)> = (0..40).map(|i| ([60.0 + i as f32 * 4.0, 256.0, 1.0, 0.0], 1.0)).collect();
    let fsize = Vec2::new(size[0] as f32, size[1] as f32);
    let stamps = resolve_stamps(&mesh, &bvh, &cam, fsize, BrushProjection::Screen, 1, radius, &raw);
    let su = StampUniform {
        view_proj: cam.view_proj(fsize.x / fsize.y).to_cols_array_2d(),
        cam_pos: cam.eye().extend(1.0).to_array(),
        view: [fsize.x, fsize.y, 0.0, 0.0],
        view2d: [0.0; 4],
        brush: [radius, 0.6, 1.0, 0.0],
        clip: [crate::viewport::NEAR, crate::viewport::FAR, 0.0, 0.0],
        proj: [BrushProjection::Screen as u32 as f32, 0.0, 85f32.to_radians().cos(), 0.0],
    };
    let mut clear = MatValues { opacity: 0.0, ..Default::default() };
    clear.enabled = only_opacity;
    let paint = BrushPaint { mat: clear, mask_value: 1.0, opacity: 1.0, erase: false, grain: [0.0; 4], ..Default::default() };
    left.stroke_step(&stamps, su, views.view3d.depth_view(), &paint, None);
    left.end_stroke();
    left.composite();
    let a = alpha(&left);
    let cleared = a.iter().filter(|&&v| v < 20).count();
    println!("  stroke on opacity: {cleared} see-through texels");
    assert!(cleared > 500, "the stroke made the red see-through ({cleared})");
    assert!(a.iter().filter(|&&v| v > 235).count() > cleared, "the rest stays opaque");
    // The color under the stroke is untouched: only opacity was painted.
    let color = read_texture(&rs.device, &rs.queue, left.final_tex(0));
    let i = a.iter().position(|&v| v < 20).unwrap();
    assert!(color[i * 4] > 200 && color[i * 4 + 2] < 60, "still red under the stroke");
    let stroked = frame(&mut views, &left, &right, Vec::new());
    image::save_buffer(dir.join("transparency_stroke.png"), &stroked, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
    let reds = |px: &[u8]| px.chunks(4).filter(|p| p[0] as i32 > p[1] as i32 + 80 && p[0] as i32 > p[2] as i32 + 80).count();
    println!("  red pixels: {} before the stroke, {} after", reds(&see_through), reds(&stroked));
    assert!(reds(&stroked) + 2000 < reds(&see_through), "the backdrop shows through the stroke");

    // Export: base color as RGBA with the opacity in alpha (an opaque set stays RGB).
    use crate::export::{self, Format, Padding, Settings};
    let folder = dir.join("transparency_export");
    let _ = std::fs::remove_dir_all(&folder);
    let glb = export::builtin_templates().into_iter().find(|t| t.name.starts_with("glTF")).unwrap();
    for (name, engine, want) in [("Glass", &right, 4), ("Red", &left, 4)] {
        let snap = export::snapshot(engine, &rs.device, &rs.queue, mesh.clone());
        let settings = Settings {
            folder: folder.clone(),
            mesh_name: "Plane".into(),
            project_name: "Test".into(),
            set_name: name.into(),
            udim: None,
            set_count: 2,
            format: Format::Png,
            depth: export::Depth::U8,
            size: None,
            padding: Padding::Infinite,
            normal_strength: 1.0,
            use_baked_normal: false,
        };
        let files = export::export(&snap, &glb, &settings).expect("exports");
        let base = files.iter().find(|f| f.to_string_lossy().contains("baseColor")).expect("a base color file");
        let img = image::open(base).unwrap();
        assert_eq!(img.color().channel_count(), want, "{}", base.display());
        let min_alpha = img.to_rgba8().pixels().map(|p| p[3]).min().unwrap();
        println!("  {}: {} channels, least alpha {min_alpha}", base.display(), img.color().channel_count());
    }
    let mut opaque = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    opaque.add_fill_layer(0, None, "Red".into(), FillParams { mat: red, ..Default::default() }, &mut undo);
    opaque.composite();
    let snap = export::snapshot(&opaque, &rs.device, &rs.queue, mesh.clone());
    let settings = Settings {
        folder: folder.clone(),
        mesh_name: "Opaque".into(),
        project_name: "Test".into(),
        set_name: "Opaque".into(),
        udim: None,
        set_count: 1,
        format: Format::Png,
        depth: export::Depth::U8,
        size: None,
        padding: Padding::Infinite,
        normal_strength: 1.0,
        use_baked_normal: false,
    };
    let files = export::export(&snap, &glb, &settings).expect("exports");
    let base = files.iter().find(|f| f.to_string_lossy().contains("baseColor")).unwrap();
    assert_eq!(image::open(base).unwrap().color().channel_count(), 3, "an opaque set's base color stays RGB");
}

/// A smart material as a graph (`graph::smart`) looks the same as the
/// folder of fill layers with smart masks it was: same masks, variation and
/// blending, compared texel by texel. Side-by-side pictures go to
/// `target/bake_test/smart_graph/`.
#[test]
#[ignore]
fn smart_material_graphs_match_their_layers() {
    use crate::engine::{CHANNELS, FillParams};
    use crate::graph::{self, Library, Runtime};
    use crate::undo::UndoStack;

    let rs = render_state();
    let mesh = crate::mesh::Primitive::RoundedCube.build();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 512;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &BakeSettings::default(), res);
    engine.set_maps(maps, report);
    let lib = Library::load(None);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/smart_graph");
    std::fs::create_dir_all(&dir).unwrap();
    let read = |e: &Engine| [0, 1, 2, 3].map(|c| read_texture(&rs.device, &rs.queue, e.final_tex(c)));
    // Texels on the mesh (the rest is padding either way).
    let pos = read_texture(&rs.device, &rs.queue, engine.surface_maps().0);
    let covered: Vec<bool> = pos.chunks(8).map(|p| p[6] != 0 || p[7] != 0).collect();

    let mut names: Vec<&str> = vec!["Painted Steel Worn", "Oak Aged", "Rusty Iron", "Brass Aged", "Concrete Weathered"];
    let scanned = presets::SMART_MATERIALS.iter().find(|s| s.is_scanned() && crate::environment::asset_dir("pbr").is_some());
    names.extend(scanned.map(|s| s.name));
    for name in names {
        let smart = presets::SMART_MATERIALS.iter().find(|s| s.name == name).unwrap();
        let mut undo = UndoStack::default();
        engine.layers.clear();
        let folder = crate::app::add_smart_material(&mut engine, &mut undo, smart, 0, None);
        engine.composite();
        let layers = read(&engine);

        let mut g = graph::smart::graph(smart, &lib);
        g.res = res;
        let mut rt = Runtime::new(&rs.device, &rs.queue);
        let maps = |m: usize| engine.mesh_map(m);
        let surface = engine.graph_surface();
        rt.evaluate(&rs.device, &rs.queue, &g, &lib, &maps, Some(&surface), engine.maps_version, true);
        rt.wait_images(&rs.device, &rs.queue);
        rt.evaluate(&rs.device, &rs.queue, &g, &lib, &maps, Some(&surface), engine.maps_version, true);
        assert!(rt.errors.is_empty(), "{name}: {:?}", rt.errors);
        let outs = g.outputs(&lib).map(|o| o.and_then(|n| rt.output(n).cloned()));
        let chans: [Option<std::sync::Arc<crate::gpu::Tex>>; CHANNELS] = graph::channel_outputs(&outs);
        let mut fill = FillParams { graph: Some(1), ..FillParams::default() };
        fill.mat.enabled = chans.clone().map(|o| o.is_some());
        engine.layers[folder].visible = false;
        let top = engine.layers.len();
        let idx = engine.add_fill_layer(top, None, "Graph".into(), fill, &mut undo);
        engine.set_graph_images(idx, chans, name);
        engine.composite();
        let graph = read(&engine);

        // Color: layers left, graph right.
        let mut sheet = image::RgbaImage::new(res * 2, res);
        for (k, src) in [&layers[0], &graph[0]].into_iter().enumerate() {
            for (i, px) in src.chunks(4).enumerate() {
                let (x, y) = ((i as u32 % res) + k as u32 * res, i as u32 / res);
                sheet.put_pixel(x, y, image::Rgba([px[0], px[1], px[2], 255]));
            }
        }
        sheet.save(dir.join(format!("{}.png", name.replace(' ', "_")))).unwrap();
        let mut report = Vec::new();
        for (c, cname) in [(0, "color"), (1, "roughness"), (2, "metallic")] {
            let (a, b) = (&layers[c], &graph[c]);
            let step = if c == 0 { 4 } else { 1 };
            let mut diffs: Vec<i32> = Vec::new();
            for (i, _) in covered.iter().enumerate().filter(|(_, c)| **c) {
                let k = i * step;
                let d = (0..if c == 0 { 3 } else { 1 }).map(|j| (a[k + j] as i32 - b[k + j] as i32).abs()).max().unwrap();
                diffs.push(d);
            }
            diffs.sort_unstable();
            let mean = diffs.iter().sum::<i32>() as f32 / diffs.len().max(1) as f32;
            let p99 = diffs[(diffs.len() as f32 * 0.99) as usize];
            report.push(format!("{cname} mean {mean:.2} p99 {p99}"));
            assert!(mean < 2.5 && p99 < 24, "{name} {cname}: layers and graph differ (mean {mean:.2}, 99th percentile {p99})");
        }
        println!("  {name}: {}", report.join(", "));
    }
}

/// The skin, organic and eye smart materials, each as the graph layer the
/// shelf adds, on a sphere seen from its front (+Z): a contact sheet in
/// `target/bake_test/smart_graph/organic.png` (names in the test output,
/// left to right, top to bottom).
#[test]
#[ignore]
fn organic_smart_materials_sheet() {
    use crate::engine::{CHANNELS, FillParams};
    use crate::graph::{self, Library, Runtime};
    use crate::undo::UndoStack;

    let rs = render_state();
    let mesh = crate::mesh::Primitive::Sphere.build();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 1024;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &BakeSettings::default(), res);
    engine.set_maps(maps, report);
    let lib = Library::load(None);
    let names = [
        "Skin Realistic",
        "Skin Dark",
        "Skin Stylized",
        "Flesh Raw",
        "Reptile Scales",
        "Fungus Spotted",
        "Insect Chitin",
        "Eyeball Blue",
        "Eyeball Brown",
    ];
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let cam = OrbitCam { yaw: 0.35, pitch: 0.2, dist: 2.9, ..Default::default() };
    let tile = 320u32;
    let cols = 3u32;
    let mut sheet = image::RgbaImage::new(tile * cols, tile * names.len().div_ceil(cols as usize) as u32);
    for (k, name) in names.iter().enumerate() {
        let smart = presets::SMART_MATERIALS.iter().find(|s| s.name == *name).unwrap_or_else(|| panic!("no smart material {name}"));
        assert_eq!(smart.kind(), presets::MaterialType::Organic, "{name} sorts under skin & organic");
        let mut g = graph::smart::graph(smart, &lib);
        g.res = res;
        let mut rt = Runtime::new(&rs.device, &rs.queue);
        let maps = |m: usize| engine.mesh_map(m);
        let surface = engine.graph_surface();
        rt.evaluate(&rs.device, &rs.queue, &g, &lib, &maps, Some(&surface), engine.maps_version, true);
        assert!(rt.errors.is_empty(), "{name}: {:?}", rt.errors);
        let outs = g.outputs(&lib).map(|o| o.and_then(|n| rt.output(n).cloned()));
        let chans: [Option<std::sync::Arc<crate::gpu::Tex>>; CHANNELS] = graph::channel_outputs(&outs);
        let mut fill = FillParams { graph: Some(1), ..FillParams::default() };
        fill.mat.enabled = chans.clone().map(|o| o.is_some());
        engine.layers.clear();
        let idx = engine.add_fill_layer(0, None, "Graph".into(), fill, &mut UndoStack::default());
        engine.set_graph_images(idx, chans, name);
        engine.composite();
        let settings = ViewSettings::default();
        views.render_3d(&rs, [tile, tile], &[&engine], &env, &gpu_mesh, &cam, &settings, None);
        let px = read_texture(&rs.device, &rs.queue, views.view3d.image());
        let (x0, y0) = ((k as u32 % cols) * tile, (k as u32 / cols) * tile);
        for (i, p) in px.chunks(4).enumerate() {
            sheet.put_pixel(x0 + i as u32 % tile, y0 + i as u32 / tile, image::Rgba([p[0], p[1], p[2], 255]));
        }
        println!("  {k}: {name}, {} nodes, {} parameters", g.nodes.len(), g.params.len());
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/smart_graph");
    std::fs::create_dir_all(&dir).unwrap();
    sheet.save(dir.join("organic.png")).unwrap();
}

/// Normal and specular channels: the final normal is flat and specular 0.5
/// until a layer sets them; a fill's normal-map image comes out as
/// authored in tangent space whether it's laid by UV or tri-planar (the
/// tangent map turns world slopes back); layers add their normal detail;
/// specular raises the reflection of non-metals in the view; exports carry
/// the painted normal and write a specular map only when one is set.
/// Frames go to `target/bake_test/normal_spec_*.png`.
#[test]
#[ignore]
fn normal_and_specular_channels() {
    use crate::engine::{FINAL_NORMAL, FINAL_SPECULAR, FillParams, MatValues, NORMAL, Projection, SPECULAR};
    use crate::undo::UndoStack;

    let mesh = Arc::new(crate::mesh::Primitive::Plane.build());
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 256;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let mut undo = UndoStack::default();
    let grey = MatValues { color: [0.5, 0.5, 0.5], rough: 0.35, ..Default::default() };
    engine.add_fill_layer(0, None, "Base".into(), FillParams { mat: grey, ..Default::default() }, &mut undo);
    engine.composite();
    let texel = |e: &Engine, ch: usize| {
        let px = read_texture(&rs.device, &rs.queue, e.final_tex(ch));
        let bpp = px.len() / (res * res) as usize;
        let i = ((res / 2) * res + res / 2) as usize * bpp;
        px[i..i + bpp].to_vec()
    };
    let decode = |t: &[u8]| Vec3::new(t[0] as f32, t[1] as f32, t[2] as f32) / 127.5 - Vec3::ONE;
    assert!(decode(&texel(&engine, FINAL_NORMAL)).distance(Vec3::Z) < 0.02, "flat until a layer sets normals");
    assert!((texel(&engine, FINAL_SPECULAR)[0] as i32 - 128).abs() <= 1, "specular 0.5 until a layer sets it");
    assert!(!engine.uses_channel(NORMAL) && !engine.uses_channel(SPECULAR));

    // A normal-map image tilted one way, everywhere.
    let tilted = |n: Vec3| {
        let n = n.normalize();
        let c = ((n * 0.5 + Vec3::splat(0.5)) * 255.0).round();
        let img = image::RgbImage::from_pixel(16, 16, image::Rgb([c.x as u8, c.y as u8, c.z as u8]));
        let mut bytes = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).unwrap();
        bytes
    };
    let layer_with = |engine: &mut Engine, undo: &mut UndoStack, n: Vec3, projection: Projection| {
        let mut mat = MatValues { enabled: [false; crate::engine::CHANNELS], ..Default::default() };
        mat.enabled[NORMAL] = true;
        let at = engine.layers.len();
        let idx = engine.add_fill_layer(at, None, "Normal".into(), FillParams { mat, projection, ..Default::default() }, undo);
        let img = engine.decode_channel_image(NORMAL, "tilt.png".into(), Arc::new(tilted(n))).unwrap();
        engine.set_fill_image(idx, NORMAL, Some(img), undo);
        engine.composite();
        idx
    };
    for (what, tilt) in [("toward +u", Vec3::new(0.5, 0.0, 0.866)), ("toward +v (up the image)", Vec3::new(0.0, 0.5, 0.866))] {
        let idx = layer_with(&mut engine, &mut undo, tilt, Projection::Uv);
        let uv = decode(&texel(&engine, FINAL_NORMAL));
        engine.delete_layer(idx, &mut undo);
        let idx = layer_with(&mut engine, &mut undo, tilt, Projection::Triplanar);
        let tri = decode(&texel(&engine, FINAL_NORMAL));
        engine.delete_layer(idx, &mut undo);
        println!("  tilt {what}: by UV {uv:.3}, tri-planar {tri:.3}");
        assert!(uv.distance(tilt.normalize()) < 0.03, "a UV normal image comes out as authored ({what}: {uv})");
        assert!(tri.distance(uv) < 0.05, "tri-planar matches UV on a plane laid out along its axes ({what}: {tri} vs {uv})");
    }
    assert!(engine.uses_channel(NORMAL) == false, "deleted layers leave no normals");

    // Two layers add their detail.
    let one = layer_with(&mut engine, &mut undo, Vec3::new(0.3, 0.0, 0.95), Projection::Uv);
    let single = decode(&texel(&engine, FINAL_NORMAL));
    layer_with(&mut engine, &mut undo, Vec3::new(0.3, 0.0, 0.95), Projection::Uv);
    let both = decode(&texel(&engine, FINAL_NORMAL));
    println!("  one layer x {:.3}, two layers x {:.3}", single.x, both.x);
    assert!(both.x > single.x + 0.1, "layers add normal detail");
    assert!(engine.uses_channel(NORMAL));
    let _ = one;

    // Specular: a fill sets it, and non-metals reflect more for it.
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let cam = OrbitCam { pitch: 0.5, dist: 3.0, ..Default::default() };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    let mut frame = |engine: &Engine, name: &str| {
        // A black backdrop: only the surface counts.
        let s = ViewSettings { background: crate::viewport::Background::Color, bg_color: [0.0; 3], ..ViewSettings::default() };
        views.render_3d(&rs, [400, 400], &[engine], &env, &gpu_mesh, &cam, &s, None);
        let px = read_texture(&rs.device, &rs.queue, views.view3d.image());
        image::save_buffer(dir.join(name), &px, 400, 400, image::ExtendedColorType::Rgba8).unwrap();
        px.chunks(4).map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64).sum::<u64>()
    };
    let spec_layer = |engine: &mut Engine, undo: &mut UndoStack, v: f32| {
        // A dark, glossy non-metal: what it shows is mostly its reflection.
        let mut mat = MatValues { color: [0.02; 3], rough: 0.2, specular: v, ..Default::default() };
        mat.enabled[SPECULAR] = true;
        let at = engine.layers.len();
        let idx = engine.add_fill_layer(at, None, "Specular".into(), FillParams { mat, ..Default::default() }, undo);
        engine.composite();
        idx
    };
    let none = spec_layer(&mut engine, &mut undo, 0.0);
    assert!(texel(&engine, FINAL_SPECULAR)[0] <= 1, "a fill sets specular");
    let dull = frame(&engine, "normal_spec_dull.png");
    engine.delete_layer(none, &mut undo);
    spec_layer(&mut engine, &mut undo, 1.0);
    assert!(texel(&engine, FINAL_SPECULAR)[0] >= 254);
    let shiny = frame(&engine, "normal_spec_shiny.png");
    println!("  view brightness: specular 0 {dull}, specular 1 {shiny}");
    assert!(shiny > dull * 3 / 2, "more specular reflects more");

    // Export: the normal map carries the painted normal; a specular map only when set.
    use crate::export::{self, Format, Padding, Settings};
    let folder = dir.join("normal_spec_export");
    let _ = std::fs::remove_dir_all(&folder);
    let template = export::builtin_templates().into_iter().find(|t| t.name.starts_with("PBR Metallic Roughness")).unwrap();
    let settings = |name: &str| Settings {
        folder: folder.clone(),
        mesh_name: name.into(),
        project_name: "Test".into(),
        set_name: name.into(),
        udim: None,
        set_count: 1,
        format: Format::Png,
        depth: export::Depth::U8,
        size: None,
        padding: Padding::Infinite,
        normal_strength: 1.0,
        use_baked_normal: false,
    };
    let files = export::export(&export::snapshot(&engine, &rs.device, &rs.queue, mesh.clone()), &template, &settings("Set")).unwrap();
    let normal = files.iter().find(|f| f.to_string_lossy().contains("Normal")).expect("a normal map");
    let n = image::open(normal).unwrap().to_rgb8();
    let c = n.get_pixel(res / 2, res / 2);
    println!("  exported normal at the center: {c:?}");
    assert!(c[0] > 160, "the exported normal leans the painted way");
    let spec = files.iter().find(|f| f.to_string_lossy().contains("Specular")).expect("a specular map, since one is set");
    assert!(image::open(spec).unwrap().to_luma8().get_pixel(res / 2, res / 2)[0] >= 250);

    let mut plain = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    plain.add_fill_layer(0, None, "Base".into(), FillParams { mat: grey, ..Default::default() }, &mut undo);
    plain.composite();
    let files = export::export(&export::snapshot(&plain, &rs.device, &rs.queue, mesh.clone()), &template, &settings("Plain")).unwrap();
    assert!(!files.iter().any(|f| f.to_string_lossy().contains("Specular")), "no specular map when none is set");
}

/// The shelf in a narrow window: categories as icons, a header that packs
/// tight (no hint, - / + for the size) without overlapping, and small
/// thumbnails without names. Frames go to `target/bake_test/ui/shelf_*.png`.
#[test]
#[ignore]
fn shelf_compact_when_narrow() {
    use crate::app::PainterApp;
    use egui_kittest::kittest::Queryable;
    let build = |w: f32| {
        let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
        setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
            label: Some("ui test device"),
            required_limits: adapter.limits(),
            ..Default::default()
        });
        let mut h = egui_kittest::Harness::builder()
            .with_size([w, 800.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
            .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
        h.run_steps(4);
        h.state_mut().test_close_dialogs();
        h.run_steps(2);
        h
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();

    let mut wide = build(1600.0);
    wide.render().expect("renders").save(dir.join("shelf_wide.png")).unwrap();
    assert!(wide.query_all_by_label_contains("Get more assets").count() > 0, "a wide shelf names the button");
    assert!(wide.query_by_label("+").is_none(), "and sizes with the slider");

    let mut narrow = build(1000.0);
    narrow.render().expect("renders").save(dir.join("shelf_narrow.png")).unwrap();
    assert!(narrow.query_by_label("+").is_some() && narrow.query_by_label("-").is_some(), "a narrow shelf sizes with - / +");
    for _ in 0..3 {
        narrow.get_by_label("-").click();
        narrow.run_steps(2);
    }
    narrow.render().expect("renders").save(dir.join("shelf_narrow_small.png")).unwrap();
}

/// Polygon fill padding in a tight UV layout: two islands a texel apart,
/// one filled with wide padding. The padding fills the empty gutter around
/// the filled island but never the texels of its neighbor.
#[test]
#[ignore]
fn poly_fill_padding_stays_off_other_islands() {
    use crate::engine::{BrushPaint, CHANNELS, FillParams, MatValues};
    use crate::undo::{StrokeTarget, UndoStack};
    use glam::Vec2;

    // Two quads apart in space; in UV, A spans u 0.10..0.495 and B
    // 0.505..0.90 (about a texel apart at 128²), both v 0.1..0.9.
    let quad = |x0: f32, x1: f32, u0: f32, u1: f32| {
        let p = [Vec3::new(x0, 0.0, -1.0), Vec3::new(x1, 0.0, -1.0), Vec3::new(x1, 0.0, 1.0), Vec3::new(x0, 0.0, 1.0)];
        let uv = [Vec2::new(u0, 0.1), Vec2::new(u1, 0.1), Vec2::new(u1, 0.9), Vec2::new(u0, 0.9)];
        (p, uv)
    };
    let (pa, ua) = quad(-1.0, -0.1, 0.10, 0.495);
    let (pb, ub) = quad(0.1, 1.0, 0.505, 0.90);
    let positions: Vec<Vec3> = pa.into_iter().chain(pb).collect();
    let uvs: Vec<Vec2> = ua.into_iter().chain(ub).collect();
    let indices = vec![0, 2, 1, 0, 3, 2, 4, 6, 5, 4, 7, 6];
    let mesh = Mesh::from_parts("Two islands".into(), positions, Some(vec![Vec3::Y; 8]), uvs, indices);
    let topo = crate::polyfill::Topology::build(&mesh);

    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 128;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let mut undo = UndoStack::default();
    let black = MatValues { color: [0.0; 3], ..Default::default() };
    engine.add_fill_layer(0, None, "Black".into(), FillParams { mat: black, ..Default::default() }, &mut undo);
    engine.add_paint_layer(1, None, None, &mut undo);
    let mut only = [false; CHANNELS];
    only[0] = true;
    assert!(engine.begin_stroke(1, StrokeTarget::Content, only, false));
    // Island A's triangles (the first two), padded 8 texels.
    let a: Vec<u32> = (0..topo.triangle_count() as u32).filter(|&t| topo.uv_centroid(t).x < 0.5).collect();
    assert_eq!(a.len(), 2);
    let geometry = topo.uv_geometry(&a, 8.0 / res as f32);
    assert!(!geometry.padding.is_empty(), "A's outline is padded");
    let red = MatValues { color: [1.0, 0.0, 0.0], enabled: only, ..Default::default() };
    engine.stroke_polys(&geometry, &BrushPaint { mat: red, mask_value: 1.0, opacity: 1.0, erase: false, grain: [0.0; 4], ..Default::default() });
    engine.end_stroke();
    engine.composite();

    let color = read_texture(&rs.device, &rs.queue, engine.final_tex(0));
    let at = |u: f32, v: f32| {
        let (x, y) = ((u * res as f32) as usize, (v * res as f32) as usize);
        color[(y * res as usize + x) * 4]
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    image::save_buffer(dir.join("poly_padding_islands.png"), &color, res, res, image::ExtendedColorType::Rgba8).unwrap();
    assert!(at(0.3, 0.5) > 200, "island A is filled");
    assert!(at(0.07, 0.5) > 200 && at(0.3, 0.06) > 200, "the empty gutter around A is padded");
    // Every texel of B, including the ones right at its edge facing A.
    let spill: Vec<f32> = (0..20).map(|i| 0.51 + i as f32 * 0.02).filter(|&u| u < 0.9 && at(u, 0.5) > 40).collect();
    assert!(spill.is_empty(), "padding spilled onto island B at u = {spill:?}");
}

/// Bloom around emission: with Bloom on at its default threshold, a plane
/// giving off pure red light (the hardest case for a luminance threshold:
/// 0.21 of white's) spreads a red glow onto the background around it, at
/// the default emission strength. Frames go to `target/bake_test/bloom_*.png`.
#[test]
#[ignore]
fn bloom_glows_around_red_emission() {
    use crate::engine::{CHANNELS, EMISSION, FillParams, MatValues};
    use crate::undo::UndoStack;

    let mesh = Arc::new(crate::mesh::Primitive::Plane.build());
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 256);
    let mut undo = UndoStack::default();
    let mut enabled = [false; CHANNELS];
    enabled[0] = true;
    enabled[EMISSION] = true;
    let mat = MatValues { color: [0.05, 0.05, 0.05], emission: [1.0, 0.0, 0.0], enabled, ..Default::default() };
    engine.add_fill_layer(0, None, "Red light".into(), FillParams { mat, ..Default::default() }, &mut undo);
    engine.composite();
    assert!(engine.uses_emission());

    // The plane fills the middle of the frame; background all around.
    let cam = OrbitCam { pitch: 1.2, dist: 5.0, ..Default::default() };
    let size = [512u32, 512u32];
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    let mut frame = |bloom: f32, emission: f32, name: &str| {
        let mut s = ViewSettings::default();
        s.post.bloom = bloom;
        s.emission = emission;
        views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, &cam, &s, None);
        let px = read_texture(&rs.device, &rs.queue, views.view3d.image());
        image::save_buffer(dir.join(name), &px, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
        px
    };
    let strength = ViewSettings::default().emission;
    let plain = frame(0.0, strength, "bloom_off.png");
    // Background: pixels that aren't red without bloom.
    let redness = |p: &[u8]| p[0] as i32 - (p[1] as i32 + p[2] as i32) / 2;
    let background: Vec<usize> = plain.chunks(4).enumerate().filter(|(_, p)| redness(p) < 20).map(|(i, _)| i).collect();
    assert!(background.len() > 20_000 && background.len() < plain.len() / 4 - 20_000, "the plane and the background both show");
    let halo = |px: &[u8]| background.iter().filter(|&&i| redness(&px[i * 4..i * 4 + 4]) - redness(&plain[i * 4..i * 4 + 4]) > 12).count();
    for s in [1.0, 2.0, 4.0] {
        let px = frame(1.0, s, &format!("bloom_strength_{s}.png"));
        println!("  emission strength {s}: {} background pixels glow red", halo(&px));
    }
    let glow = frame(1.0, strength, "bloom_on.png");
    let n = halo(&glow);
    println!("  default strength {strength}: {n} background pixels glow red");
    assert!(n > 3000, "red emission blooms onto the background at the default settings ({n})");
}

/// Emission: a fill that emits fills the final emission texture, a stroke
/// on the emission channel paints only where it goes, the 3D view glows
/// there (and brighter with the view's emission strength), and exports write
/// an emission map only for a set that emits. Frames go to
/// `target/bake_test/emission_*.png`.
#[test]
#[ignore]
fn emission_paints_glows_and_exports() {
    use crate::app::{BrushProjection, resolve_stamps};
    use crate::engine::{BrushPaint, CHANNELS, EMISSION, FINAL_EMISSION, FillParams, MatValues, StampUniform};
    use crate::undo::{StrokeTarget, UndoStack};
    use glam::Vec2;

    let mesh = Arc::new(crate::mesh::Primitive::Plane.build());
    let bvh = crate::bvh::Bvh::from_mesh(&mesh);
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 256);
    let mut undo = UndoStack::default();
    let dark = MatValues { color: [0.05, 0.05, 0.05], rough: 0.8, ..Default::default() };
    engine.add_fill_layer(0, None, "Dark".into(), FillParams { mat: dark, ..Default::default() }, &mut undo);
    engine.add_paint_layer(1, None, None, &mut undo);
    engine.composite();
    assert!(!engine.uses_emission());
    let emission = |e: &Engine| read_texture(&rs.device, &rs.queue, e.final_tex(FINAL_EMISSION));
    assert!(emission(&engine).chunks(4).all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0), "nothing emits yet");

    // A stroke of green light across the middle.
    let mut only = [false; CHANNELS];
    only[EMISSION] = true;
    assert!(engine.begin_stroke(1, StrokeTarget::Content, only, false));
    let cam = OrbitCam { pitch: 1.5, dist: 3.2, ..Default::default() };
    let size = [512u32, 512u32];
    let fsize = Vec2::new(size[0] as f32, size[1] as f32);
    let mut views = ViewRenderer::new(&rs);
    let env = crate::environment::EnvBaker::new(&rs.device)
        .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    let settings = ViewSettings::default();
    views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, &cam, &settings, None);
    let dark_frame = read_texture(&rs.device, &rs.queue, views.view3d.image());
    let radius = 30.0;
    let raw: Vec<([f32; 4], f32)> = (0..40).map(|i| ([100.0 + i as f32 * 8.0, 256.0, 1.0, 0.0], 1.0)).collect();
    let stamps = resolve_stamps(&mesh, &bvh, &cam, fsize, BrushProjection::Screen, 1, radius, &raw);
    let su = StampUniform {
        view_proj: cam.view_proj(fsize.x / fsize.y).to_cols_array_2d(),
        cam_pos: cam.eye().extend(1.0).to_array(),
        view: [fsize.x, fsize.y, 0.0, 0.0],
        view2d: [0.0; 4],
        brush: [radius, 0.6, 1.0, 0.0],
        clip: [crate::viewport::NEAR, crate::viewport::FAR, 0.0, 0.0],
        proj: [BrushProjection::Screen as u32 as f32, 0.0, 85f32.to_radians().cos(), 0.0],
    };
    let mut green = MatValues { emission: [0.1, 1.0, 0.2], ..Default::default() };
    green.enabled = only;
    let paint = BrushPaint { mat: green, mask_value: 1.0, opacity: 1.0, erase: false, grain: [0.0; 4], ..Default::default() };
    engine.stroke_step(&stamps, su, views.view3d.depth_view(), &paint, None);
    engine.end_stroke();
    engine.composite();
    assert!(engine.uses_emission());
    let e = emission(&engine);
    let lit = e.chunks(4).filter(|p| p[1] > 200 && p[0] < 80).count();
    println!("  emission stroke: {lit} glowing texels of {}", e.len() / 4);
    assert!(lit > 500 && lit < e.len() / 4 / 2, "the stroke emits, the rest doesn't ({lit})");
    // Only emission was painted: the color under it is still dark.
    let color = read_texture(&rs.device, &rs.queue, engine.final_tex(0));
    let i = e.chunks(4).position(|p| p[1] > 200).unwrap();
    assert!(color[i * 4 + 1] < 40, "base color untouched under the stroke");

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    let mut frame = |strength: f32| {
        let s = ViewSettings { emission: strength, ..ViewSettings::default() };
        views.render_3d(&rs, size, &[&engine], &env, &gpu_mesh, &cam, &s, None);
        read_texture(&rs.device, &rs.queue, views.view3d.image())
    };
    let glow = frame(1.0);
    let bright = frame(4.0);
    image::save_buffer(dir.join("emission_glow.png"), &glow, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
    image::save_buffer(dir.join("emission_bright.png"), &bright, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
    let green_px = |px: &[u8]| px.chunks(4).filter(|p| p[1] as i32 > p[0] as i32 + 60 && p[1] as i32 > p[2] as i32 + 40).count();
    let sum_g = |px: &[u8]| px.chunks(4).map(|p| p[1] as u64).sum::<u64>();
    println!("  green pixels: {} dark, {} glowing; green sum x1 {} x4 {}", green_px(&dark_frame), green_px(&glow), sum_g(&glow), sum_g(&bright));
    assert!(green_px(&glow) > green_px(&dark_frame) + 2000, "the stroke glows in the 3D view");
    assert!(sum_g(&bright) > sum_g(&glow), "a stronger emission setting glows brighter");

    // Export: an emission map for this set; none for a set that emits nothing.
    use crate::export::{self, Format, Padding, Settings};
    let folder = dir.join("emission_export");
    let _ = std::fs::remove_dir_all(&folder);
    let gltf = export::builtin_templates().into_iter().find(|t| t.name.starts_with("glTF")).unwrap();
    let settings = |name: &str| Settings {
        folder: folder.clone(),
        mesh_name: name.into(),
        project_name: "Test".into(),
        set_name: name.into(),
        udim: None,
        set_count: 1,
        format: Format::Png,
        depth: export::Depth::U8,
        size: None,
        padding: Padding::Infinite,
        normal_strength: 1.0,
        use_baked_normal: false,
    };
    let snap = export::snapshot(&engine, &rs.device, &rs.queue, mesh.clone());
    let files = export::export(&snap, &gltf, &settings("Glow")).expect("exports");
    let file = files.iter().find(|f| f.to_string_lossy().contains("emissive")).expect("an emission map");
    let img = image::open(file).unwrap().to_rgb8();
    let max_g = img.pixels().map(|p| p[1]).max().unwrap();
    println!("  {}: brightest green {max_g}", file.display());
    assert!(max_g > 200, "the emission map carries the stroke");

    let mut plain = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 64);
    plain.add_fill_layer(0, None, "Dark".into(), FillParams { mat: dark, ..Default::default() }, &mut undo);
    plain.composite();
    let snap = export::snapshot(&plain, &rs.device, &rs.queue, mesh.clone());
    let files = export::export(&snap, &gltf, &settings("Plain")).expect("exports");
    assert!(!files.iter().any(|f| f.to_string_lossy().contains("emissive")), "no emission map for a set that emits nothing: {files:?}");
}

/// A clean picture of a Painter project opened in Material Painter (`MP_SPP_SHOT=a.spp`): no
/// dialogs, the bakes done, rasterized and fully path traced, in `target/bake_test/spp/shot*.png`.
#[test]
#[ignore]
fn spp_screenshot() {
    use crate::app::PainterApp;
    let Ok(path) = std::env::var("MP_SPP_SHOT") else {
        println!("set MP_SPP_SHOT to a .spp file of your own");
        return;
    };
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    let ctx = harness.ctx.clone();
    harness.state_mut().test_open_spp(Path::new(&path), &ctx);
    let mut steps = 0;
    while !(harness.state().test_spp_done() && !harness.state().test_baking()) && steps < 50_000 {
        harness.run_steps(1);
        steps += 1;
    }
    assert!(harness.state().test_spp_done() && !harness.state().test_baking(), "imported and baked");
    harness.state_mut().test_close_dialogs();
    harness.run_steps(3);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/spp");
    std::fs::create_dir_all(&dir).unwrap();
    harness.render().expect("renders").save(dir.join("shot.png")).unwrap();
    harness.state_mut().test_ray_trace(true);
    let mut steps = 0;
    while !harness.state().test_ray_trace_done() && steps < 20_000 {
        harness.run_steps(1);
        steps += 1;
    }
    harness.run_steps(1);
    harness.render().expect("renders").save(dir.join("shot_raytraced.png")).unwrap();
}

/// Clone, smear and the stencil, painted in the 2D view of a plane whose UVs fill the
/// square (view pixels are texels): clone copies a red disc to the right, also on a
/// mask; smear drags a disc's edge along; a stencil lets paint through only its opaque
/// half, and with its colors on lays the image's blue down (a decal). Frames go to
/// `target/bake_test/brush_modes_*.png`.
#[test]
#[ignore]
fn clone_smear_and_stencil() {
    use crate::engine::{BrushPaint, CHANNELS, FillParams, MatValues, PaintMode, Stamp, StampUniform, Stencil};
    use crate::undo::{StrokeTarget, UndoStack};
    use glam::Vec2;

    let positions = vec![Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 1.0)];
    let uvs = vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)];
    let mesh = Mesh::from_parts("Plane".into(), positions, Some(vec![Vec3::Y; 4]), uvs, vec![0, 2, 1, 0, 3, 2]);
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 128u32;
    let n = res as f32;
    let env = crate::environment::EnvBaker::new(&rs.device).upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
    // The 2D view: 128 px showing the UV square, one texel per pixel.
    let su = |radius: f32| StampUniform {
        view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
        cam_pos: [0.0; 4],
        view: [n, n, 1.0, 0.0],
        view2d: [n, 0.0, 0.0, 0.0],
        brush: [radius, 0.9, 1.0, 0.0],
        clip: [crate::viewport::NEAR, crate::viewport::FAR, 0.0, 0.0],
        proj: [0.0, 0.0, 0.0, 0.0],
    };
    let stamp = |x: f32, y: f32| -> Stamp { [[x, y, 1.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4], [0.0, 0.0, 1.0, 0.0]] };
    let mut color_only = [false; CHANNELS];
    color_only[0] = true;
    let red = BrushPaint { mat: MatValues { color: [1.0, 0.0, 0.0], enabled: color_only, ..Default::default() }, ..Default::default() };
    let fresh = |engine: &mut Engine, undo: &mut UndoStack| {
        engine.layers.clear();
        let black = MatValues { color: [0.0; 3], ..Default::default() };
        engine.add_fill_layer(0, None, "Black".into(), FillParams { mat: black, ..Default::default() }, undo);
        engine.add_paint_layer(1, None, None, undo);
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    let final_color = |engine: &mut Engine, name: &str| {
        engine.composite();
        let px = read_texture(&rs.device, &rs.queue, engine.final_tex(0));
        image::save_buffer(dir.join(format!("brush_modes_{name}.png")), &px, res, res, image::ExtendedColorType::Rgba8).unwrap();
        px
    };
    let at = |px: &[u8], x: u32, y: u32| -> [u8; 3] {
        let i = ((y * res + x) * 4) as usize;
        [px[i], px[i + 1], px[i + 2]]
    };
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let mut undo = UndoStack::default();
    // The stamp pass binds the 3D view's depth (unused in the 2D view).
    let mut views = ViewRenderer::new(&rs);
    views.render_3d(&rs, [64, 64], &[&engine], &env, &gpu_mesh, &OrbitCam::default(), &ViewSettings::default(), None);
    let depth = views.view3d.depth_view();

    // Clone: a red disc at x 32, copied 64 texels to the right.
    fresh(&mut engine, &mut undo);
    assert!(engine.begin_stroke(1, StrokeTarget::Content, color_only, false));
    engine.stroke_step(&[stamp(32.0, 64.0)], su(16.0), depth, &red, None);
    engine.end_stroke();
    let clone = BrushPaint { mode: PaintMode::Clone([-0.5, 0.0]), ..Default::default() };
    assert!(engine.begin_stroke(1, StrokeTarget::Content, color_only, false));
    engine.stroke_step(&[stamp(96.0, 64.0)], su(20.0), depth, &clone, None);
    engine.end_stroke();
    let px = final_color(&mut engine, "clone");
    println!("  clone: source {:?}, copy {:?}, between {:?}", at(&px, 32, 64), at(&px, 96, 64), at(&px, 64, 64));
    assert!(at(&px, 96, 64)[0] > 200 && at(&px, 96, 64)[1] < 30, "the disc was copied");
    assert!(at(&px, 32, 64)[0] > 200, "the source stays");
    assert!(at(&px, 64, 64)[0] < 20, "nothing in between");

    // Clone on a mask: a red layer, a black disc painted on its mask, cloned right.
    fresh(&mut engine, &mut undo);
    assert!(engine.begin_stroke(1, StrokeTarget::Content, color_only, false));
    engine.stroke_step(&[stamp(64.0, 64.0)], su(200.0), depth, &red, None);
    engine.end_stroke();
    engine.add_mask(1, true, None, &mut undo);
    assert!(engine.begin_stroke(1, StrokeTarget::Mask, color_only, false));
    engine.stroke_step(&[stamp(32.0, 64.0)], su(16.0), depth, &BrushPaint { mask_value: 0.0, ..Default::default() }, None);
    engine.end_stroke();
    assert!(engine.begin_stroke(1, StrokeTarget::Mask, color_only, false));
    engine.stroke_step(&[stamp(96.0, 64.0)], su(20.0), depth, &clone, None);
    engine.end_stroke();
    let px = final_color(&mut engine, "clone_mask");
    println!("  mask clone: source {:?}, copy {:?}, between {:?}", at(&px, 32, 64), at(&px, 96, 64), at(&px, 64, 64));
    assert!(at(&px, 32, 64)[0] < 20 && at(&px, 96, 64)[0] < 20, "the mask's hole was copied");
    assert!(at(&px, 64, 64)[0] > 200, "the layer shows between");

    // Smear: a disc at x 32 (edge near 48), then the brush drags from 32 to 72.
    fresh(&mut engine, &mut undo);
    assert!(engine.begin_stroke(1, StrokeTarget::Content, color_only, false));
    engine.stroke_step(&[stamp(32.0, 64.0)], su(16.0), depth, &red, None);
    engine.end_stroke();
    let before = final_color(&mut engine, "smear_before");
    assert!(engine.begin_stroke(1, StrokeTarget::Content, color_only, false));
    let mut x = 32.0;
    let mut last: Option<f32> = None;
    while x <= 72.0 {
        let step = last.map_or(0.0, |l| x - l);
        let smear = BrushPaint { mode: PaintMode::Smear([-step / n, 0.0]), ..Default::default() };
        engine.stroke_step(&[stamp(x, 64.0)], su(12.0), depth, &smear, None);
        last = Some(x);
        x += 3.0;
    }
    engine.end_stroke();
    let px = final_color(&mut engine, "smear");
    println!("  smear at x 60: {:?} before, {:?} after", at(&before, 60, 64), at(&px, 60, 64));
    assert!(at(&before, 60, 64)[0] < 10, "nothing there before");
    assert!(at(&px, 60, 64)[0] > 60, "the paint was dragged along");
    assert!(at(&px, 60, 20)[0] < 10, "only along the stroke");

    // Stencil: a 64 px image at the center, its left half opaque blue, right half clear.
    let mut img = image::RgbaImage::new(64, 64);
    for (x, _, p) in img.enumerate_pixels_mut() {
        *p = if x < 32 { image::Rgba([0, 0, 255, 255]) } else { image::Rgba([0, 255, 0, 0]) };
    }
    let tex = Arc::new(crate::gpu::upload_mips(&rs.device, &rs.queue, img, wgpu::TextureFormat::Rgba8Unorm, "stencil"));
    let stencil = |colors: bool| Some(Stencil { tex: tex.clone(), uniform: [64.0, 64.0, 32.0, 32.0, 1.0, 0.0, 1.0, 0.0], colors });
    for (colors, name) in [(false, "stencil"), (true, "decal")] {
        fresh(&mut engine, &mut undo);
        assert!(engine.begin_stroke(1, StrokeTarget::Content, color_only, false));
        let paint = BrushPaint { mat: red.mat, stencil: stencil(colors), ..Default::default() };
        engine.stroke_step(&[stamp(64.0, 64.0)], su(60.0), depth, &paint, None);
        engine.end_stroke();
        let px = final_color(&mut engine, name);
        println!("  {name}: opaque half {:?}, clear half {:?}, outside {:?}", at(&px, 48, 64), at(&px, 80, 64), at(&px, 16, 64));
        let want = if colors { [0, 0, 255] } else { [255, 0, 0] };
        let got = at(&px, 48, 64);
        assert!((0..3).all(|k| (got[k] as i32 - want[k] as i32).abs() < 40), "{name}: the opaque half takes paint ({got:?})");
        assert!(at(&px, 80, 64).iter().all(|&v| v < 20), "{name}: the clear half blocks it");
        assert!(at(&px, 16, 64).iter().all(|&v| v < 20), "{name}: nothing outside the image");
    }
}

/// Delete removes what the layer stack highlights: the mask, then the layer. Both undo, and
/// the key leaves the stack alone outside the paint workspace.
#[test]
#[ignore]
fn delete_key_removes_the_selected_mask_or_layer() {
    use crate::app::{PainterApp, Workspace};
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    harness.run_steps(2);
    let idx = harness.state_mut().test_add_masked_fill();
    let count = idx + 1;
    let state = |h: &mut egui_kittest::Harness<'_, PainterApp>| {
        let e = h.state_mut().test_engine_mut();
        (e.layers.len(), e.layers.get(idx).is_some_and(|l| l.mask.is_some()))
    };
    let press = |h: &mut egui_kittest::Harness<'_, PainterApp>| {
        h.key_press(egui::Key::Delete);
        h.run_steps(3);
    };
    harness.state_mut().test_select(idx, true);
    harness.state_mut().set_workspace(Workspace::Designer);
    harness.run_steps(2);
    press(&mut harness);
    assert_eq!(state(&mut harness), (count, true), "nothing goes in the designer");
    harness.state_mut().set_workspace(Workspace::Paint);
    harness.run_steps(2);

    press(&mut harness);
    assert_eq!(state(&mut harness), (count, false), "only the mask goes");
    harness.state_mut().test_undo_step();
    assert_eq!(state(&mut harness), (count, true), "undo brings the mask back");

    harness.state_mut().test_select(idx, false);
    press(&mut harness);
    assert_eq!(state(&mut harness), (count - 1, false), "the layer goes");
    harness.state_mut().test_undo_step();
    assert_eq!(state(&mut harness), (count, true), "undo brings the layer back with its mask");
}

/// Up and Down step the views; a bake with its window open shows the baked model, and closing
/// the window goes back to the material. The export window has no GLB button (File has it).
/// Saves pictures to `target/bake_test/ui/`.
#[test]
#[ignore]
fn arrows_step_views_and_a_bake_shows_the_model() {
    use crate::app::PainterApp;
    use egui_kittest::kittest::Queryable;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();

    let press = |harness: &mut egui_kittest::Harness<'_, PainterApp>, key| {
        harness.key_press(key);
        harness.run_steps(2);
        harness.state().test_view_mode()
    };
    use egui::Key::{ArrowDown, ArrowUp};
    assert_eq!(press(&mut harness, ArrowDown), ViewMode::BaseColor);
    assert_eq!(press(&mut harness, ArrowDown), ViewMode::Roughness);
    assert_eq!(press(&mut harness, ArrowUp), ViewMode::BaseColor);
    assert_eq!(press(&mut harness, ArrowUp), ViewMode::Material);
    assert_eq!(press(&mut harness, ArrowUp), ViewMode::MissedRays, "wraps to the end");
    assert_eq!(press(&mut harness, ArrowDown), ViewMode::Material);

    let ctx = harness.ctx.clone();
    let start = std::time::Instant::now();
    while !harness.state_mut().test_bake_in_window(&ctx) {
        harness.run_steps(1);
        assert!(start.elapsed().as_secs() < 120, "the bake finishes");
    }
    harness.run_steps(4);
    assert_eq!(harness.state().test_view_mode(), ViewMode::BakedModel);
    harness.render().expect("renders").save(dir.join("baked_model.png")).unwrap();
    assert_eq!(press(&mut harness, ArrowDown), ViewMode::Map(0));
    harness.render().expect("renders").save(dir.join("baked_ao.png")).unwrap();
    assert_eq!(press(&mut harness, ArrowUp), ViewMode::BakedModel);
    harness.state_mut().test_set_bake_window(false);
    harness.run_steps(2);
    assert_eq!(harness.state().test_view_mode(), ViewMode::Material);

    harness.get_by_label("File").click();
    harness.run_steps(4);
    harness.get_by_label_contains("Export GLB model");
    harness.render().expect("renders").save(dir.join("file_menu.png")).unwrap();
    harness.key_press(egui::Key::Escape);
    harness.run_steps(4);
    harness.state_mut().test_open_export();
    harness.run_steps(4);
    assert!(harness.query_by_label_contains("GLB").is_none());
    harness.render().expect("renders").save(dir.join("export.png")).unwrap();
}

/// The bake window's texture size: picking one there changes the texture set, and the maps
/// baked after it have that size, also when a live preview covered the bake. Saves pictures
/// to `target/bake_test/ui/`.
#[test]
#[ignore]
fn bake_window_picks_the_texture_size() {
    use crate::app::PainterApp;
    use egui_kittest::kittest::Queryable;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1300.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();

    type H<'a> = egui_kittest::Harness<'a, PainterApp>;
    let wait = |harness: &mut H<'_>, what: &str, done: &dyn Fn(&PainterApp) -> bool| {
        let start = std::time::Instant::now();
        while !done(harness.state()) {
            harness.run_steps(1);
            assert!(start.elapsed().as_secs() < 60, "{what}");
        }
        harness.run_steps(4);
    };
    // The texture set panel behind the window has the same dropdown: take the one level with
    // the window's label.
    let pick = |harness: &mut H<'_>, from: u32, to: u32| {
        let row = harness.get_by_label("Texture size").rect().center().y;
        let shown = format!("{from} x {from}");
        harness.query_all_by_value(&shown).find(|n| (n.rect().center().y - row).abs() < 6.0).expect("the size dropdown").click();
        harness.run_steps(4);
        harness.get_by_label(&format!("{to} x {to}")).click();
        harness.run_steps(4);
    };
    let bake = |harness: &mut H<'_>| {
        harness.get_by_label(&crate::theme::with_icon(crate::icons::FIRE, "Bake")).click();
        harness.run_steps(2);
        wait(harness, "the bake finishes", &|app| !app.test_baking());
    };

    // Start from a set never baked (preferences may bake on load).
    harness.state_mut().test_pick_size(256);
    harness.run_steps(2);
    wait(&mut harness, "the start-up bake finishes", &|app| !app.test_baking());
    harness.state_mut().test_forget_bake();
    harness.state_mut().test_set_bake_window(true);
    wait(&mut harness, "a preview at 256", &|app| app.test_preview_shown());
    harness.render().expect("renders").save(dir.join("bake_size_small.png")).unwrap();

    // Only a preview so far: picking a size must not bake by itself.
    pick(&mut harness, 256, 1024);
    assert_eq!(harness.state().test_bake_size().0, 1024);
    assert!(!harness.state().test_baking());
    bake(&mut harness);
    assert_eq!(harness.state().test_bake_size(), (1024, Some((1024, 1024))));
    harness.render().expect("renders").save(dir.join("bake_size.png")).unwrap();

    // A preview over that bake: picking a size bakes again at it, and neither the preview
    // nor the old bake comes back.
    harness.state_mut().test_nudge_bake_setting();
    wait(&mut harness, "a preview over the bake", &|app| app.test_preview_shown());
    pick(&mut harness, 1024, 2048);
    wait(&mut harness, "the re-bake finishes", &|app| !app.test_baking());
    assert_eq!(harness.state().test_bake_size(), (2048, Some((2048, 2048))));
    bake(&mut harness);
    harness.state_mut().test_nudge_bake_setting();
    wait(&mut harness, "a preview at 2048", &|app| app.test_preview_shown());
    harness.state_mut().test_set_bake_window(false);
    harness.run_steps(4);
    assert!(harness.state().test_preview_ended());
    assert_eq!(harness.state().test_bake_size(), (2048, Some((2048, 2048))));

    // Changed (from the texture set panel) while a first bake runs: it starts again.
    harness.state_mut().test_pick_size(512);
    wait(&mut harness, "the re-bake finishes", &|app| !app.test_baking());
    let ctx = harness.ctx.clone();
    harness.state_mut().test_start_first_bake(&ctx);
    harness.state_mut().test_pick_size(1024);
    harness.run_steps(1);
    wait(&mut harness, "the restarted bake finishes", &|app| !app.test_baking());
    assert_eq!(harness.state().test_bake_size(), (1024, Some((1024, 1024))));
}

/// The app's own GLB export of its start scene, mesh maps baked, to `target/bake_test/glb_app/`.
#[test]
#[ignore]
fn app_exports_a_glb() {
    use crate::app::PainterApp;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/glb_app");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ball.glb");
    let _ = std::fs::remove_file(&path);
    let ctx = harness.ctx.clone();
    let start = std::time::Instant::now();
    while !harness.state_mut().test_export_glb(&path, &ctx) {
        harness.run_steps(1);
        assert!(start.elapsed().as_secs() < 120, "the export finishes");
    }
    assert!(std::fs::metadata(&path).unwrap().len() > 100_000);
}

/// A GLB of a two-material mesh: read back, it has a material per texture set, the mesh in
/// its original units, and the same pixels as the glTF texture template writes.
#[test]
#[ignore]
fn glb_holds_the_model_and_its_textures() {
    use crate::engine::{EMISSION, FillParams, OPACITY};
    use crate::export::{self, Format, Padding, Settings};
    let rs = render_state();
    let mut mesh = crate::mesh::set_tests::split_plane();
    // As if imported far from the origin in centimeters.
    mesh.center = glam::Vec3::new(10.0, 20.0, 30.0);
    mesh.scale = 0.01;
    let mesh = Arc::new(mesh);
    assert_eq!(mesh.sets.len(), 2);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/glb");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let template = export::builtin_templates().into_iter().find(|t| t.name.starts_with("glTF")).unwrap();

    let mut undo = crate::undo::UndoStack::default();
    let (mut images, mut files) = (Vec::new(), Vec::new());
    for (k, set) in mesh.sets.iter().enumerate() {
        let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
        let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), 256);
        let mut fill = FillParams::default();
        fill.mat.color = if k == 0 { [0.8, 0.2, 0.1] } else { [0.1, 0.3, 0.9] };
        fill.mat.rough = 0.3;
        fill.mat.metal = k as f32;
        if k == 1 {
            fill.mat.enabled[OPACITY] = true;
            fill.mat.opacity = 0.5;
            fill.mat.enabled[EMISSION] = true;
            fill.mat.emission = [0.0, 1.0, 0.5];
        }
        engine.add_fill_layer(0, None, "Fill".into(), fill, &mut undo);
        engine.composite();
        let snap = export::snapshot(&engine, &rs.device, &rs.queue, mesh.clone());
        let settings = Settings {
            folder: dir.clone(),
            mesh_name: "Plane".into(),
            project_name: "Test".into(),
            set_name: set.name.clone(),
            udim: None,
            set_count: 2,
            format: Format::Png,
            depth: export::Depth::U8,
            size: Some(128),
            padding: Padding::Infinite,
            normal_strength: 1.0,
            use_baked_normal: false,
        };
        files.push(export::export(&snap, &template, &settings).expect("exports"));
        images.push(export::pbr_images(&snap, &settings).expect("images"));
    }
    let path = dir.join("plane.glb");
    crate::glb::write(&path, &mesh, &images).expect("writes");

    let glb = std::fs::read(&path).unwrap();
    let u32_at = |i: usize| u32::from_le_bytes(glb[i..i + 4].try_into().unwrap()) as usize;
    assert_eq!((&glb[..4], u32_at(4), u32_at(8)), (&b"glTF"[..], 2, glb.len()));
    let json_len = u32_at(12);
    assert_eq!((&glb[16..20], json_len % 4), (&b"JSON"[..], 0));
    let doc: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).unwrap();
    let bin = &glb[28 + json_len..];
    assert_eq!((&glb[24 + json_len..28 + json_len], u32_at(20 + json_len)), (&b"BIN\0"[..], bin.len()));
    let at = |v: &serde_json::Value| v.as_u64().unwrap() as usize;
    let view = |i: usize| {
        let v = &doc["bufferViews"][i];
        &bin[at(&v["byteOffset"])..at(&v["byteOffset"]) + at(&v["byteLength"])]
    };
    let floats = |i: usize| -> Vec<f32> {
        view(at(&doc["accessors"][i]["bufferView"])).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    };

    let prims = doc["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(prims.len(), 2);
    let attr = |name: &str| floats(at(&prims[0]["attributes"][name]));
    let (pos, nrm, tan, uv) = (attr("POSITION"), attr("NORMAL"), attr("TANGENT"), attr("TEXCOORD_0"));
    assert_eq!(uv.len() / 2, mesh.vertices.len());
    let want = glam::Vec3::from_array(mesh.vertices[0].pos) * 100.0 + mesh.center;
    assert!((glam::Vec3::from_slice(&pos[..3]) - want).length() < 1e-3, "original units and placement");
    let mut tris = 0;
    for prim in prims {
        let idx: Vec<usize> = view(at(&doc["accessors"][at(&prim["indices"])]["bufferView"])).chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).collect();
        tris += idx.len() / 3;
        // The bitangent (normal x tangent * w) points up the texture: against v.
        for t in idx.chunks_exact(3) {
            let v3 = |a: &[f32], i: usize| glam::Vec3::from_slice(&a[i * 3..i * 3 + 3]);
            let st = |i: usize| glam::Vec2::new(uv[i * 2], uv[i * 2 + 1]);
            let (e1, e2) = (v3(&pos, t[1]) - v3(&pos, t[0]), v3(&pos, t[2]) - v3(&pos, t[0]));
            let (d1, d2) = (st(t[1]) - st(t[0]), st(t[2]) - st(t[0]));
            let down = (e2 * d1.x - e1 * d2.x) / d1.perp_dot(d2);
            let i = t[0];
            let bitangent = v3(&nrm, i).cross(glam::Vec3::from_slice(&tan[i * 4..i * 4 + 3])) * tan[i * 4 + 3];
            assert!(bitangent.dot(down) < 0.0, "tangent handedness");
        }
    }
    assert_eq!(tris, mesh.triangle_count());

    let image = |tex: &serde_json::Value| {
        let source = at(&doc["textures"][at(&tex["index"])]["source"]);
        image::load_from_memory(view(at(&doc["images"][source]["bufferView"]))).unwrap()
    };
    for (k, set) in mesh.sets.iter().enumerate() {
        let m = &doc["materials"][at(&prims[k]["material"])];
        assert_eq!(m["name"], set.name.as_str());
        assert_eq!(m["alphaMode"] == "BLEND", k == 1, "only the see-through set blends");
        assert_eq!(m["emissiveTexture"].is_object(), k == 1, "only the glowing set emits");
        let pbr = &m["pbrMetallicRoughness"];
        for (name, tex) in [
            ("baseColor", &pbr["baseColorTexture"]),
            ("occlusionRoughnessMetallic", &pbr["metallicRoughnessTexture"]),
            ("normal", &m["normalTexture"]),
            ("emissive", &m["emissiveTexture"]),
        ] {
            let file = files[k].iter().find(|f| f.to_string_lossy().ends_with(&format!("_{name}.png")));
            assert_eq!(file.is_some(), tex.is_object(), "{name}");
            let Some(file) = file else { continue };
            let (a, b) = (image::open(file).unwrap(), image(tex));
            assert_eq!((b.width(), b.color()), (128, a.color()), "{name}");
            assert!(a.as_bytes() == b.as_bytes(), "{name} of {} differs from the exported file", set.name);
        }
    }
}

/// Blender controls in the running UI: the middle button navigates, the wheel and keypad
/// views work, F resizes the brush, neither the middle nor the right button paints, and
/// the app's own controls still behave as before. Saves pictures to
/// `target/bake_test/ui/controls_*.png`; the axis views use `target/bake_test/sides.fbx`
/// (a cube labeled with Blender's view names, exported with Blender's FBX defaults) if
/// it is there.
#[test]
#[ignore]
fn blender_controls_drive_the_views() {
    use crate::app::PainterApp;
    use egui::{Event, Key, Modifiers, PointerButton as B};
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    type H<'a> = egui_kittest::Harness<'a, PainterApp>;
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    harness.state_mut().test_set_controls("blender");
    harness.state_mut().test_add_paint_layer();
    harness.run_steps(3);
    // The startup bake's progress bar takes a few pixels from the views while it shows.
    let start = std::time::Instant::now();
    while harness.state().test_baking() {
        harness.run_steps(1);
        assert!(start.elapsed().as_secs() < 120, "the bake finishes");
    }
    harness.run_steps(3);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();
    let shot = |h: &mut H<'_>, name: &str| h.render().expect("renders").save(dir.join(format!("controls_{name}.png"))).unwrap();

    let event = |h: &mut H<'_>, e: Event| {
        h.input_mut().events.push(e);
        h.run_steps(1);
    };
    let button = |h: &mut H<'_>, pos, button, pressed, mods| {
        event(h, Event::PointerButton { pos, button, pressed, modifiers: mods });
    };
    let drag = |h: &mut H<'_>, b, mods: Modifiers, from: egui::Pos2, by: egui::Vec2| {
        event(h, Event::ModifiersChanged(mods));
        event(h, Event::PointerMoved(from));
        button(h, from, b, true, mods);
        for i in 1..=8 {
            event(h, Event::PointerMoved(from + by * (i as f32 / 8.0)));
        }
        button(h, from + by, b, false, mods);
        event(h, Event::ModifiersChanged(Modifiers::NONE));
        h.run_steps(1);
    };
    let key = |h: &mut H<'_>, k, mods: Modifiers| {
        if mods.any() {
            h.key_press_modifiers(mods, k);
        } else {
            h.key_press(k);
        }
        h.run_steps(2);
    };
    let pad = |h: &mut H<'_>, k, mods| {
        crate::pen::test_note_key(k, true);
        key(h, k, mods);
        crate::pen::test_note_key(k, false);
    };
    let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
    let none = Modifiers::NONE;

    let rect = harness.state().test_view_rect().expect("the 3D view");
    let center = rect.center();
    event(&mut harness, Event::PointerMoved(center));
    let untouched = harness.state().test_undo_serial();

    // MMB orbits, 0.4 degrees per pixel, and over the top.
    harness.state_mut().test_set_camera(0.0, 0.0, 5.0);
    drag(&mut harness, B::Middle, none, center, egui::vec2(100.0, 50.0));
    let (yaw, pitch, dist, _) = harness.state().test_camera();
    assert!(near(yaw, -40f32.to_radians()) && near(pitch, 20f32.to_radians()) && near(dist, 5.0), "orbit: {yaw} {pitch} {dist}");
    harness.state_mut().test_set_camera(0.0, 1.5, 5.0);
    drag(&mut harness, B::Middle, none, center, egui::vec2(0.0, 100.0));
    assert!(harness.state().test_camera().1 > 2.0, "over the top");

    // Shift+MMB pans with the point under the cursor; Ctrl+MMB zooms; the wheel steps.
    harness.state_mut().test_set_camera(0.3, 0.2, 5.0);
    harness.run_steps(1);
    let held = harness.state().test_hit(center).expect("the mesh is in the middle");
    let by = egui::vec2(90.0, -60.0);
    drag(&mut harness, B::Middle, Modifiers::SHIFT, center, by);
    let after = harness.state().test_project(held);
    assert!(after.distance(center + by) < 1.5, "pan: {after:?} {:?}", center + by);
    assert!(near(harness.state().test_camera().0, 0.3), "panning doesn't turn");
    harness.state_mut().test_set_camera(0.3, 0.2, 5.0);
    drag(&mut harness, B::Middle, Modifiers::CTRL, center, egui::vec2(0.0, -100.0));
    let dist = harness.state().test_camera().2;
    assert!(near(dist, 5.0 * (-0.6f32).exp()), "up is closer: {dist}");
    harness.state_mut().test_set_camera(0.3, 0.2, 5.0);
    event(&mut harness, Event::PointerMoved(center));
    event(
        &mut harness,
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, 1.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: none,
        },
    );
    harness.run_steps(20);
    let dist = harness.state().test_camera().2;
    assert!(near(dist, 5.0 / 1.2), "one notch: {dist}");

    // Keypad views; the top row keeps picking tools.
    harness.state_mut().test_set_camera(0.3, 0.2, 5.0);
    key(&mut harness, Key::Num1, none);
    assert!(near(harness.state().test_camera().0, 0.3), "the top row doesn't turn the view");
    pad(&mut harness, Key::Num4, none);
    assert!(near(harness.state().test_camera().0, 0.3 - 15f32.to_radians()));
    pad(&mut harness, Key::Num8, none);
    assert!(near(harness.state().test_camera().1, 0.2 + 15f32.to_radians()));
    pad(&mut harness, Key::Num9, none);
    assert!(near(harness.state().test_camera().0, 0.3 - 15f32.to_radians() + std::f32::consts::PI - std::f32::consts::TAU));
    let half = std::f32::consts::FRAC_PI_2;
    for (k, mods, yaw, pitch) in [
        (Key::Num1, Modifiers::CTRL, std::f32::consts::PI, 0.0),
        (Key::Num3, Modifiers::CTRL, -half, 0.0),
        (Key::Num7, Modifiers::CTRL, 0.0, -half),
        (Key::Num3, none, half, 0.0),
    ] {
        pad(&mut harness, k, mods);
        let cam = harness.state().test_camera();
        assert!(near(cam.0, yaw) && near(cam.1, pitch), "{k:?}: {cam:?}");
    }
    pad(&mut harness, Key::Plus, none);
    assert!(near(harness.state().test_camera().2, 5.0 / 1.2));
    key(&mut harness, Key::Home, none);
    assert!(near(harness.state().test_camera().2, 5.2), "framed");
    assert_eq!(harness.state().test_undo_serial(), untouched, "navigating painted nothing");

    // F: move to resize, click to keep.
    let size = harness.state().test_brush()[0];
    event(&mut harness, Event::PointerMoved(center));
    key(&mut harness, Key::F, none);
    assert!(harness.state().test_radial_or_menu().0);
    event(&mut harness, Event::PointerMoved(center + egui::vec2(40.0, 0.0)));
    harness.run_steps(1);
    shot(&mut harness, "resize");
    assert!(near(harness.state().test_brush()[0], size + 80.0));
    button(&mut harness, center + egui::vec2(40.0, 0.0), B::Primary, true, none);
    event(&mut harness, Event::PointerMoved(center + egui::vec2(60.0, 30.0)));
    button(&mut harness, center + egui::vec2(60.0, 30.0), B::Primary, false, none);
    harness.run_steps(2);
    assert!(!harness.state().test_radial_or_menu().0);
    assert!(near(harness.state().test_brush()[0], size + 80.0), "kept");
    assert_eq!(harness.state().test_undo_serial(), untouched, "the confirming click painted nothing");
    // Escape and the right button put the old size back.
    for cancel_with_mouse in [false, true] {
        event(&mut harness, Event::PointerMoved(center));
        key(&mut harness, Key::F, none);
        event(&mut harness, Event::PointerMoved(center - egui::vec2(25.0, 0.0)));
        assert!(near(harness.state().test_brush()[0], size + 30.0));
        if cancel_with_mouse {
            button(&mut harness, center, B::Secondary, true, none);
            button(&mut harness, center, B::Secondary, false, none);
        } else {
            harness.key_press(Key::Escape);
        }
        harness.run_steps(2);
        assert_eq!(harness.state().test_radial_or_menu(), (false, false), "no menu from the cancelling click");
        assert!(near(harness.state().test_brush()[0], size + 80.0), "restored");
    }
    // Shift+F: flow, stronger toward the left. Enter keeps it.
    event(&mut harness, Event::PointerMoved(center));
    key(&mut harness, Key::F, Modifiers::SHIFT);
    event(&mut harness, Event::PointerMoved(center + egui::vec2(82.5, 0.0)));
    key(&mut harness, Key::Enter, none);
    assert!(near(harness.state().test_brush()[1], 0.5), "flow: {}", harness.state().test_brush()[1]);
    key(&mut harness, Key::F, Modifiers::SHIFT);
    event(&mut harness, Event::PointerMoved(center - egui::vec2(82.5, 0.0)));
    key(&mut harness, Key::Enter, none);

    // The right and middle buttons never paint.
    for (b, mods) in [(B::Middle, none), (B::Secondary, none), (B::Secondary, Modifiers::SHIFT), (B::Secondary, Modifiers::CTRL)] {
        drag(&mut harness, b, mods, center, egui::vec2(30.0, 20.0));
    }
    let before = harness.state().test_camera();
    drag(&mut harness, B::Secondary, none, center, egui::vec2(60.0, 0.0));
    assert_eq!(harness.state().test_camera(), before, "the right button doesn't orbit");
    assert_eq!(harness.state().test_undo_serial(), untouched);
    // A right click opens the brush settings; a click beside them only closes them.
    event(&mut harness, Event::PointerMoved(center));
    button(&mut harness, center, B::Secondary, true, none);
    button(&mut harness, center, B::Secondary, false, none);
    harness.run_steps(3);
    assert!(harness.state().test_radial_or_menu().1, "the brush menu");
    shot(&mut harness, "brush_menu");
    let beside = center - egui::vec2(100.0, 0.0);
    drag(&mut harness, B::Primary, none, beside, egui::vec2(20.0, 0.0));
    assert!(!harness.state().test_radial_or_menu().1);
    assert_eq!(harness.state().test_undo_serial(), untouched);

    // Z: the shading menu; 4 there is the wireframe. Shift+Z is the wireframe outright.
    key(&mut harness, Key::Z, none);
    shot(&mut harness, "shading_menu");
    let wire = harness.state().test_symmetry_and_wire().1;
    key(&mut harness, Key::Num4, none);
    assert_eq!(harness.state().test_symmetry_and_wire().1, !wire);
    assert!(!harness.state().test_radial_or_menu().1);
    key(&mut harness, Key::Z, Modifiers::SHIFT);
    assert_eq!(harness.state().test_symmetry_and_wire().1, wire);

    // LMB paints, Ctrl+LMB erases.
    drag(&mut harness, B::Primary, none, center, egui::vec2(60.0, 0.0));
    let painted = harness.state().test_undo_serial();
    assert_ne!(painted, untouched, "LMB paints");
    drag(&mut harness, B::Primary, Modifiers::CTRL, center, egui::vec2(60.0, 0.0));
    assert_ne!(harness.state().test_undo_serial(), painted, "Ctrl+LMB erases");

    // The 2D view: MMB pans, the wheel zooms about the cursor, Home frames it.
    let flat = harness.state().test_2d_rect().expect("the 2D view");
    let (zoom, pan) = harness.state().test_cam2d();
    drag(&mut harness, B::Middle, none, flat.center(), egui::vec2(50.0, 30.0));
    let moved = harness.state().test_cam2d();
    assert!(moved.0 == zoom && moved.1.distance(pan + glam::Vec2::new(50.0, 30.0)) < 1e-3, "{moved:?}");
    event(
        &mut harness,
        Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, 1.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: none,
        },
    );
    harness.run_steps(2);
    assert!(near(harness.state().test_cam2d().0 / zoom, 1.25));
    key(&mut harness, Key::Home, none);
    assert!(near(harness.state().test_cam2d().0, zoom) && harness.state().test_cam2d().1 == glam::Vec2::ZERO);

    // Ctrl+Space maximizes the view under the cursor and back; N and T hide panels.
    key(&mut harness, Key::Space, Modifiers::CTRL);
    assert_eq!(harness.state().test_layout(), 2);
    key(&mut harness, Key::Space, Modifiers::CTRL);
    assert_eq!(harness.state().test_layout(), 0);
    key(&mut harness, Key::N, none);
    key(&mut harness, Key::T, none);
    harness.run_steps(2);
    assert_eq!(harness.state().test_sidebar_and_toolbar_hidden(), (true, true));
    shot(&mut harness, "no_panels");
    assert!(harness.state().test_view_rect().unwrap().width() > rect.width(), "the views take the room");
    key(&mut harness, Key::N, none);
    key(&mut harness, Key::T, none);
    harness.run_steps(2);
    assert_eq!(harness.state().test_view_rect(), Some(rect));

    // Help and preferences.
    key(&mut harness, Key::F1, none);
    harness.run_steps(3);
    shot(&mut harness, "help");
    key(&mut harness, Key::F1, none);
    harness.state_mut().test_show_windows(false, true);
    harness.run_steps(4);
    shot(&mut harness, "preferences");
    harness.state_mut().test_show_windows(false, false);

    // The axis views, with the labeled cube when it's there.
    let sides = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/sides.fbx");
    if sides.exists() {
        let ctx = harness.ctx.clone();
        harness.state_mut().test_load_mesh(Mesh::load_file(&sides).expect("loads"), &ctx);
    }
    key(&mut harness, Key::F2, none);
    harness.run_steps(3);
    let middle = harness.state().test_view_rect().unwrap().center();
    event(&mut harness, Event::PointerMoved(middle));
    for (k, name) in [(Key::Num1, "front"), (Key::Num3, "right"), (Key::Num7, "top")] {
        pad(&mut harness, k, none);
        harness.run_steps(3);
        shot(&mut harness, name);
    }
    key(&mut harness, Key::F5, none);

    // The app's own controls: as before.
    harness.state_mut().test_set_controls("material_painter");
    harness.run_steps(3);
    let rect = harness.state().test_view_rect().unwrap();
    let center = rect.center();
    harness.state_mut().test_set_camera(0.0, 0.0, 5.0);
    drag(&mut harness, B::Secondary, none, center, egui::vec2(80.0, 0.0));
    let (yaw, pitch, ..) = harness.state().test_camera();
    assert!(yaw < -0.4 && yaw > -0.65 && near(pitch, 0.0), "RMB orbits: {yaw}");
    drag(&mut harness, B::Secondary, none, center, egui::vec2(0.0, 600.0));
    assert!(near(harness.state().test_camera().1, 1.55), "and stops short of the pole");
    let target = harness.state().test_camera().3;
    drag(&mut harness, B::Middle, none, center, egui::vec2(50.0, 0.0));
    assert!(harness.state().test_camera().3.distance(target) > 0.1, "MMB pans");
    let yaw = harness.state().test_camera().0;
    pad(&mut harness, Key::Num1, none);
    assert_eq!(harness.state().test_camera().0, yaw, "the keypad picks tools here");
    key(&mut harness, Key::F, none);
    assert_eq!(harness.state().test_radial_or_menu(), (false, false));
    assert!(near(harness.state().test_camera().2, 5.2) && harness.state().test_camera().3 == Vec3::ZERO, "F frames");
    button(&mut harness, center, B::Secondary, true, none);
    button(&mut harness, center, B::Secondary, false, none);
    harness.run_steps(2);
    assert_eq!(harness.state().test_radial_or_menu(), (false, false), "no brush menu");
    harness.state_mut().test_set_controls("blender");
    harness.run_steps(2);
}

/// Blender's node editor keys in the Material Designer: A selects all, Shift+D
/// duplicates, X deletes, Shift+A opens the add menu.
#[test]
#[ignore]
fn blender_keys_in_the_graph_editor() {
    use crate::app::{PainterApp, Workspace};
    use egui::{Key, Modifiers};
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    harness.state_mut().test_set_controls("blender");
    harness.state_mut().test_add_graph_layer();
    harness.run_steps(2);
    harness.state_mut().set_workspace(Workspace::Designer);
    harness.run_steps(4);
    harness.hover_at(egui::pos2(800.0, 500.0));
    harness.run_steps(2);
    let (nodes, ..) = harness.state().test_graph();
    assert!(nodes > 0, "a graph is open");
    harness.key_press(Key::A);
    harness.run_steps(2);
    assert_eq!(harness.state().test_graph().1, nodes, "A selects all");
    harness.key_press_modifiers(Modifiers::SHIFT, Key::D);
    harness.run_steps(2);
    assert_eq!(harness.state().test_graph().0, nodes * 2, "Shift+D duplicates");
    harness.key_press(Key::X);
    harness.run_steps(2);
    assert_eq!(harness.state().test_graph().0, nodes, "X deletes the copies");
    harness.key_press_modifiers(Modifiers::SHIFT, Key::A);
    harness.run_steps(2);
    assert!(harness.state().test_graph().2, "Shift+A opens the add menu");
}

/// The tabs of the workspaces besides painting are hidden until turned on; an
/// open one keeps its tab, so there is a way back.
#[test]
#[ignore]
fn workspace_tabs_are_optional() {
    use crate::app::{PainterApp, Workspace};
    use egui::{Key, Modifiers};
    use egui_kittest::kittest::Queryable;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    let tabs = |h: &egui_kittest::Harness<PainterApp>| ["Material Paint", "Material Designer", "Shader Maker"].map(|t| h.query_by_label_contains(t).is_some());
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();
    harness.state_mut().test_set_tabs(false, false);
    harness.run_steps(3);
    assert_eq!(tabs(&harness), [false; 3], "one workspace needs no tabs");
    harness.render().expect("renders").save(dir.join("tabs_hidden.png")).unwrap();
    harness.key_press_modifiers(Modifiers::COMMAND, Key::PageDown);
    harness.run_steps(3);
    assert!(harness.state().test_workspace() == Workspace::Paint, "Ctrl+PageDown skips hidden workspaces");
    harness.state_mut().set_workspace(Workspace::Designer);
    harness.run_steps(3);
    assert_eq!(tabs(&harness), [true, true, false], "the open workspace keeps its tab");
    harness.state_mut().set_workspace(Workspace::Paint);
    harness.state_mut().test_set_tabs(true, true);
    harness.run_steps(3);
    assert_eq!(tabs(&harness), [true; 3]);
    harness.state_mut().test_set_tabs(false, false);
    harness.run_steps(2);
}

/// Like [`render_state`], with the timer the path tracer batches samples by.
fn timed_render_state() -> egui_wgpu::RenderState {
    let mut rs = render_state();
    let features = rs.adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
    let desc = wgpu::DeviceDescriptor { required_limits: rs.adapter.limits(), required_features: features, ..Default::default() };
    let mut request = std::pin::pin!(rs.adapter.request_device(&desc));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let (device, queue) = loop {
        if let std::task::Poll::Ready(r) = std::future::Future::poll(request.as_mut(), &mut cx) {
            break r.expect("a GPU device");
        }
    };
    rs.renderer = Arc::new(egui::mutex::RwLock::new(egui_wgpu::Renderer::new(&device, rs.target_format, Default::default())));
    (rs.device, rs.queue) = (device, queue);
    rs
}

struct Traced {
    rs: egui_wgpu::RenderState,
    ctx: egui::Context,
    rt: crate::raytrace::RayTracer,
    env: crate::environment::Environment,
    view: ViewSettings,
}

/// What it took to finish a picture.
struct Run {
    /// Until the first clean picture of the view was there (denoise on).
    clean: Option<f32>,
    done: f32,
    frames: u32,
}

impl Traced {
    fn new(mesh: &Mesh, rs: egui_wgpu::RenderState) -> Traced {
        let mut rt = crate::raytrace::RayTracer::new(&rs);
        rt.set_mesh(&rs.device, mesh, &crate::bvh::Bvh::from_mesh(mesh));
        let env = crate::environment::EnvBaker::new(&rs.device)
            .upload(&rs, &crate::environment::decode(&crate::environment::EnvSource::Builtin(0)).unwrap());
        Traced { rs, ctx: egui::Context::default(), rt, env, view: ViewSettings::default() }
    }

    fn frame(&mut self, size: [u32; 2], engines: &[&Engine], cam: &OrbitCam, settings: &crate::raytrace::RtSettings) -> bool {
        let more = self.rt.render(&self.ctx, &self.rs, size, engines, &self.env, cam, &self.view, settings);
        self.rs.device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
        more
    }

    /// Renders until the picture is finished, as fast as it goes or `paced`
    /// like a 60 Hz window (for times).
    fn finish(&mut self, size: [u32; 2], engines: &[&Engine], cam: &OrbitCam, settings: &crate::raytrace::RtSettings, paced: bool) -> Run {
        let start = std::time::Instant::now();
        let (mut clean, mut frames) = (None, 0);
        loop {
            let began = std::time::Instant::now();
            let more = self.frame(size, engines, cam, settings);
            frames += 1;
            if clean.is_none() && self.rt.test_denoised().is_some() {
                clean = Some(start.elapsed().as_secs_f32());
            }
            if !more {
                return Run { clean, done: start.elapsed().as_secs_f32(), frames };
            }
            assert!(start.elapsed().as_secs() < 120, "the path tracer finishes");
            let frame = if paced { 1.0 / 60.0 } else { 0.001 };
            std::thread::sleep(std::time::Duration::from_secs_f32(frame).saturating_sub(began.elapsed()));
        }
    }

    /// Renders frames until `done`, for a bounded time.
    fn until(&mut self, size: [u32; 2], engines: &[&Engine], cam: &OrbitCam, settings: &crate::raytrace::RtSettings, what: &str, done: impl Fn(&crate::raytrace::RayTracer) -> bool) {
        let start = std::time::Instant::now();
        while !done(&self.rt) {
            assert!(start.elapsed().as_secs() < 30, "no {what} after 30 s");
            self.frame(size, engines, cam, settings);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Forgets the accumulation, as a change of view would.
    fn restart(&mut self, size: [u32; 2], engines: &[&Engine], cam: &OrbitCam, settings: &crate::raytrace::RtSettings) {
        let away = OrbitCam { yaw: cam.yaw + 0.5, ..*cam };
        self.frame(size, engines, &away, settings);
        self.until(size, engines, &away, settings, "end of the denoise job", |rt| !rt.test_job());
    }

    fn image(&self) -> Vec<u8> {
        read_texture(&self.rs.device, &self.rs.queue, self.rt.test_display())
    }
}

/// Root mean square error of the color channels, in 8-bit display levels.
fn rmse(a: &[u8], b: &[u8]) -> f64 {
    let sum: f64 = a.chunks(4).zip(b.chunks(4)).flat_map(|(a, b)| (0..3).map(move |i| (a[i] as f64 - b[i] as f64).powi(2))).sum();
    (sum / (a.len() / 4 * 3) as f64).sqrt()
}

fn mean(a: &[u8]) -> [f64; 3] {
    std::array::from_fn(|i| a.chunks(4).map(|p| p[i] as f64).sum::<f64>() / (a.len() / 4) as f64)
}

fn require_oidn() {
    assert!(crate::denoise::find_dir().is_some(), "the denoise tests need the oidn folder in the project folder");
}

/// The material ball in worn paint over steel: metal and rough paint with
/// fine detail.
fn denoise_scene() -> (Mesh, egui_wgpu::RenderState, Engine) {
    let mesh = crate::mesh::Primitive::MaterialBall.build();
    let rs = timed_render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 2048;
    let mut engine = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &BakeSettings::default(), res);
    engine.set_maps(maps, report);
    // Worn paint over steel: metal and rough paint with fine detail.
    let mut undo = crate::undo::UndoStack::default();
    let smart = presets::SMART_MATERIALS.iter().find(|s| s.name == "Painted Steel Worn").expect("smart material");
    crate::app::add_smart_material(&mut engine, &mut undo, smart, 0, None);
    engine.composite();

    (mesh, rs, engine)
}

/// The path tracer's denoised pictures against its noisy ones and a long
/// accumulation, in `target/bake_test/denoise/`, with the times they take.
/// Needs the `oidn` folder.
#[test]
#[ignore]
fn denoise_path_trace() {
    use crate::raytrace::RtSettings;
    require_oidn();

    let (mesh, rs, engine) = denoise_scene();
    let engines = [&engine];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/denoise");
    std::fs::create_dir_all(&dir).unwrap();
    let save = |name: &str, size: [u32; 2], data: &[u8]| {
        image::save_buffer(dir.join(format!("{name}.png")), data, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
    };
    let mut t = Traced::new(&mesh, rs);
    let cam = OrbitCam { yaw: 0.6, pitch: 0.3, dist: 3.0, ..Default::default() };
    let size = [960u32, 640u32];
    let off = |n| RtSettings { max_samples: n, denoise: false, ..Default::default() };
    let on = |n| RtSettings { max_samples: n, denoise: true, ..Default::default() };

    assert!(t.rt.denoise_status(&t.ctx).is_ok());
    t.finish(size, &engines, &cam, &off(1024), false);
    let reference = t.image();
    save("reference", size, &reference);
    println!("  reference mean {:?}", mean(&reference));
    for n in [1, 4, 16, 64, 128, 256, 512] {
        t.restart(size, &engines, &cam, &off(n));
        t.finish(size, &engines, &cam, &off(n), false);
        let noisy = t.image();
        t.restart(size, &engines, &cam, &on(n));
        t.finish(size, &engines, &cam, &on(n), false);
        let samples = t.rt.test_denoised().expect("the denoiser ran (is the oidn folder there?)");
        let clean = t.image();
        save(&format!("noisy_{n}"), size, &noisy);
        save(&format!("denoised_{n}"), size, &clean);
        println!("  {n:>3} spp (denoised at {samples}): error noisy {:.2}, denoised {:.2}; mean {:?}", rmse(&noisy, &reference), rmse(&clean, &reference), mean(&clean));
        assert!(n > 16 || rmse(&clean, &reference) < rmse(&noisy, &reference), "denoising {n} samples helps");
        let shift = (0..3).map(|i| (mean(&clean)[i] - mean(&reference)[i]).abs()).fold(0.0, f64::max);
        assert!(shift < 2.0, "no color shift: {shift:.2}");
    }

}

/// Times at a large view, changes with a denoise job in flight, and a
/// missing `oidn` folder.
#[test]
#[ignore]
fn denoise_behaviour() {
    use crate::raytrace::RtSettings;
    require_oidn();

    let (mesh, rs, engine) = denoise_scene();
    let engines = [&engine];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/denoise");
    std::fs::create_dir_all(&dir).unwrap();
    let save = |name: &str, size: [u32; 2], data: &[u8]| {
        image::save_buffer(dir.join(format!("{name}.png")), data, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
    };
    let mut t = Traced::new(&mesh, rs);
    assert!(t.rt.denoise_status(&t.ctx).is_ok());
    let cam = OrbitCam { yaw: 0.6, pitch: 0.3, dist: 3.0, ..Default::default() };
    let size = [960u32, 640u32];
    let off = |n| RtSettings { max_samples: n, denoise: false, ..Default::default() };
    let on = |n| RtSettings { max_samples: n, denoise: true, ..Default::default() };

    // A large view: the time to a clean picture and to the finished one.
    let big = [1600u32, 900u32];
    // "before" is one sample per frame without denoising; "on again" has the
    // filter for this size built already.
    for (name, settings) in [("before", off(512)), ("off", off(512)), ("on", on(512)), ("on again", on(512))] {
        if name == "before" {
            t.rt.test_one_per_frame();
        } else if name == "off" {
            t.rt = Traced::new(&mesh, t.rs.clone()).rt;
            assert!(t.rt.denoise_status(&t.ctx).is_ok());
        }
        t.restart(big, &engines, &cam, &settings);
        let run = t.finish(big, &engines, &cam, &settings, true);
        println!("  1600x900 denoise {name}: clean after {:?} s, finished after {:.2} s, {} frames, {} spp", run.clean, run.done, run.frames, t.rt.samples);
        save(&format!("large_{name}"), big, &t.image());
    }

    // The view changes and the window resizes while a job is in flight.
    let settings = on(64);
    let turned = OrbitCam { yaw: 2.4, ..cam };
    for (next_cam, next_size) in [(turned, size), (turned, [800u32, 600u32])] {
        t.restart(size, &engines, &cam, &settings);
        t.until(size, &engines, &cam, &settings, "denoise job", |rt| rt.test_job());
        t.frame(next_size, &engines, &next_cam, &settings);
        assert!(t.rt.picture().is_some() && t.rt.test_denoised().is_none(), "the old picture stays until there is a new one");
        t.finish(next_size, &engines, &next_cam, &settings, false);
        let after = t.image();
        t.restart(next_size, &engines, &next_cam, &settings);
        t.finish(next_size, &engines, &next_cam, &settings, false);
        let error = rmse(&after, &t.image());
        println!("  change with a job in flight, {next_size:?}: {error:.2} from an undisturbed render");
        assert!(error < 2.0);
        save(&format!("changed_{}", next_size[0]), next_size, &after);
    }

    // Without the folder: the noisy picture, as before.
    t.restart(size, &engines, &cam, &off(16));
    t.finish(size, &engines, &cam, &off(16), false);
    let noisy = t.image();
    let rs = t.rs.clone();
    let mut bare = Traced::new(&mesh, rs);
    bare.rt.denoise_dir = Some(dir.join("no such folder"));
    let settings = on(16);
    bare.finish(size, &engines, &cam, &settings, false);
    let problem = bare.rt.denoise_status(&bare.ctx).expect_err("says why");
    println!("  without the folder: {problem}");
    assert!(bare.rt.picture().is_some() && bare.rt.test_denoised().is_none());
    assert_eq!(bare.rt.samples, 16);
    assert!(rmse(&bare.image(), &noisy) < 0.01, "the same picture as denoise off");
}

/// Denoised path tracing of two texture sets.
#[test]
#[ignore]
fn denoise_texture_sets() {
    use crate::engine::{FillParams, MatValues};
    use crate::raytrace::RtSettings;
    require_oidn();

    let mesh = crate::mesh::set_tests::split_plane();
    let rs = timed_render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let res = 512;
    let mut left = Engine::new(&rs, &gpu_mesh, (mesh.bounds_min, mesh.bounds_max), res);
    left.set_triangles(mesh.sets[0].index_range(), &gpu_mesh).expect("uv maps");
    let mut right = left.try_sibling(&gpu_mesh, mesh.sets[1].index_range(), res).expect("texture set");
    let mut undo = crate::undo::UndoStack::default();
    let gold = MatValues { color: [0.9, 0.65, 0.2], metal: 1.0, rough: 0.15, ..Default::default() };
    let blue = MatValues { color: [0.05, 0.1, 0.9], rough: 0.7, ..Default::default() };
    left.add_fill_layer(0, None, "Gold".into(), FillParams { mat: gold, ..Default::default() }, &mut undo);
    right.add_fill_layer(0, None, "Blue".into(), FillParams { mat: blue, ..Default::default() }, &mut undo);
    left.composite();
    right.composite();

    let mut t = Traced::new(&mesh, rs);
    let cam = OrbitCam { pitch: 0.7, dist: 3.2, ..Default::default() };
    let size = [640u32, 480u32];
    let engines = [&left, &right];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/denoise");
    std::fs::create_dir_all(&dir).unwrap();
    let mut images = Vec::new();
    for (name, samples, denoise) in [("sets_reference", 1024, false), ("sets_noisy_8", 8, false), ("sets_denoised_8", 8, true)] {
        let settings = RtSettings { max_samples: samples, denoise, ..Default::default() };
        t.restart(size, &engines, &cam, &settings);
        t.finish(size, &engines, &cam, &settings, false);
        let image = t.image();
        image::save_buffer(dir.join(format!("{name}.png")), &image, size[0], size[1], image::ExtendedColorType::Rgba8).unwrap();
        images.push(image);
    }
    let (noisy, clean) = (rmse(&images[1], &images[0]), rmse(&images[2], &images[0]));
    println!("  two sets, 8 spp: error noisy {noisy:.2}, denoised {clean:.2}");
    assert!(clean < noisy);
}

/// How long one 1600x900 denoise takes on each device.
#[test]
#[ignore]
fn denoise_timing() {
    use crate::denoise::{DEVICE_CPU, DEVICE_CUDA, Oidn, QUALITY_BALANCED, QUALITY_HIGH, find_dir};
    let dir = find_dir().expect("the oidn folder");
    let size = [1600usize, 900];
    let n = size[0] * size[1] * 3;
    let noise: Vec<f32> = (0..n).map(|i| (i.wrapping_mul(2654435761) >> 12 & 1023) as f32 / 1023.0).collect();
    for kind in [DEVICE_CUDA, DEVICE_CPU] {
        let start = std::time::Instant::now();
        let mut oidn = match Oidn::load(&dir, &[kind]) {
            Ok(o) => o,
            Err(e) => {
                println!("  device {kind}: {e}");
                continue;
            }
        };
        println!("  {} loaded in {:.0} ms", oidn.name(), start.elapsed().as_secs_f32() * 1000.0);
        for quality in [QUALITY_HIGH, QUALITY_BALANCED] {
            let times: Vec<String> = (0..4)
                .map(|_| {
                    let start = std::time::Instant::now();
                    oidn.denoise(size, &noise, &noise, &noise, quality).expect("denoises");
                    format!("{:.0}", start.elapsed().as_secs_f32() * 1000.0)
                })
                .collect();
            println!("    quality {quality}: {} ms (the first builds the filter)", times.join(", "));
        }
    }
}

/// The app itself shows the denoised path-traced view, in
/// `target/bake_test/denoise/app.png`.
#[test]
#[ignore]
fn denoise_in_the_app() {
    use crate::app::PainterApp;
    require_oidn();
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    harness.state_mut().test_close_welcome();
    harness.state_mut().test_ray_trace(true);
    let start = std::time::Instant::now();
    loop {
        harness.run_steps(1);
        if harness.state().test_ray_trace_done() {
            break;
        }
        assert!(start.elapsed().as_secs() < 60, "the preview finishes");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    harness.run_steps(2);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/denoise");
    std::fs::create_dir_all(&dir).unwrap();
    harness.render().expect("renders").save(dir.join("app.png")).unwrap();
}

/// Wheel notches in the app, paced like a 60 Hz window: the frames that show
/// no path-traced picture and the time until it is finished again.
#[test]
#[ignore]
fn denoise_app_zoom() {
    use crate::app::PainterApp;
    require_oidn();
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    harness.state_mut().test_close_welcome();
    harness.state_mut().test_ray_trace(true);
    let paced = |harness: &mut egui_kittest::Harness<PainterApp>| {
        let began = std::time::Instant::now();
        harness.step();
        std::thread::sleep(std::time::Duration::from_secs_f32(1.0 / 60.0).saturating_sub(began.elapsed()));
    };
    let start = std::time::Instant::now();
    while !harness.state().test_ray_trace_done() {
        paced(&mut harness);
        assert!(start.elapsed().as_secs() < 60, "the preview finishes");
    }
    harness.event(egui::Event::PointerMoved(egui::pos2(350.0, 450.0)));
    paced(&mut harness);
    paced(&mut harness);
    harness.render().expect("renders").save(Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/denoise/app_zoom.png")).unwrap();
    for (notches, every) in [(1, 0), (6, 12)] {
        let start = std::time::Instant::now();
        let (mut frames, mut missing, mut sent, mut stopped, mut back) = (0, 0, 0, None, None);
        loop {
            if sent < notches && frames >= sent * every {
                let delta = egui::vec2(0.0, if sent % 2 == 0 { 1.0 } else { -1.0 });
                harness.event(egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta, phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Unknown, modifiers: egui::Modifiers::NONE });
                sent += 1;
                if sent == notches {
                    stopped = Some(std::time::Instant::now());
                }
            }
            paced(&mut harness);
            frames += 1;
            if !harness.state().test_ray_trace_shown() {
                missing += 1;
                back = None;
            } else if back.is_none() {
                back = stopped.map(|s| s.elapsed().as_secs_f32());
            }
            if sent == notches && harness.state().test_ray_trace_done() {
                break;
            }
            assert!(start.elapsed().as_secs() < 60, "the preview finishes");
        }
        let stopped = stopped.expect("all notches sent");
        println!("  camera distance {:.2}", harness.state().test_camera().2);
        println!(
            "  {notches} notch(es): {missing} of {frames} frames without a path-traced picture; after the last notch it is back after {back:?} s, finished after {:.2} s",
            stopped.elapsed().as_secs_f32()
        );
    }
}

/// What a stretch of 60 Hz frames showed.
#[derive(Default)]
struct Motion {
    frames: u32,
    pictures: u32,
    age_sum: u64,
    worst_age: u64,
    worst_gap: u32,
    gap: u32,
    work_sum: f32,
    worst_work: f32,
    size: [u32; 2],
    last: Option<u64>,
    seconds: f32,
}

impl Motion {
    /// Renders one paced frame of a moving view and asserts it shows a picture.
    fn frame(&mut self, t: &mut Traced, size: [u32; 2], engines: &[&Engine], cam: &OrbitCam, settings: &crate::raytrace::RtSettings) {
        let began = std::time::Instant::now();
        t.frame(size, engines, cam, settings);
        let work = began.elapsed().as_secs_f32();
        std::thread::sleep(std::time::Duration::from_secs_f32(1.0 / 60.0).saturating_sub(began.elapsed()));
        self.frames += 1;
        self.seconds += began.elapsed().as_secs_f32();
        self.work_sum += work;
        self.worst_work = self.worst_work.max(work);
        assert!(t.rt.picture().is_some(), "frame {} of the motion shows no path-traced picture", self.frames);
        self.gap += 1;
        if let Some((view, age, picture)) = t.rt.test_shown() {
            self.age_sum += age;
            self.worst_age = self.worst_age.max(age);
            self.size = picture;
            if self.last != Some(view) {
                self.last = Some(view);
                self.pictures += 1;
                self.gap = 0;
            }
        }
        self.worst_gap = self.worst_gap.max(self.gap);
    }

    fn report(&self, what: &str) {
        let n = self.frames as f32;
        println!(
            "  {what}: {:.1} pictures/s at {:?}, {:.1} view changes behind on average (worst {}), longest wait {} frames; frame work {:.1} ms (worst {:.1})",
            self.pictures as f32 / self.seconds,
            self.size,
            self.age_sum as f32 / n,
            self.worst_age,
            self.worst_gap,
            self.work_sum / n * 1000.0,
            self.worst_work * 1000.0
        );
    }
}

/// Frames after the motion until a full size picture and until the finished one.
fn settle(t: &mut Traced, size: [u32; 2], engines: &[&Engine], cam: &OrbitCam, settings: &crate::raytrace::RtSettings) -> (f32, f32) {
    let start = std::time::Instant::now();
    let mut full = None;
    loop {
        let began = std::time::Instant::now();
        let more = t.frame(size, engines, cam, settings);
        assert!(t.rt.picture().is_some(), "a picture while settling");
        if full.is_none() && t.rt.test_denoised().is_some() && t.rt.test_shown().is_some_and(|(.., s)| s == size) {
            full = Some(start.elapsed().as_secs_f32());
        }
        if !more {
            return (full.unwrap_or(f32::NAN), start.elapsed().as_secs_f32());
        }
        assert!(start.elapsed().as_secs() < 60, "the path tracer finishes");
        std::thread::sleep(std::time::Duration::from_secs_f32(1.0 / 60.0).saturating_sub(began.elapsed()));
    }
}

/// An image scaled to 400 pixels wide.
fn strip_cell(t: &Traced) -> image::RgbaImage {
    let display = t.rt.test_display();
    let image = image::RgbaImage::from_raw(display.width, display.height, t.image()).expect("image");
    image::imageops::resize(&image, 400, 400 * display.height / display.width, image::imageops::FilterType::Triangle)
}

fn save_strip(path: &Path, cells: &[image::RgbaImage]) {
    let (w, h) = cells[0].dimensions();
    let rows = cells.len().div_ceil(4) as u32;
    let mut strip = image::RgbaImage::from_pixel(4 * (w + 4), rows * (h + 4), image::Rgba([255, 0, 255, 255]));
    for (i, cell) in cells.iter().enumerate() {
        image::imageops::replace(&mut strip, cell, (i as u32 % 4 * (w + 4)) as i64, (i as u32 / 4 * (h + 4)) as i64);
    }
    strip.save(path).unwrap();
}

/// An orbit and a wheel zoom at 60 Hz: every frame shows a path-traced
/// picture, and a full size one follows when the view rests. Images of
/// consecutive frames go to `target/bake_test/denoise/motion_*.png`.
#[test]
#[ignore]
fn denoise_motion() {
    use crate::raytrace::RtSettings;
    require_oidn();

    let (mesh, rs, engine) = denoise_scene();
    let engines = [&engine];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/denoise");
    std::fs::create_dir_all(&dir).unwrap();
    let mut t = Traced::new(&mesh, rs);
    assert!(t.rt.denoise_status(&t.ctx).is_ok());
    let settings = RtSettings { enabled: true, ..Default::default() };
    let start = OrbitCam { yaw: 0.6, pitch: 0.3, dist: 3.0, ..Default::default() };

    for size in [[750u32, 430u32], [1600, 900]] {
        let mut cam = start;
        t.finish(size, &engines, &cam, &settings, true);
        let mut orbit = Motion::default();
        for _ in 0..120 {
            cam.yaw += 0.015;
            orbit.frame(&mut t, size, &engines, &cam, &settings);
        }
        orbit.report(&format!("{size:?} orbit"));
        let (full, done) = settle(&mut t, size, &engines, &cam, &settings);
        println!("    after the orbit: full size after {full:.2} s, finished after {done:.2} s");
        assert!(full < 1.0);

        // Wheel notches a fifth of a second apart.
        let mut zoom = Motion::default();
        for i in 0..72 {
            if i % 12 == 0 {
                cam.dist *= 1.0 / 1.2;
            }
            zoom.frame(&mut t, size, &engines, &cam, &settings);
        }
        zoom.report(&format!("{size:?} wheel"));
        let (full, done) = settle(&mut t, size, &engines, &cam, &settings);
        println!("    after the wheel: full size after {full:.2} s, finished after {done:.2} s");
        assert!(full < 1.0);
    }

    // Consecutive frames of one notch, then the resting view.
    let size = [1600u32, 900u32];
    let mut cam = start;
    t.finish(size, &engines, &cam, &settings, true);
    let mut cells = vec![strip_cell(&t)];
    let mut motion = Motion::default();
    for i in 0..10 {
        // A zoom that moves for four frames, out then holds.
        if i < 4 {
            cam.dist *= 1.08;
        }
        motion.frame(&mut t, size, &engines, &cam, &settings);
        cells.push(strip_cell(&t));
    }
    let preview = cells.last().unwrap().clone();
    settle(&mut t, size, &engines, &cam, &settings);
    cells.push(strip_cell(&t));
    save_strip(&dir.join("motion_zoom.png"), &cells);

    // No jump between the small picture of a view and its finished one.
    t.restart(size, &engines, &cam, &settings);
    t.frame(size, &engines, &cam, &settings);
    t.until(size, &engines, &cam, &settings, "small denoised picture", |rt| rt.test_denoised().is_some());
    let small = strip_cell(&t);
    settle(&mut t, size, &engines, &cam, &settings);
    let finished = strip_cell(&t);
    let shift = (0..3).map(|i| (mean(&small)[i] - mean(&finished)[i]).abs()).fold(0.0, f64::max);
    println!("  small picture against finished: mean shift {shift:.2}, error {:.2}", rmse(&small, &finished));
    assert!(shift < 2.0);
    save_strip(&dir.join("motion_stop.png"), &[small, preview, finished]);

    // Resizing the panel every frame keeps a picture up.
    let mut resize = Motion::default();
    for i in 0..30 {
        resize.frame(&mut t, [1000 + i * 8, 700], &engines, &cam, &settings);
    }
    resize.report("resizing");

    // After a stroke the old picture is gone, and a new one is there fast.
    settle(&mut t, size, &engines, &cam, &settings);
    t.rt.hide();
    assert!(t.rt.picture().is_none());
    let began = std::time::Instant::now();
    let mut frames = 0;
    while t.rt.picture().is_none() {
        assert!(frames < 100, "no picture after a stroke");
        t.frame(size, &engines, &cam, &settings);
        frames += 1;
        std::thread::sleep(std::time::Duration::from_millis(16));
    }
    println!("  after a stroke: back after {frames} frames, {:.2} s", began.elapsed().as_secs_f32());

    // Denoising off: the plain path-traced picture, in every frame.
    let off = RtSettings { denoise: false, enabled: true, ..Default::default() };
    t.frame(size, &engines, &cam, &off);
    let mut plain = Motion::default();
    for _ in 0..30 {
        cam.yaw += 0.02;
        plain.frame(&mut t, size, &engines, &cam, &off);
    }
    plain.report("denoise off");

    // Denoising on the CPU.
    let mut slow = Traced::new(&mesh, t.rs.clone());
    slow.rt.denoise_devices = &[crate::denoise::DEVICE_CPU];
    let size = [750u32, 430u32];
    slow.finish(size, &engines, &cam, &settings, true);
    let device = slow.rt.denoise_status(&slow.ctx).expect("loads");
    assert!(device.ends_with("(CPU)"), "{device}");
    let mut orbit = Motion::default();
    for _ in 0..90 {
        cam.yaw += 0.015;
        orbit.frame(&mut slow, size, &engines, &cam, &settings);
    }
    orbit.report("CPU orbit");
    let (full, done) = settle(&mut slow, size, &engines, &cam, &settings);
    println!("    CPU: full size after {full:.2} s, finished after {done:.2} s");
}

/// A denoiser that fails: the device is made anew, then the CPU takes over,
/// and at last the plain path-traced picture is shown and finishes.
#[test]
#[ignore]
fn denoise_failing() {
    use crate::denoise::{FAIL_DENOISES, FAIL_READBACKS};
    use crate::raytrace::RtSettings;
    use std::sync::atomic::Ordering;

    require_oidn();
    let (mesh, rs, engine) = denoise_scene();
    let engines = [&engine];
    let cam = OrbitCam { yaw: 0.6, pitch: 0.3, dist: 3.0, ..Default::default() };
    let size = [640u32, 480u32];
    let settings = RtSettings { max_samples: 64, ..Default::default() };
    for (what, denoises, readbacks) in
        [("one failure", 1, 0), ("the GPU keeps failing", 2, 0), ("every device fails", u32::MAX, 0), ("one lost readback", 0, 1), ("every readback fails", 0, u32::MAX)]
    {
        FAIL_DENOISES.store(denoises, Ordering::Relaxed);
        FAIL_READBACKS.store(readbacks, Ordering::Relaxed);
        let mut t = Traced::new(&mesh, rs.clone());
        let run = t.finish(size, &engines, &cam, &settings, true);
        let status = t.rt.denoise_status(&t.ctx);
        println!("  {what}: finished after {} frames, {:.2} s; {status:?}", run.frames, run.done);
        assert!(run.frames < 600, "{what}: {} frames", run.frames);
        assert!(t.rt.picture().is_some(), "{what}: a picture");
        assert_eq!(t.rt.samples, 64, "{what}");
        for _ in 0..10 {
            assert!(!t.frame(size, &engines, &cam, &settings), "{what}: stays finished");
        }
        assert!(!t.rt.test_job(), "{what}: no more jobs");
        let given_up = denoises == u32::MAX || readbacks == u32::MAX;
        assert_eq!(status.is_err(), given_up, "{what}");
        assert_eq!(t.rt.test_denoised().is_none(), given_up, "{what}");
        if denoises == 2 {
            assert!(status.is_ok_and(|s| s.ends_with("(CPU)")), "{what}");
        }
    }
    FAIL_DENOISES.store(0, Ordering::Relaxed);
    FAIL_READBACKS.store(0, Ordering::Relaxed);
}

/// An arm resting on a cup, both meshes one object each: without part
/// separation the arm prints on the cup under it, with it the cup bakes clean.
/// The height maps go to `target/bake_test/parts_height_*.png`.
#[test]
#[ignore]
fn part_separation_keeps_neighbours_off_each_other() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    // A box per part, each face with its own vertices.
    let mut obj = String::from("o part\n");
    let boxes = [([-0.5f32, -0.3, -0.5], [0.5f32, 0.0, 0.5]), ([-0.8, 0.0, -0.1], [0.8, 0.03, 0.1])];
    let faces = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    let mut n = 1;
    for (lo, hi) in boxes {
        for face in faces {
            for c in face {
                let at = |k: usize| if c >> k & 1 == 0 { lo[k] } else { hi[k] };
                obj.push_str(&format!("v {} {} {}\n", at(0), at(1), at(2)));
            }
            obj.push_str(&format!("f {} {} {} {}\n", n, n + 1, n + 2, n + 3));
            n += 4;
        }
    }
    let path = dir.join("parts_arm_on_cup.obj");
    std::fs::write(&path, obj).unwrap();
    let mesh = Mesh::load_file(&path).expect("the test mesh");
    let rs = render_state();
    let gpu_mesh = GpuMesh::new(&rs.device, &mesh);
    let height = &MAPS[MAPS.iter().position(|m| m.name == "Height").expect("height map")];
    let res = 512;
    let [off, on] = [false, true].map(|match_parts| {
        // Rays along the faces' own normals: every texel under the arm looks
        // straight up at it.
        let settings = BakeSettings { high_poly: Some(path.clone()), match_parts, average_normals: false, ..Default::default() };
        let (maps, report, _) = run_bake(&rs.device, &rs.queue, &mesh, &gpu_mesh, &settings, res);
        assert_eq!(report.matched_parts, if match_parts { 2 } else { 0 });
        let texels: Vec<f32> = read_texture(&rs.device, &rs.queue, &maps.maps[height.tex])
            .chunks_exact(8)
            .map(|b| crate::gpu::f16_to_f32(u16::from_le_bytes([b[height.comp * 2], b[height.comp * 2 + 1]])))
            .collect();
        let gray: Vec<u8> = texels.iter().map(|&h| (h.clamp(0.0, 1.0) * 255.0) as u8).collect();
        let name = if match_parts { "parts_height_on.png" } else { "parts_height_off.png" };
        image::save_buffer(dir.join(name), &gray, res, res, image::ExtendedColorType::L8).unwrap();
        // Texels whose rays found something well above the low poly.
        texels.iter().filter(|&&h| h > 0.7).count()
    });
    println!("  texels printed by the neighbour: {off} without separation, {on} with it");
    assert!(off > 1000, "the arm prints on the cup without separation ({off})");
    assert_eq!(on, 0, "and not with it");
}

/// A box with hard edges, one UV cell per face: +Z is the first.
fn skew_box() -> Mesh {
    use glam::Vec2;
    let faces = [
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::X, -Vec3::Z, Vec3::Y),
        (-Vec3::Z, -Vec3::X, Vec3::Y),
        (-Vec3::X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::X, -Vec3::Z),
        (-Vec3::Y, Vec3::X, Vec3::Z),
    ];
    let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (f, (n, u, v)) in faces.iter().enumerate() {
        let base = pos.len() as u32;
        for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            pos.push(*n + *u * a + *v * b);
            nrm.push(*n);
            uv.push(Vec2::new(((f % 3) as f32 + 0.5 + a * 0.4) / 3.0, ((f / 3) as f32 + 0.5 + b * 0.4) / 2.0));
        }
        idx.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    Mesh::from_parts("Skew Box".into(), pos, Some(nrm), uv, idx)
}

/// Writes `tris` over `pos` (normalized space of `low`) as an OBJ in the
/// original units.
fn skew_obj(path: &Path, low: &Mesh, pos: &[Vec3], tris: &[[usize; 3]]) {
    let mut s = String::new();
    for p in pos {
        let p = *p / low.scale + low.center;
        s.push_str(&format!("v {} {} {}\n", p.x, p.y, p.z));
    }
    for t in tris {
        s.push_str(&format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1));
    }
    std::fs::write(path, s).unwrap();
}

/// The box with cylinders standing `height` off its +Z face, centred at `at`.
fn skew_high(path: &Path, low: &Mesh, at: &[glam::Vec2], radius: f32, height: f32) {
    let h = low.bounds_max.x;
    let mut pos: Vec<Vec3> = low.vertices.iter().map(|v| Vec3::from_array(v.pos)).collect();
    let mut tris: Vec<[usize; 3]> = low.indices.chunks_exact(3).map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
    const SIDES: usize = 48;
    for at in at {
        let base = pos.len();
        for z in [h, h + height] {
            for k in 0..SIDES {
                let a = k as f32 / SIDES as f32 * std::f32::consts::TAU;
                pos.push(Vec3::new(at.x + radius * a.cos(), at.y + radius * a.sin(), z));
            }
        }
        let top = pos.len();
        pos.push(Vec3::new(at.x, at.y, h + height));
        for k in 0..SIDES {
            let j = (k + 1) % SIDES;
            let (a, b, c, d) = (base + k, base + j, base + SIDES + k, base + SIDES + j);
            tris.extend([[a, b, d], [a, d, c], [c, d, top]]);
        }
    }
    skew_obj(path, low, &pos, &tris);
}

/// Skew painting: with averaged directions a cylinder near a box edge bakes
/// shifted and slanted; with full skew (painted or a loaded cage) it lands
/// where it stands. Unskewed faces are untouched. Images go to
/// `target/bake_test/skew_*.png`.
#[test]
#[ignore]
fn skew_straightens_a_cylinder_near_an_edge() {
    use crate::skew::{SKEW_RES, SkewMask, auto_masks, mesh_key};
    let (_, _, device, queue) = gpu_with_adapter();
    let low = skew_box();
    let gpu_mesh = GpuMesh::new(&device, &low);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    let h = low.bounds_max.x;
    let (at, radius, height, front) = (0.6 * h, 0.1 * h, 0.2 * h, 0.25 * h);
    let high = dir.join("skew_high.obj");
    skew_high(&high, &low, &[glam::Vec2::new(at, 0.0)], radius, height);
    let base = BakeSettings { high_poly: Some(high), front, rear: front, ..Default::default() };
    let res = 512u32;
    let height_map = &MAPS[MAPS.iter().position(|m| m.name == "Height").unwrap()];
    let normal_map = &MAPS[MAPS.iter().position(|m| m.name == "Normal").unwrap()];
    let bake = |settings: &BakeSettings| {
        let (maps, _, _) = run_bake(&device, &queue, &low, &gpu_mesh, settings, res);
        maps.maps.iter().map(|t| read_texture(&device, &queue, t)).collect::<Vec<_>>()
    };
    // The cylinder top's centre on face +Z, its distance from where it
    // really stands (texels), and the face's texels.
    let measure = |maps: &[Vec<u8>], name: &str| {
        let data = &maps[height_map.tex];
        let bytes = data.len() / (res * res) as usize;
        let value = |x: u32, y: u32| {
            let i = ((y * res + x) as usize) * bytes;
            if bytes == 8 {
                let k = i + height_map.comp * 2;
                let h = u16::from_le_bytes([data[k], data[k + 1]]);
                let (s, e, m) = (h >> 15, (h >> 10) & 31, h & 1023);
                let v = if e == 0 { m as f32 * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15) };
                if s == 1 { -v } else { v }
            } else {
                data[i + height_map.comp] as f32 / 255.0
            }
        };
        let texel = |a: f32, cell: f32| (((0.5 + a * 0.4) / cell) * res as f32) as u32;
        let (xs, ys) = (texel(-0.97, 3.0)..texel(0.97, 3.0), texel(-0.97, 2.0)..texel(0.97, 2.0));
        let face: Vec<(u32, u32, f32)> = ys.flat_map(|y| xs.clone().map(move |x| (x, y))).map(|(x, y)| (x, y, value(x, y))).collect();
        let flat = value(res / 6, res / 4);
        let top = face.iter().fold(flat, |m, t| m.max(t.2));
        let cut = flat + (top - flat) * 0.9;
        let hot: Vec<_> = face.iter().filter(|t| t.2 > cut).collect();
        assert!(hot.len() > 100, "{name}: the cylinder is in the height map ({})", hot.len());
        let cx = hot.iter().map(|t| t.0 as f32 + 0.5).sum::<f32>() / hot.len() as f32;
        let cy = hot.iter().map(|t| t.1 as f32 + 0.5).sum::<f32>() / hot.len() as f32;
        let want = glam::Vec2::new((0.5 + at / h * 0.4) / 3.0 * res as f32, 0.5 / 2.0 * res as f32);
        let off = glam::Vec2::new(cx, cy).distance(want);
        println!("  {name}: cylinder centre {off:.2} texels from where it stands ({} texels of its top)", hot.len());
        // The normal map of the face, for looking at.
        let n = &maps[normal_map.tex];
        let step = n.len() / (res * res) as usize;
        let png: Vec<u8> = (0..(res * res) as usize)
            .flat_map(|i| {
                let c = |k: usize| {
                    let at = i * step + (normal_map.comp + k) * if step == 8 { 2 } else { 1 };
                    if step == 8 {
                        let h = u16::from_le_bytes([n[at], n[at + 1]]);
                        let (s, e, m) = (h >> 15, (h >> 10) & 31, h & 1023);
                        let v = if e == 0 { m as f32 * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15) };
                        if s == 1 { -v } else { v }
                    } else {
                        n[at] as f32 / 255.0
                    }
                };
                let (x, y) = (c(0), c(1));
                let z = (1.0 - x * x - y * y).max(0.0).sqrt();
                [x, y, z].map(|v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8)
            })
            .collect();
        image::save_buffer(dir.join(format!("skew_{name}.png")), &png, res, res, image::ExtendedColorType::Rgb8).unwrap();
        off
    };
    let with = |data: Vec<u8>| {
        let mut s = base.clone();
        s.skew.insert(0, Arc::new(SkewMask::new(data, mesh_key(&low)).unwrap()));
        s
    };
    let n = SKEW_RES as usize;

    let plain = bake(&base);
    let averaged = measure(&plain, "averaged");
    let full = measure(&bake(&with(vec![255; n * n])), "full");
    let auto = BakeSettings { skew: auto_masks(&low, base.hard_edge_angle, front), ..base.clone() };
    let automatic = measure(&bake(&auto), "auto");
    assert!(averaged > 5.0, "averaged directions lean ({averaged:.2})");
    assert!(full < 1.0, "full skew stands the cylinder up ({full:.2})");
    assert!(automatic < 1.0, "Auto reaches the cylinder ({automatic:.2})");

    // Skew painted on another face only goes through the skewed shader path
    // and leaves +Z exactly as it was.
    let mut other = vec![0u8; n * n];
    for y in 0..n / 2 {
        other[y * n + n / 3..y * n + n * 2 / 3].fill(255);
    }
    let other = bake(&with(other));
    // +Z's island (not the gutter, which the painted face's padding can reach).
    let island = |cell: f32, a: f32| ((0.5 + a * 0.4) / cell * res as f32) as usize;
    for (t, (a, b)) in plain.iter().zip(&other).enumerate() {
        let bytes = a.len() / (res * res) as usize;
        for y in island(2.0, -0.99)..island(2.0, 0.99) {
            let at = y * res as usize;
            let row = (at + island(3.0, -0.99)) * bytes..(at + island(3.0, 0.99)) * bytes;
            assert!(a[row.clone()] == b[row], "map {t}, row {y}: unpainted texels changed");
        }
    }

    // A loaded cage skews the same way.
    let cage = dir.join("skew_cage.obj");
    let pos: Vec<Vec3> = crate::cage::projection_dirs(&low, true)
        .iter()
        .zip(&low.vertices)
        // Along a corner's diagonal: far enough that the faces sit `front` out,
        // clear of the cylinder.
        .map(|(d, v)| Vec3::from_array(v.pos) + *d * front * 3f32.sqrt())
        .collect();
    let tris: Vec<[usize; 3]> = low.indices.chunks_exact(3).map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
    skew_obj(&cage, &low, &pos, &tris);
    let mut caged = with(vec![255; n * n]);
    caged.cage = Some(cage.clone());
    let straight = measure(&bake(&caged), "cage_full");
    caged.skew.clear();
    let leaning = measure(&bake(&caged), "cage");
    assert!(leaning > 5.0 && straight < 1.0, "cage file: {leaning:.2} -> {straight:.2}");
}

/// The bake window's skew tools, offscreen with real input: the brush paints
/// the face under it, Shift+drag clears, Auto skew fills the flat faces, a
/// saved project brings the paint back, and only one bake brush is on at a
/// time. Frames go to `target/bake_test/ui/skew_*.png`.
#[test]
#[ignore]
fn skew_brush_paints_and_saves() {
    use crate::app::PainterApp;
    use egui_kittest::kittest::Queryable;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| {
            // The status bar's separators have no glyph without system fonts (macOS).
            cc.egui_ctx.set_missing_glyph_policy(egui::epaint::text::MissingGlyphPolicy::Tofu);
            PainterApp::new(cc).expect("app starts")
        });
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    let low = skew_box();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test/ui");
    std::fs::create_dir_all(&dir).unwrap();
    let h = low.bounds_max.x;
    let high = dir.join("skew_high.obj");
    skew_high(&high, &low, &[glam::Vec2::new(0.6 * h, 0.0)], 0.1 * h, 0.2 * h);
    let ctx = harness.ctx.clone();
    harness.state_mut().test_load_mesh(low, &ctx);
    harness.state_mut().test_cage_setup(high, 0.25 * h, false);
    let mut steps = 0;
    while harness.state().test_cage_missed().is_none() && steps < 20_000 {
        harness.run_steps(1);
        steps += 1;
    }
    harness.state().test_cage_missed().expect("probed");
    // The bake window just opened: its first frame only sizes it.
    harness.run_steps(3);

    harness.get_by_label_contains("Paint cage").click();
    harness.run_steps(2);
    harness.get_by_label_contains("Paint skew").click();
    harness.run_steps(2);
    assert!(!harness.state().test_cage_brush_on(), "one bake brush at a time");
    let rect = harness.state().test_view_rect().expect("the 3D view");
    let at = rect.center();
    let event = |h: &mut egui_kittest::Harness<'_, PainterApp>, e: egui::Event| h.input_mut().events.push(e);
    let drag = |harness: &mut egui_kittest::Harness<'_, PainterApp>, modifiers: egui::Modifiers, frames: usize, shot: Option<&str>| {
        let button = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers };
        event(harness, egui::Event::ModifiersChanged(modifiers));
        event(harness, egui::Event::PointerMoved(at));
        harness.run_steps(1);
        event(harness, button(at, true));
        let mut end = at;
        for i in 0..frames {
            end = at + egui::vec2((i % 24) as f32 * 3.0, 0.0);
            event(harness, egui::Event::ModifiersChanged(modifiers));
            event(harness, egui::Event::PointerMoved(end));
            harness.run_steps(1);
        }
        if let Some(shot) = shot {
            harness.render().expect("renders").save(dir.join(shot)).unwrap();
        }
        event(harness, button(end, false));
        harness.run_steps(2);
        event(harness, egui::Event::ModifiersChanged(egui::Modifiers::NONE));
        harness.run_steps(1);
    };
    drag(&mut harness, egui::Modifiers::NONE, 24, Some("skew_painting.png"));
    let painted = harness.state().test_skew_max();
    println!("  skew brush: most skewed texel {painted}");
    assert!(painted > 200, "dragging painted skew");
    // The probe catches up once the stroke is over.
    let mut steps = 0;
    while !harness.state().test_cage_probe_current() && steps < 20_000 {
        harness.run_steps(1);
        steps += 1;
    }
    assert!(harness.state().test_cage_probe_current(), "probed with the paint");
    harness.run_steps(3);
    harness.render().expect("renders").save(dir.join("skew_painted.png")).unwrap();

    // Saved and opened again, the paint is back.
    let ctx = harness.ctx.clone();
    let project = dir.join("skew.mpp");
    let before = harness.state().test_skew_masks();
    harness.state_mut().test_save_and_clear_skew(&project);
    assert_eq!(harness.state().test_skew_max(), 0);
    harness.state_mut().test_open(&project, &ctx);
    harness.run_steps(3);
    assert!(harness.state().test_skew_masks() == before, "the project keeps the skew paint");

    // Ctrl+drag turns back toward averaged, Shift+drag clears.
    drag(&mut harness, egui::Modifiers::CTRL, 3, None);
    drag(&mut harness, egui::Modifiers::SHIFT, 90, None);
    let left = harness.state().test_skew_max();
    println!("  skew brush: most skewed texel after Shift+drag {left}");
    assert!(left < 100, "Shift+drag clears ({left})");

    harness.get_by_label_contains("Auto skew").click();
    harness.run_steps(3);
    assert_eq!(harness.state().test_skew_max(), 255, "Auto fills the flat faces");
    let mut steps = 0;
    while !harness.state().test_cage_probe_current() && steps < 20_000 {
        harness.run_steps(1);
        steps += 1;
    }
    harness.run_steps(3);
    harness.render().expect("renders").save(dir.join("skew_auto.png")).unwrap();
    harness.get_by_label("Reset skew").click();
    harness.run_steps(2);
    assert_eq!(harness.state().test_skew_max(), 0, "reset");
    harness.get_by_label_contains("Paint cage").click();
    harness.run_steps(2);
    assert!(harness.state().test_cage_brush_on(), "the cage brush takes over");
}

/// A smooth-shaded box (one normal per corner) with bolts close to its edges,
/// against the ideal of rays along the face normal: the share of +Z's texels
/// whose normal is over 15 degrees off, with averaged directions and with
/// Auto skew. Normal maps go to `target/bake_test/skew_bolts_*.png`.
#[test]
#[ignore]
fn skew_auto_bolts_near_edges() {
    use crate::skew::{SKEW_RES, SkewMask, auto_masks, mesh_key};
    let (_, _, device, queue) = gpu_with_adapter();
    let mut low = skew_box();
    for v in &mut low.vertices {
        v.normal = Vec3::from_array(v.pos).normalize().to_array();
    }
    let gpu_mesh = GpuMesh::new(&device, &low);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    let h = low.bounds_max.x;
    let front = 0.12 * h;
    let bolts: Vec<glam::Vec2> =
        [(0.75, 0.0), (-0.75, 0.3), (0.0, 0.75), (0.3, -0.75), (0.0, 0.0)].iter().map(|&(x, y)| glam::Vec2::new(x, y) * h).collect();
    let high = dir.join("skew_bolts_high.obj");
    skew_high(&high, &low, &bolts, 0.08 * h, 0.08 * h);
    let base = BakeSettings { high_poly: Some(high), front, rear: front, ..Default::default() };
    let res = 512u32;
    let normal = &MAPS[MAPS.iter().position(|m| m.name == "Normal").unwrap()];
    let bake = |settings: &BakeSettings, name: &str| -> Vec<Vec3> {
        let (maps, _, _) = run_bake(&device, &queue, &low, &gpu_mesh, settings, res);
        let bytes = read_texture(&device, &queue, &maps.maps[normal.tex]);
        assert_eq!(bytes.len(), (res * res * 8) as usize, "16-bit float normals");
        let half = |at: usize| {
            let h = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            let (s, e, m) = (h >> 15, (h >> 10) & 31, h & 1023);
            let v = if e == 0 { m as f32 * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15) };
            if s == 1 { -v } else { v }
        };
        let normals: Vec<Vec3> = (0..(res * res) as usize)
            .map(|i| {
                let (x, y) = (half(i * 8 + normal.comp * 2), half(i * 8 + normal.comp * 2 + 2));
                Vec3::new(x, y, (1.0 - x * x - y * y).max(0.0).sqrt()).normalize_or_zero()
            })
            .collect();
        let png: Vec<u8> = normals.iter().flat_map(|n| n.to_array().map(|v| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8)).collect();
        image::save_buffer(dir.join(format!("skew_bolts_{name}.png")), &png, res, res, image::ExtendedColorType::Rgb8).unwrap();
        normals
    };
    let n = SKEW_RES as usize;
    let mut full = base.clone();
    full.skew.insert(0, Arc::new(SkewMask::new(vec![255; n * n], mesh_key(&low)).unwrap()));
    let ideal = bake(&full, "ideal");
    let plain = bake(&base, "averaged");
    let auto = bake(&BakeSettings { skew: auto_masks(&low, base.hard_edge_angle, front), ..base.clone() }, "auto");
    // Share of texels over 15 degrees off within +Z's island where `inside`
    // holds for the texel's position on the face (-1..1).
    let off = |map: &[Vec3], inside: &dyn Fn(glam::Vec2) -> bool| {
        let (mut bad, mut all) = (0, 0);
        for y in 0..res / 2 {
            for x in 0..res / 3 {
                let uv = glam::Vec2::new((x as f32 + 0.5) / res as f32, (y as f32 + 0.5) / res as f32);
                // UV to face coordinates (v grows with +Y on this box).
                let p = glam::Vec2::new(uv.x * 3.0 - 0.5, uv.y * 2.0 - 0.5) / 0.4;
                if p.abs().max_element() > 0.99 || !inside(p) {
                    continue;
                }
                let i = (y * res + x) as usize;
                all += 1;
                bad += (map[i].dot(ideal[i]) < 15f32.to_radians().cos()) as u32;
            }
        }
        100.0 * bad as f32 / all.max(1) as f32
    };
    let face = |_: glam::Vec2| true;
    let at_bolts = |p: glam::Vec2| bolts.iter().any(|b| (p * h).distance(*b) < 0.12 * h);
    let (a, b) = (off(&plain, &face), off(&auto, &face));
    let (c, d) = (off(&plain, &at_bolts), off(&auto, &at_bolts));
    println!("  face over 15 degrees off: averaged {a:.2} %, auto {b:.2} %");
    println!("  at the bolts: averaged {c:.2} %, auto {d:.2} %");
    assert!(b < a * 0.5 && d < c * 0.5, "Auto straightens the bolts");
}

/// The app with its startup windows closed, for tests of keys and state.
fn quiet_app() -> egui_kittest::Harness<'static, crate::app::PainterApp> {
    use crate::app::PainterApp;
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("ui test device"),
        required_limits: adapter.limits(),
        ..Default::default()
    });
    let mut harness = egui_kittest::Harness::builder()
        .with_size([1600.0, 1000.0])
        .with_pixels_per_point(1.0)
        .with_accessibility_check(false)
        .wgpu_setup(egui_wgpu::WgpuSetup::CreateNew(setup))
        .build_eframe(|cc| PainterApp::new(cc).expect("app starts"));
    harness.run_steps(4);
    harness.state_mut().test_close_dialogs();
    harness.run_steps(2);
    let start = std::time::Instant::now();
    while harness.state().test_baking() {
        harness.run_steps(1);
        assert!(start.elapsed().as_secs() < 900, "the startup bake finishes");
    }
    harness
}

#[test]
#[ignore]
fn a_question_takes_the_command_keys() {
    use egui::{Key, Modifiers};
    let mut harness = quiet_app();
    harness.state_mut().test_add_paint_layer();
    harness.run_steps(3);
    let (_, layers, ..) = harness.state().test_keys_state();
    let press_all = |h: &mut egui_kittest::Harness<'static, crate::app::PainterApp>| {
        for (mods, key) in [(Modifiers::NONE, Key::Delete), (Modifiers::COMMAND, Key::Z), (Modifiers::NONE, Key::F10)] {
            h.key_press_modifiers(mods, key);
            h.run_steps(2);
        }
    };
    harness.state_mut().test_new_project();
    harness.run_steps(3);
    press_all(&mut harness);
    assert_eq!(harness.state().test_keys_state(), (true, layers, 0, false), "nothing acts behind \"Save changes?\"");
    harness.key_press(Key::Escape);
    harness.run_steps(3);
    assert_eq!(harness.state().test_keys_state(), (false, layers, 0, false), "Escape cancels");

    harness.state_mut().test_offer_recovery();
    harness.run_steps(3);
    press_all(&mut harness);
    assert_eq!(harness.state().test_keys_state(), (true, layers, 0, false), "nor behind the recovery question");
    harness.state_mut().test_close_dialogs();
    harness.run_steps(2);
    harness.key_press(Key::Delete);
    harness.run_steps(3);
    assert_eq!(harness.state().test_keys_state().1, layers - 1, "the keys work again");
}

#[test]
#[ignore]
fn delete_takes_path_points_before_the_layer() {
    use egui::Key;
    let mut harness = quiet_app();
    harness.state_mut().test_path_setup(true);
    harness.run_steps(4);
    let (_, layers, points, _) = harness.state().test_keys_state();
    assert!(points >= 2, "{points} points on the mesh");
    for (i, key) in (0..points).zip([Key::Delete, Key::Backspace].into_iter().cycle()) {
        harness.key_press(key);
        harness.run_steps(2);
        let (_, l, p, _) = harness.state().test_keys_state();
        assert_eq!((l, p), (layers, points - 1 - i), "{key:?} removes a point, not the layer");
    }
    harness.key_press(Key::Delete);
    harness.run_steps(3);
    assert_eq!(harness.state().test_keys_state().1, layers - 1, "without points the layer goes");
}

/// The denoiser's part is checked only where the `oidn` folder has a library that loads.
#[test]
#[ignore]
fn ray_tracing_memory_is_freed_once_it_stays_off() {
    let mut harness = quiet_app();
    harness.state_mut().test_denoise_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("oidn"));
    let ctx = harness.ctx.clone();
    let traced = |h: &mut egui_kittest::Harness<'static, crate::app::PainterApp>| {
        h.state_mut().test_ray_trace(true);
        let start = std::time::Instant::now();
        h.run_steps(2);
        while !(h.state().test_ray_trace_shown() && h.state().test_ray_trace_done()) {
            h.run_steps(1);
            assert!(start.elapsed().as_secs() < 900, "the picture finishes");
        }
    };
    // Steps are a quarter second.
    let off = |h: &mut egui_kittest::Harness<'static, crate::app::PainterApp>, steps| {
        h.state_mut().test_ray_trace(false);
        h.run_steps(steps);
    };
    traced(&mut harness);
    let (targets, device, name) = harness.state_mut().test_ray_trace_held(&ctx);
    assert!(targets && device, "{name:?}");
    // Without a denoiser its worker stays as the record of why.
    let denoising = name.is_ok();
    println!("  denoiser: {name:?}");

    off(&mut harness, 8);
    let held = harness.state_mut().test_ray_trace_held(&ctx);
    assert!(held.0 && held.1, "a quick toggle keeps everything");
    traced(&mut harness);

    off(&mut harness, 30);
    let held = harness.state_mut().test_ray_trace_held(&ctx);
    assert_eq!(held, (false, !denoising, name.clone()), "freed, and the name is still known");
    harness.run_steps(30);
    assert_eq!(harness.state_mut().test_ray_trace_held(&ctx).1, !denoising, "asking for it loads nothing");
    traced(&mut harness);

    // A bake takes the memory at once, also from under a denoise job.
    harness.state_mut().test_ray_trace(false);
    harness.state_mut().test_start_bake(&ctx);
    harness.run_steps(2);
    let held = harness.state_mut().test_ray_trace_held(&ctx);
    assert_eq!((held.0, held.1), (false, !denoising), "freed for the bake");
    let start = std::time::Instant::now();
    while harness.state().test_baking() {
        harness.run_steps(1);
        assert!(start.elapsed().as_secs() < 900, "the bake finishes");
    }
    traced(&mut harness);
}

/// Parts covering the floor they are baked onto, a closed box sunk into it and
/// one with its hidden bottom left out: the floor inside them is black unless
/// occlusion rays pass their inside faces. Shadows beside them and under a
/// single sheet stay, and a low poly alone bakes the same either way.
#[test]
#[ignore]
fn bake_covered_spots() {
    use std::fmt::Write;
    let rs = render_state();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/bake_test");
    std::fs::create_dir_all(&dir).unwrap();
    let pos = vec![Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 1.0)];
    let uv = vec![glam::Vec2::ZERO, glam::Vec2::X, glam::Vec2::ONE, glam::Vec2::Y];
    let low = Mesh::from_parts("Floor".into(), pos, Some(vec![Vec3::Y; 4]), uv, vec![0, 2, 1, 0, 3, 2]);

    // Quads wound so their normals point out (up, for the floor and sheet).
    let mut obj = String::new();
    let mut count = 0;
    let mut quad = |obj: &mut String, q: [[f32; 3]; 4]| {
        for p in q {
            writeln!(obj, "v {} {} {}", p[0], p[1], p[2]).unwrap();
        }
        writeln!(obj, "f {} {} {} {}", count + 1, count + 2, count + 3, count + 4).unwrap();
        count += 4;
    };
    let flat = |x: f32, y: f32, z: f32, h: f32| [[x - h, y, z - h], [x - h, y, z + h], [x + h, y, z + h], [x + h, y, z - h]];
    quad(&mut obj, flat(0.0, 0.0, 0.0, 1.0));
    for (cx, bottom) in [(-0.5f32, true), (0.5, false)] {
        let (a, b, y0, y1, c, d) = (cx - 0.25, cx + 0.25, -0.02, 0.25, -0.25, 0.25);
        quad(&mut obj, [[a, y1, c], [a, y1, d], [b, y1, d], [b, y1, c]]);
        quad(&mut obj, [[a, y0, d], [b, y0, d], [b, y1, d], [a, y1, d]]);
        quad(&mut obj, [[b, y0, c], [a, y0, c], [a, y1, c], [b, y1, c]]);
        quad(&mut obj, [[b, y0, d], [b, y0, c], [b, y1, c], [b, y1, d]]);
        quad(&mut obj, [[a, y0, c], [a, y0, d], [a, y1, d], [a, y1, c]]);
        if bottom {
            quad(&mut obj, [[a, y0, c], [b, y0, c], [b, y0, d], [a, y0, d]]);
        }
    }
    // A sheet facing up: the floor only sees its back.
    quad(&mut obj, flat(0.0, 0.1, 0.65, 0.25));
    let high = dir.join("covered_spots_high.obj");
    std::fs::write(&high, obj).unwrap();

    let res = 256;
    let gpu_mesh = GpuMesh::new(&rs.device, &low);
    let bake = |mesh: &Mesh, gpu_mesh: &GpuMesh, settings: &BakeSettings| {
        let (baked, _, low_pos) = run_bake(&rs.device, &rs.queue, mesh, gpu_mesh, settings, res);
        // The five map textures, then any custom ones.
        let maps: Vec<Vec<u8>> = baked.maps.iter().chain(&baked.custom).map(|t| read_texture(&rs.device, &rs.queue, t)).collect();
        (maps, read_texture(&rs.device, &rs.queue, &low_pos))
    };
    let mut base = BakeSettings { high_poly: Some(high), front: 0.05, rear: 0.05, ..Default::default() };
    base.apply_quality(crate::bake::Quality::Draft);
    // Custom maps trace their own rays: an exposure from straight above.
    let k = base.add_custom(crate::bake::CustomKind::Exposure);
    (base.custom[k].elevation, base.custom[k].distance) = (90.0, 0.5);
    let mut results = Vec::new();
    for on in [false, true] {
        let (maps, low_pos) = bake(&low, &gpu_mesh, &BakeSettings { ao_ignore_backfaces: on, ..base.clone() });
        let points: Vec<[f32; 3]> = low_pos
            .chunks_exact(16)
            .map(|b| [0, 1, 2].map(|k| f32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap())))
            .collect();
        // Mean of a map A channel (0 AO, 2 cavity) over a square of the floor.
        let mean = |channel: usize, x: f32, z: f32, h: f32| {
            let v: Vec<f32> = (0..points.len())
                .filter(|&i| (points[i][0] - x).abs() < h && (points[i][2] - z).abs() < h)
                .map(|i| maps[0][i * 4 + channel] as f32 / 255.0)
                .collect();
            assert!(v.len() > 20, "texels at {x}, {z}");
            v.iter().sum::<f32>() / v.len() as f32
        };
        let ao: Vec<u8> = maps[0].chunks_exact(4).flat_map(|p| [p[0], p[0], p[0], 255]).collect();
        let file = dir.join(format!("covered_spots_ao_{}.png", if on { "on" } else { "off" }));
        image::save_buffer(file, &ao, res, res, image::ExtendedColorType::Rgba8).unwrap();
        // The exposure map's first channel under the closed box.
        let exposed: Vec<f32> = (0..points.len())
            .filter(|&i| (points[i][0] + 0.5).abs() < 0.15 && points[i][2].abs() < 0.15)
            .map(|i| crate::gpu::f16_to_f32(u16::from_le_bytes([maps[5][i * 8], maps[5][i * 8 + 1]])))
            .collect();
        let exposed = exposed.iter().sum::<f32>() / exposed.len() as f32;
        println!("  exposure under the box: {exposed:.2}");
        assert_eq!(exposed > 0.5, on, "exposure passes the box's inside only when asked ({exposed})");
        let r = [
            mean(0, -0.5, 0.0, 0.15),
            mean(0, 0.5, 0.0, 0.15),
            mean(2, -0.5, 0.0, 0.15),
            mean(0, -0.5, 0.3, 0.04),
            mean(0, 0.85, 0.0, 0.04),
            mean(0, 0.0, 0.65, 0.15),
        ];
        // AO along a line out from the closed box's wall (at z = 0.25).
        let profile: Vec<String> = [0.255, 0.265, 0.28, 0.3, 0.33, 0.4, 0.5]
            .iter()
            .map(|&z| {
                let v: Vec<f32> = (0..points.len())
                    .filter(|&i| (points[i][0] + 0.5).abs() < 0.1 && (points[i][2] - z).abs() < 0.004)
                    .map(|i| maps[0][i * 4] as f32 / 255.0)
                    .collect();
                format!("{z}: {:.3}", v.iter().sum::<f32>() / v.len().max(1) as f32)
            })
            .collect();
        println!("  out from the wall: {}", profile.join(", "));
        println!("  {}: closed {:.2}, open bottom {:.2}, cavity {:.2}, beside {:.2} {:.2}, under sheet {:.2}", if on { "on" } else { "off" }, r[0], r[1], r[2], r[3], r[4], r[5]);
        results.push(r);
    }
    let (off, on) = (results[0], results[1]);
    for k in 0..3 {
        assert!(off[k] < 0.1, "covered and black without ({k}: {})", off[k]);
        assert!(on[k] > 0.9, "open with it ({k}: {})", on[k]);
    }
    for k in 3..6 {
        assert!(off[k] < 0.9, "there is a shadow to keep ({k}: {})", off[k]);
        // Not exact: without the setting the covered black also bleeds a
        // little into the shadow through the denoiser.
        assert!((on[k] - off[k]).abs() < 0.03, "shadows stay ({k}: {} {})", off[k], on[k]);
    }

    let ball = crate::mesh::Primitive::MaterialBall.build();
    let gpu_ball = GpuMesh::new(&rs.device, &ball);
    let mut alone = BakeSettings::default();
    alone.apply_quality(crate::bake::Quality::Draft);
    let (a, _) = bake(&ball, &gpu_ball, &alone);
    let (b, _) = bake(&ball, &gpu_ball, &BakeSettings { ao_ignore_backfaces: false, ..alone.clone() });
    assert!(a == b, "a low poly alone bakes the same either way");
}
