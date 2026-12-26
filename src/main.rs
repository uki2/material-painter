// Release builds open without a console window (crashes go to the crash log).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod bake;
mod bake_cache;
mod brushes;
mod bvh;
mod cage;
mod crash;
mod denoise;
mod engine;
mod environment;
mod export;
mod glb;
mod gpu;
mod graph;
mod icons;
mod import;
mod library;
mod mcp;
mod mesh;
mod parts;
mod pen;
mod polyfill;
mod post;
mod presets;
#[cfg(test)]
mod bake_edges_test;
#[cfg(test)]
mod preview_test;
mod raytrace;
mod select;
mod skew;
mod spacemouse;
mod spp;
mod spp_import;
mod textures;
mod theme;
mod undo;
mod unwrap;
mod update;
mod viewport;

use eframe::{egui_wgpu, wgpu};
use std::sync::Arc;

fn main() -> eframe::Result {
    crash::install();
    // What the last update left behind (the download, the replaced files).
    std::thread::spawn(update::clean_up);
    let mut options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Material Painter")
            .with_inner_size([1600.0, 960.0])
            .with_min_inner_size([1100.0, 680.0])
            .with_app_id("material-painter")
            .with_icon(app_icon()),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    pen::install(&mut options);
    // Request the adapter's full limits: high-poly bake sources need large
    // storage buffers, and the compositor binds many textures per pass.
    if let egui_wgpu::WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        setup.power_preference = app::prefs::Preferences::power_preference();
        setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
            label: Some("material painter device"),
            required_limits: adapter.limits(),
            // The path tracer times its samples, to trace several per frame.
            required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        });
    }
    let result = eframe::run_native(
        "Material Painter",
        options,
        Box::new(|cc| Ok(Box::new(app::PainterApp::new(cc)?))),
    );
    // An update downloaded in the app goes in now that the window is closed.
    update::finish();
    result
}

/// The window and taskbar icon (the copper material ball).
fn app_icon() -> eframe::egui::IconData {
    let img = image::load_from_memory(include_bytes!("../assets/ui/icon.png")).expect("bundled icon decodes").into_rgba8();
    eframe::egui::IconData { width: img.width(), height: img.height(), rgba: img.into_raw() }
}
