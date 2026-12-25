//! Painting skew: a brush in the 3D view that straightens the bake's rays
//! toward the low poly's face normals where details come out slanted (see
//! [`crate::skew`]), the Auto estimate, and the tint that shows the mask. The
//! masks are part of the bake settings (`BakeSettings::skew`), so the live
//! preview and the cage overlay follow them like the cage paint.

use super::cage_paint::CageBrush;
use super::{PainterApp, ViewKind, icons, theme};
use crate::mesh::Mesh;
use crate::skew::{self, Dab, Stroke, TexelMap, TintMesh};
use crate::viewport::OverlaySlot;
use eframe::egui::{self, Color32};
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

/// A change the bake window asked for, applied once the window is drawn.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum SkewAction {
    Auto,
    Reset,
}

pub(super) struct SkewBrush {
    /// Dragging in the 3D view paints skew (instead of the tool).
    pub on: bool,
    /// Radius in screen points.
    pub radius: f32,
    pub strength: f32,
    pub pending: Option<SkewAction>,
    /// Where the brush is drawn this frame: center and radius, in screen points.
    pub cursor: Option<(egui::Pos2, f32)>,
    stroke: Option<SkewStroke>,
    cache: Option<Cache>,
}

impl Default for SkewBrush {
    fn default() -> Self {
        Self { on: false, radius: 40.0, strength: 1.0, pending: None, cursor: None, stroke: None, cache: None }
    }
}

impl SkewBrush {
    pub fn stroking(&self) -> bool {
        self.stroke.is_some()
    }
}

/// The drag in progress: where it was last frame, and each touched set's mask
/// at full precision (slow strokes add less than a mask step per frame).
struct SkewStroke {
    last: Vec3,
    values: HashMap<usize, Vec<f32>>,
}

/// What the brush and the tint derive from the mesh.
struct Cache {
    mesh: Arc<Mesh>,
    hidden: Vec<bool>,
    key: u64,
    faces: Vec<Vec3>,
    /// Per texture set, built when the brush first reaches it.
    maps: HashMap<usize, TexelMap>,
    /// Per texture set: world bounds of its triangles.
    bounds: Vec<(Vec3, Vec3)>,
    tint: TintMesh,
    /// The masks the tint overlay shows.
    drawn: Option<skew::SkewMasks>,
}

impl Cache {
    fn new(mesh: Arc<Mesh>, hidden: Vec<bool>) -> Cache {
        let is_hidden = |k: usize| hidden.get(k).copied().unwrap_or(false);
        let bounds = (0..mesh.sets.len().max(1))
            .map(|set| {
                let tris = skew::set_tris(&mesh, set);
                mesh.indices[tris.start as usize * 3..tris.end as usize * 3]
                    .iter()
                    .map(|&i| Vec3::from_array(mesh.vertices[i as usize].pos))
                    .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)))
            })
            .collect();
        Cache {
            key: skew::mesh_key(&mesh),
            faces: skew::face_normals(&mesh),
            tint: TintMesh::build(&mesh, is_hidden),
            maps: HashMap::new(),
            bounds,
            drawn: None,
            mesh,
            hidden,
        }
    }
}

/// The skew controls of the bake window (high-poly bakes), under the cage
/// brush; only one of the two brushes is on at a time.
pub(super) fn skew_brush_ui(ui: &mut egui::Ui, b: &mut SkewBrush, cage: &mut CageBrush, painted: bool, cage_file: bool) {
    // Turning the cage brush on turns this one off.
    b.on &= !cage.on;
    ui.horizontal(|ui| {
        if ui
            .add(theme::selectable(b.on, theme::with_icon(icons::PAINT_BRUSH, "Paint skew")))
            .on_hover_text("Where bolts or grooves bake slanted, drag over them: rays turn from the averaged direction to straight into the face. Ctrl+drag turns them back; Shift+drag clears.")
            .clicked()
        {
            b.on = !b.on;
            cage.on &= !b.on;
        }
        if ui
            .add_enabled(!cage_file, egui::Button::new(theme::with_icon(icons::MAGIC_WAND, "Auto skew")))
            .on_hover_text("Straightens the flat faces whose rays lean, fading out over the front distance toward their edges. Curved surfaces are left alone. Replaces the skew paint.")
            .on_disabled_hover_text("Not available with a cage mesh; paint it instead.")
            .clicked()
        {
            b.pending = Some(SkewAction::Auto);
        }
        if ui.add_enabled(painted, egui::Button::new("Reset skew")).on_hover_text("Averaged directions everywhere").clicked() {
            b.pending = Some(SkewAction::Reset);
        }
    });
    if b.on {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Size").color(theme::TEXT_DIM));
            ui.add(egui::Slider::new(&mut b.radius, 5.0..=300.0).max_decimals(0).suffix(" px"));
            ui.label(egui::RichText::new("Strength").color(theme::TEXT_DIM));
            ui.add(egui::Slider::new(&mut b.strength, 0.1..=4.0).max_decimals(1));
        });
        ui.label(
            egui::RichText::new("Drag: straighten · Ctrl+drag: back to averaged · Shift+drag: clear. Blue shows the painted skew.")
                .small()
                .color(theme::TEXT_DIM),
        );
    }
}

impl PainterApp {
    /// Whether 3D view drags paint skew.
    pub(super) fn skew_brush_active(&self) -> bool {
        self.skew_brush.on && self.show_bake && self.bake_settings.high_poly.is_some()
    }

    /// Replaces the masks with the Auto estimate.
    pub(super) fn auto_skew(&mut self) {
        let s = &self.bake_settings;
        self.bake_settings.skew = skew::auto_masks(&self.mesh, s.hard_edge_angle, s.front);
        self.status = if self.bake_settings.skew.is_empty() {
            "Auto skew: no flat face leans, so nothing to straighten.".into()
        } else {
            "Auto skew: flat faces straightened.".into()
        };
    }

    /// The MCP `skew` option: "auto" or "none".
    pub(super) fn mcp_skew(&mut self, args: &serde_json::Value) -> Result<(), String> {
        match args.get("skew").and_then(serde_json::Value::as_str) {
            Some("auto") => {
                if self.bake_settings.high_poly.is_none() || self.bake_settings.cage.is_some() {
                    return Err("skew 'auto' needs a high poly and no cage file".into());
                }
                self.auto_skew();
            }
            Some("none") => self.bake_settings.skew.clear(),
            Some(x) => return Err(format!("skew must be auto or none, not '{x}'")),
            None => {}
        }
        Ok(())
    }

    /// Applies what the bake window asked for, ends finished strokes and
    /// keeps the tint in step with the masks. Call every frame.
    pub(super) fn update_skew(&mut self, ctx: &egui::Context) {
        match self.skew_brush.pending.take() {
            Some(SkewAction::Auto) => self.auto_skew(),
            Some(SkewAction::Reset) => {
                self.bake_settings.skew.clear();
                self.status = "Skew paint removed.".into();
            }
            None => {}
        }
        if !ctx.input(|i| i.pointer.any_down()) && self.skew_brush.stroke.take().is_some() {
            // The cage preview probes again now that the stroke is over.
            ctx.request_repaint();
        }
        if !self.skew_brush_active() {
            self.skew_brush.cache = None;
            if self.overlays.is_set(OverlaySlot::Skew) {
                self.overlays.clear(OverlaySlot::Skew);
                ctx.request_repaint();
            }
            return;
        }
        self.ensure_skew_cache();
        let cache = self.skew_brush.cache.as_mut().expect("just ensured");
        if cache.drawn.as_ref() != Some(&self.bake_settings.skew) {
            let tris = cache.tint.overlay(&self.bake_settings.skew);
            self.overlays.set(&self.rs.device, OverlaySlot::Skew, &tris, &[]);
            cache.drawn = Some(self.bake_settings.skew.clone());
            ctx.request_repaint();
        }
    }

    fn ensure_skew_cache(&mut self) {
        let hidden = &self.sets.hidden;
        if self.skew_brush.cache.as_ref().is_some_and(|c| Arc::ptr_eq(&c.mesh, &self.mesh) && c.hidden == *hidden) {
            return;
        }
        self.skew_brush.cache = Some(Cache::new(self.mesh.clone(), hidden.clone()));
    }

    /// Paints skew under the cursor while the brush is on. `cursor`: view
    /// pixels; `at_ui`: the same point in screen points. True when it took the input.
    pub(super) fn skew_brush_input(&mut self, ui: &egui::Ui, cursor: Option<Vec2>, at_ui: Option<egui::Pos2>, down: bool) -> bool {
        self.skew_brush.cursor = None;
        // A drag that leaves the model stays the brush's, not the tool's.
        let stroking = down && self.skew_brush.stroking();
        let Some(px) = cursor else { return stroking };
        let size = Vec2::new(self.views.view3d.size[0] as f32, self.views.view3d.size[1] as f32);
        let (o, d) = self.cam.ray(px, size);
        let Some(hit) = self.bvh.raycast(o, d) else { return stroking };
        if let Some(p) = at_ui {
            self.skew_brush.cursor = Some((p, self.skew_brush.radius));
        }
        ui.ctx().request_repaint();
        if !down {
            return false;
        }
        // The brush's world radius at the hit's depth.
        let eye = self.cam.eye();
        let fwd = (self.cam.target - eye).normalize();
        let px_world = 2.0 * (self.cam.fov_y * 0.5).tan() / size.y.max(1.0);
        let radius = self.skew_brush.radius * self.ppp * (hit.pos - eye).dot(fwd).max(1e-4) * px_world;
        let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        // Time-based, so the rate doesn't follow the frame rate.
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        let (stroke, amount) = if shift {
            (Stroke::Clear, dt * 16.0)
        } else {
            (if ctrl { Stroke::Back } else { Stroke::Straighten }, self.skew_brush.strength * dt * 4.0)
        };
        self.ensure_skew_cache();
        let cache = self.skew_brush.cache.as_mut().expect("just ensured");
        let toward = cache.faces[hit.tri as usize];
        let state = self.skew_brush.stroke.get_or_insert_with(|| SkewStroke { last: hit.pos, values: HashMap::new() });
        // Joined to last frame's point, so a quick drag doesn't leave dots;
        // not across a jump to something else.
        let from = if state.last.distance(hit.pos) < radius * 3.0 { state.last } else { hit.pos };
        state.last = hit.pos;
        let dab = Dab { a: from, b: hit.pos, radius, toward, amount, stroke };
        let masks = &mut self.bake_settings.skew;
        for set in 0..cache.bounds.len() {
            let (lo, hi) = cache.bounds[set];
            let reaches = lo.cmple(from.max(hit.pos) + radius).all() && hi.cmpge(from.min(hit.pos) - radius).all();
            if !reaches || cache.hidden.get(set).copied().unwrap_or(false) {
                continue;
            }
            let map = cache.maps.entry(set).or_insert_with(|| TexelMap::build(&cache.mesh, set));
            let values = state.values.entry(set).or_insert_with(|| skew::to_values(masks.get(&set).map(|m| &**m)));
            if dab.apply(map, &cache.faces, values) {
                match skew::from_values(values, cache.key) {
                    Some(m) => {
                        masks.insert(set, Arc::new(m));
                    }
                    None => {
                        masks.remove(&set);
                    }
                }
            }
        }
        true
    }

    /// The skew brush's outline over the 3D view.
    pub(super) fn draw_skew_brush(&self, painter: &egui::Painter, kind: ViewKind) {
        if kind != ViewKind::V3d || !self.skew_brush_active() {
            return;
        }
        let Some((c, r)) = self.skew_brush.cursor else { return };
        // The ring says what a drag does now.
        let mods = painter.ctx().input(|i| i.modifiers);
        let (color, label) = if mods.shift {
            (Color32::from_rgb(235, 235, 235), "Clear")
        } else if mods.ctrl || mods.command {
            (Color32::from_rgb(255, 200, 80), "Averaged")
        } else {
            (Color32::from_rgb(90, 190, 255), "Straighten")
        };
        painter.circle_stroke(c, r, egui::Stroke::new(2.0, Color32::from_black_alpha(140)));
        painter.circle_stroke(c, r, egui::Stroke::new(1.0, color));
        let at = c + egui::vec2(0.0, r + 10.0);
        let font = egui::FontId::proportional(12.0);
        painter.text(at + egui::vec2(1.0, 1.0), egui::Align2::CENTER_CENTER, label, font.clone(), Color32::from_black_alpha(180));
        painter.text(at, egui::Align2::CENTER_CENTER, label, font, color);
    }

    /// The most skewed texel over every set (offscreen tests).
    #[cfg(test)]
    pub(crate) fn test_skew_max(&self) -> u8 {
        self.bake_settings.skew.values().flat_map(|m| m.data().iter().copied()).max().unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn test_skew_masks(&self) -> skew::SkewMasks {
        self.bake_settings.skew.clone()
    }

    #[cfg(test)]
    pub(crate) fn test_cage_brush_on(&self) -> bool {
        self.cage_brush.on
    }

    /// The cage preview shows the current settings (offscreen tests).
    #[cfg(test)]
    pub(crate) fn test_cage_probe_current(&self) -> bool {
        let key = crate::cage::ProbeKey::new(&self.mesh, &self.bake_settings);
        self.cage_preview.probe.as_ref().is_some_and(|p| p.key == key)
    }

    /// Saves the project, then removes the paint (offscreen tests).
    #[cfg(test)]
    pub(crate) fn test_save_and_clear_skew(&mut self, path: &std::path::Path) {
        self.save_project(path).expect("saves");
        self.bake_settings.skew.clear();
    }

    #[cfg(test)]
    pub(crate) fn test_open(&mut self, path: &std::path::Path, ctx: &egui::Context) {
        self.open_project(path, ctx).expect("opens");
    }

}
