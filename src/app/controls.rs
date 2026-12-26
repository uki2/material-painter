//! What keys and mouse buttons mean under the two control presets (Preferences >
//! Viewport & navigation > Controls): Blender's default key map, or this app's own.
//! Everything that differs between them is decided here; the rest of the app asks
//! for a command or a navigation, not for a key.

use super::{Action, Layout, PainterApp, Tool, ViewKind, Workspace, theme};
use crate::mesh::Primitive;
use crate::viewport::{AxisView, OrbitCam, ViewMode};
use eframe::egui;
use egui::{Color32, Key, Modifiers, PointerButton, Pos2, Rect, Stroke, vec2};
use glam::Vec2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Controls {
    /// Blender's default key map, wherever the app has the matching function.
    Blender,
    /// The app's own controls.
    Native,
}

/// Blender's "rotate sensitivity" for turntable orbit: 0.4 degrees per pixel.
const BLENDER_ORBIT: f32 = 0.4 * std::f32::consts::PI / 180.0;
/// Blender's step for numpad orbit.
const ORBIT_STEP: f32 = 15.0 * std::f32::consts::PI / 180.0;
/// Pixels numpad pan moves the view by.
const PAN_STEP: f32 = 32.0;
/// One wheel notch or numpad +/- in the 3D view, the 2D view and the graph editor.
const ZOOM_3D: f32 = 1.2;
const ZOOM_2D: f32 = 1.25;
const ZOOM_GRAPH: f32 = 1.081;
/// Ctrl+MMB drag zoom: e-fold per this many points.
const DRAG_ZOOM: f32 = 0.006;
/// Points an Alt+MMB drag travels before it snaps the view.
const SNAP_DRAG: f32 = 30.0;
/// Points of mouse travel that take the brush flow from nothing to full (Blender's radial control).
const STRENGTH_TRAVEL: f32 = 165.0;
/// Radius the flow and angle circles are drawn with.
const RADIAL_RING: f32 = 100.0;

const ZOOM_DIST: std::ops::RangeInclusive<f32> = 0.3..=40.0;

impl Controls {
    pub const ALL: [Controls; 2] = [Controls::Blender, Controls::Native];

    pub fn name(self) -> &'static str {
        match self {
            Controls::Blender => "Blender",
            Controls::Native => "Material Painter",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Controls::Blender => "blender",
            Controls::Native => "material_painter",
        }
    }

    fn blender(self) -> bool {
        self == Controls::Blender
    }

    /// The pitch a camera may have after free orbiting (3D mouse): the app's own controls
    /// stop short of the poles, Blender's turntable goes over them.
    pub fn limit_pitch(self, pitch: f32) -> f32 {
        if self.blender() { crate::viewport::wrap_angle(pitch) } else { pitch.clamp(-1.55, 1.55) }
    }
}

/// What a key press asks for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Command {
    Tool(Tool),
    BrushSize(f32),
    Radial(RadialProp),
    Symmetry,
    Wireframe,
    Stabilizer,
    SampleColor,
    /// The app's F: frame both views, keeping their direction.
    Reframe,
    /// Frame the mesh in the view under the pointer.
    Frame,
    MaterialView,
    /// Step through the view modes.
    StepView(isize),
    Layout(Layout),
    Maximize,
    Help,
    RayTrace,
    Delete,
    Menu(MenuKind),
    Sidebar,
    Toolbar,
    Quit,
    Axis(AxisView),
    /// Orbit by numpad steps: right and up positive.
    Orbit(i8, i8),
    /// Pan by numpad steps: the view moves right and up.
    Pan(i8, i8),
    Opposite,
    /// Zoom by wheel notches, in positive.
    Zoom(i8),
    Orthographic,
}

/// What a key means. `numpad`: it came from the numeric keypad (egui reports both the
/// same; see `crate::pen::from_numpad`).
pub(super) fn command(controls: Controls, key: Key, mods: Modifiers, numpad: bool) -> Option<Command> {
    use Command as C;
    let ctrl = mods.ctrl || mods.command;
    let plain = !ctrl && !mods.shift && !mods.alt;
    if controls.blender() {
        if numpad && !mods.alt && !mods.shift {
            let views = [(Key::Num1, AxisView::Front, AxisView::Back), (Key::Num3, AxisView::Right, AxisView::Left), (Key::Num7, AxisView::Top, AxisView::Bottom)];
            if let Some((_, view, opposite)) = views.iter().find(|v| v.0 == key) {
                return Some(C::Axis(if ctrl { *opposite } else { *view }));
            }
            let step = match key {
                Key::Num2 => Some((0, -1)),
                Key::Num4 => Some((-1, 0)),
                Key::Num6 => Some((1, 0)),
                Key::Num8 => Some((0, 1)),
                _ => None,
            };
            if let Some((x, y)) = step {
                return Some(if ctrl { C::Pan(x, y) } else { C::Orbit(x, y) });
            }
            return match key {
                Key::Period => Some(C::Frame),
                Key::Num5 if !ctrl => Some(C::Orthographic),
                Key::Num9 if !ctrl => Some(C::Opposite),
                // Ctrl with the keypad's + and - zooms the interface, as egui does.
                Key::Plus if !ctrl => Some(C::Zoom(1)),
                Key::Minus if !ctrl => Some(C::Zoom(-1)),
                _ => None,
            };
        }
        if mods.alt {
            return None;
        }
        match (ctrl, mods.shift, key) {
            (false, false, Key::F) => return Some(C::Radial(RadialProp::Size)),
            (false, true, Key::F) => return Some(C::Radial(RadialProp::Flow)),
            (true, false, Key::F) => return Some(C::Radial(RadialProp::Angle)),
            (_, true, Key::X) => return Some(C::SampleColor),
            (false, true, Key::Z) => return Some(C::Wireframe),
            (false, false, Key::Z) => return Some(C::Menu(MenuKind::Shading)),
            (false, true, Key::C) | (_, false, Key::Home) => return Some(C::Frame),
            (false, true, Key::S) => return Some(C::Stabilizer),
            (false, false, Key::N) => return Some(C::Sidebar),
            (false, false, Key::T) => return Some(C::Toolbar),
            (true, false, Key::N) => return Some(C::Menu(MenuKind::NewProject)),
            (true, false, Key::Q) => return Some(C::Quit),
            (true, false, Key::Space) => return Some(C::Maximize),
            _ => {}
        }
    }
    if !plain {
        return None;
    }
    Some(match key {
        Key::Num1 => C::Tool(Tool::Paint),
        Key::Num2 => C::Tool(Tool::Eraser),
        Key::Num3 | Key::P => C::Tool(Tool::PolyFill),
        Key::Num4 | Key::L => C::Tool(Tool::Path),
        Key::Num5 => C::Tool(Tool::Clone),
        Key::Num6 => C::Tool(Tool::Smear),
        Key::I => C::Tool(Tool::Picker),
        // Blender scales by 0.9 per press.
        Key::OpenBracket => C::BrushSize(if controls.blender() { 0.9 } else { 1.0 / 1.15 }),
        Key::CloseBracket => C::BrushSize(if controls.blender() { 1.0 / 0.9 } else { 1.15 }),
        Key::W => C::Wireframe,
        Key::X => C::Symmetry,
        Key::F if !controls.blender() => C::Reframe,
        Key::M => C::MaterialView,
        Key::C | Key::ArrowDown => C::StepView(1),
        Key::ArrowUp => C::StepView(-1),
        Key::F1 if controls.blender() => C::Help,
        Key::F1 => C::Layout(Layout::Split),
        Key::F5 if controls.blender() => C::Layout(Layout::Split),
        Key::F2 => C::Layout(Layout::View3d),
        Key::F3 => C::Layout(Layout::View2d),
        Key::F10 => C::RayTrace,
        Key::Delete => C::Delete,
        _ => return None,
    })
}

/// What a drag with a mouse button does to a view.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Nav {
    Orbit,
    Pan,
    Zoom,
    /// Snap to the neighboring axis view in the drag's direction.
    Snap,
    Environment,
    /// Drag brush size and hardness.
    Brush,
}

/// Whether dragging `button` with `mods` does `nav` in a view. `stencil`: one is on screen,
/// which then takes the right button (see [`stencil_drag`]).
pub(super) fn drags(controls: Controls, view: ViewKind, nav: Nav, button: PointerButton, mods: Modifiers, stencil: bool) -> bool {
    use PointerButton::{Middle, Primary, Secondary};
    let (alt, shift, ctrl) = (mods.alt, mods.shift, mods.ctrl);
    match (controls, view) {
        (Controls::Native, ViewKind::V3d) => match nav {
            Nav::Orbit => (button == Primary && alt) || (button == Secondary && !alt && !shift && !ctrl),
            Nav::Pan => button == Middle,
            Nav::Zoom => button == Secondary && alt,
            Nav::Environment => button == Secondary && shift,
            Nav::Brush => button == Secondary && ctrl,
            Nav::Snap => false,
        },
        (Controls::Native, ViewKind::V2d) => nav == Nav::Pan && (button == Middle || button == Secondary || (button == Primary && alt)),
        (Controls::Blender, ViewKind::V3d) => match nav {
            Nav::Orbit => (button == Primary && alt) || (button == Middle && !alt && !shift && !ctrl),
            Nav::Pan => button == Middle && shift && !ctrl && !alt,
            Nav::Zoom => button == Middle && ctrl && !alt,
            Nav::Snap => button == Middle && alt,
            Nav::Environment => button == Secondary && (alt || (shift && !ctrl && !stencil)),
            Nav::Brush => button == Secondary && ctrl && !alt && !stencil,
        },
        (Controls::Blender, ViewKind::V2d) => match nav {
            Nav::Pan => (button == Middle && !ctrl) || (button == Primary && alt),
            Nav::Zoom => button == Middle && ctrl,
            _ => false,
        },
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum StencilDrag {
    Move,
    Scale,
    Rotate,
}

/// Blender moves, scales and turns a stencil with the right button.
pub(super) fn stencil_drag(controls: Controls, mods: Modifiers) -> Option<StencilDrag> {
    (controls.blender() && !mods.alt).then_some(if mods.ctrl {
        StencilDrag::Rotate
    } else if mods.shift {
        StencilDrag::Scale
    } else {
        StencilDrag::Move
    })
}

/// Ctrl+click inverts the brush: the paint tool erases.
pub(super) fn inverts(controls: Controls, mods: Modifiers) -> bool {
    controls.blender() && mods.ctrl
}

/// Keys named in menus and tooltips.
pub(super) struct Hints {
    pub frame: &'static str,
    pub redo: &'static str,
    pub split: &'static str,
    pub split_tip: &'static str,
    pub wire: &'static str,
    pub wire_tip: &'static str,
    pub brush_size: &'static str,
    pub env_rotate: &'static str,
    pub ready: &'static str,
    pub stencil: &'static str,
    pub graph: &'static str,
}

pub(super) fn hints(controls: Controls) -> &'static Hints {
    match controls {
        Controls::Native => &Hints {
            frame: "F",
            redo: "Ctrl+Y",
            split: "F1",
            split_tip: "3D and 2D side by side (F1)",
            wire: "Wireframe (3D)  W",
            wire_tip: "Wireframe in the 3D view (W)",
            brush_size: "Brush size ([ and ] to shrink / grow, Ctrl+right-drag in the view)",
            env_rotate: "A sun-like light on top of the environment: crisp highlights and contact shadows. It turns with the environment rotation (Shift+right-drag).",
            ready: "Ready. Paint with LMB, orbit with Alt+LMB or RMB, pan with MMB.",
            stencil: "Hold S over the view: drag to move, right-drag to scale and turn.",
            graph: "Right-click / Space: add node  ·  Drag empty: select  ·  F: frame  ·  Ctrl+D / C / V  ·  Del  ·  Middle drag: pan",
        },
        Controls::Blender => &Hints {
            frame: "Home",
            redo: "Ctrl+Shift+Z",
            split: "F5",
            split_tip: "3D and 2D side by side (F5)",
            wire: "Wireframe (3D)  Shift+Z",
            wire_tip: "Wireframe in the 3D view (Shift+Z or W)",
            brush_size: "Brush size (F, or [ and ] to shrink / grow)",
            env_rotate: "A sun-like light on top of the environment: crisp highlights and contact shadows. It turns with the environment rotation (Alt+right-drag).",
            ready: "Ready. Paint with LMB, orbit with MMB, pan with Shift+MMB, brush size with F.",
            stencil: "Right-drag to move the stencil, Shift+right-drag to scale, Ctrl+right-drag to turn.",
            graph: "Right-click / Shift+A: add node  ·  X: delete  ·  Shift+D: duplicate  ·  Ctrl+right-drag: cut links  ·  Home: frame  ·  Middle drag: pan",
        },
    }
}

/// The help window's rows.
pub(super) fn help(controls: Controls) -> &'static [(&'static str, &'static str)] {
    match controls {
        Controls::Native => &[
            ("LMB", "Paint / erase"),
            ("Alt + LMB  or  RMB", "Orbit (3D) · pan (2D)"),
            ("MMB", "Pan"),
            ("Alt + RMB / Wheel", "Zoom"),
            ("Shift + RMB", "Rotate environment"),
            ("Ctrl + RMB", "Brush size (→) / hardness (↑)"),
            ("Alt + double-click", "Set orbit center on the mesh"),
            ("3D mouse", "Twist / tilt: turn · push: move · pull: zoom · side buttons: frame"),
            ("[  ]", "Brush size"),
            ("Shift + click", "Straight line from the last stroke"),
            ("Ctrl+G", "Material Designer (the selected layer's graph)"),
            ("Ctrl+PageUp / PageDown", "Switch workspace"),
            ("1 / 2 / I", "Paint / Eraser / Pick material"),
            ("X", "Toggle X symmetry"),
            ("F", "Frame mesh"),
            ("Up / Down", "Previous / next view (material, channels, baked maps)"),
            ("M", "Material view"),
            ("F1 / F2 / F3", "3D+2D / 3D / 2D"),
            ("Ctrl+Z / Ctrl+Y", "Undo / redo"),
            ("Ctrl+S / Ctrl+Shift+S", "Save / save as"),
            ("Ctrl+O", "Open project"),
            ("Ctrl+Shift+E", "Export textures"),
            ("Double-click (shelf)", "Add to the layer stack"),
            ("Drag (shelf)", "Drop on a view or in the layer stack"),
            ("Ctrl + wheel (shelf)", "Thumbnail size"),
            ("Delete (layers)", "Delete the selected layer, or its mask when the mask is selected"),
            ("Drag (layers)", "Reorder; drop on a folder's middle to put it inside"),
        ],
        Controls::Blender => &[
            ("LMB  /  Ctrl + LMB", "Paint  /  erase"),
            ("Shift + click", "Straight line from the last stroke"),
            ("MMB  /  Alt + LMB", "Orbit (3D) · pan (2D)"),
            ("Shift + MMB  /  Ctrl + MMB", "Pan  /  zoom"),
            ("Wheel, Numpad + / -", "Zoom"),
            ("Alt + MMB drag / click", "Snap the view / set orbit center"),
            ("Numpad 1 / 3 / 7", "Front / right / top (with Ctrl: the opposite side)"),
            ("Numpad 2 4 6 8 / 9", "Orbit in steps (with Ctrl: pan) / opposite side"),
            ("Home, Numpad .", "Frame mesh"),
            ("RMB", "Brush settings at the cursor"),
            ("F / Shift+F / Ctrl+F", "Brush size / flow / tip angle: move, click to set, right-click to cancel"),
            ("[  ]", "Brush size"),
            ("Ctrl + RMB", "Brush size (→) / hardness (↑)"),
            ("Shift+X", "Pick the material under the cursor"),
            ("Stencil: RMB / Shift / Ctrl", "Move / scale / turn it (or hold S)"),
            ("Alt + RMB, Shift + RMB", "Rotate environment"),
            ("Shift+S", "Stabilizer on / off"),
            ("1 / 2 / I", "Paint / Eraser / Pick material"),
            ("X", "Toggle X symmetry"),
            ("Up / Down", "Previous / next view (material, channels, baked maps)"),
            ("Z  /  Shift+Z", "Shading menu  /  wireframe"),
            ("M", "Material view"),
            ("F5 / F2 / F3", "3D+2D / 3D / 2D"),
            ("Ctrl+Space", "Maximize the view under the cursor"),
            ("N / T", "Side panels / toolbar"),
            ("F1", "This window"),
            ("Ctrl+Z / Ctrl+Shift+Z", "Undo / redo"),
            ("Ctrl+N / O / S / Shift+S", "New / open / save / save as"),
            ("Ctrl+Shift+E / Ctrl+Q", "Export textures / quit"),
            ("Ctrl+G, Ctrl+PageUp / Down", "Material Designer, switch workspace"),
            ("3D mouse", "Twist / tilt: turn · push: move · pull: zoom · side buttons: frame"),
            ("Graph editor", "Shift+A add · X delete · Shift+D duplicate · A / Alt+A select all / none"),
            ("", "Ctrl+RMB drag cuts links · Home, Numpad . frame"),
            ("Delete (layers)", "Delete the selected layer, or its mask when the mask is selected"),
            ("Shelf", "Double-click or drag to add · Ctrl + wheel: thumbnail size"),
            ("Drag (layers)", "Reorder; drop on a folder's middle to put it inside"),
        ],
    }
}

/// The brush value an F key drags.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum RadialProp {
    Size,
    Flow,
    Angle,
}

struct Radial {
    prop: RadialProp,
    start: Pos2,
    original: f32,
}

impl Radial {
    /// The value with the pointer at `at`. Size follows the circle's rim; flow grows
    /// toward the left, and the angle is read around a center beside the start, both as
    /// Blender's radial control does.
    fn value(&self, at: Pos2) -> f32 {
        let dx = at.x - self.start.x;
        match self.prop {
            RadialProp::Size => (self.original + 2.0 * dx).clamp(2.0, 800.0),
            RadialProp::Flow => (self.original - dx / STRENGTH_TRAVEL).clamp(0.01, 1.0),
            RadialProp::Angle => {
                let center = self.start - RADIAL_RING * egui::Vec2::angled(self.original.to_radians());
                if at.distance(center) < 1.0 { self.original } else { (at - center).angle().to_degrees() }
            }
        }
    }
}

/// A menu opened at the pointer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum MenuKind {
    /// Brush settings (Blender's right-click panel in texture paint).
    Brush,
    Shading,
    NewProject,
}

struct Menu {
    kind: MenuKind,
    at: Pos2,
    /// Where it was drawn last frame: a press outside closes it.
    rect: Rect,
}

#[derive(Default)]
pub(super) struct NavState {
    radial: Option<Radial>,
    menu: Option<Menu>,
    /// A click ended a radial control or closed a menu: the views ignore the
    /// buttons until they're all up.
    swallow: bool,
    /// The view under the pointer, and the one being collected this frame.
    hover: Option<ViewKind>,
    hover_next: Option<ViewKind>,
    pub view2d_rect: Option<Rect>,
    /// Depth of the point a pan drag holds on to.
    pan_depth: f32,
    /// This Alt+MMB drag has snapped.
    snapped: bool,
    /// The stroke erases (Ctrl+click).
    pub inverted: bool,
    /// The graph editor's link-cutting stroke, while dragged.
    pub cut: Vec<Pos2>,
    hide_sidebar: bool,
    hide_toolbar: bool,
    /// The layout to go back to after Ctrl+Space.
    restore_layout: Option<Layout>,
    /// The stabilizer's length while Shift+S has it off.
    stabilize: f32,
}

/// Wheel notches this frame, up positive. Trackpads report points.
fn wheel_notches(ui: &egui::Ui) -> f32 {
    ui.input(|i| {
        i.events
            .iter()
            .map(|e| match e {
                egui::Event::MouseWheel { unit, delta, modifiers, .. } if !modifiers.command => match unit {
                    egui::MouseWheelUnit::Point => delta.y / 40.0,
                    _ => delta.y,
                },
                _ => 0.0,
            })
            .sum()
    })
}

impl PainterApp {
    fn controls(&self) -> Controls {
        self.prefs.controls
    }

    pub(super) fn sidebar_hidden(&self) -> bool {
        self.controls().blender() && self.nav.hide_sidebar
    }

    pub(super) fn toolbar_hidden(&self) -> bool {
        self.controls().blender() && self.nav.hide_toolbar
    }

    /// A radial control or menu has the mouse: the views neither paint nor navigate.
    pub(super) fn views_blocked(&self) -> bool {
        self.nav.radial.is_some() || self.nav.swallow
    }

    pub(super) fn note_hovered_view(&mut self, kind: ViewKind, over: bool) {
        if over {
            self.nav.hover_next = Some(kind);
        }
    }

    pub(super) fn controls_end_frame(&mut self, ctx: &egui::Context) {
        self.nav.hover = self.nav.hover_next.take();
        if self.nav.swallow && !ctx.input(|i| i.pointer.any_down()) {
            self.nav.swallow = false;
        }
    }

    /// A stroke erases: the eraser, or Ctrl+click with Blender controls.
    pub(super) fn erasing(&self) -> bool {
        self.tool == Tool::Eraser || (self.tool == Tool::Paint && self.nav.inverted)
    }

    /// The mouse navigation of one view, apart from painting.
    pub(super) fn view_navigation(&mut self, ui: &egui::Ui, kind: ViewKind, rect: Rect, resp: &egui::Response, pen: bool) {
        let controls = self.controls();
        let stencil = self.stencil_active();
        let (hover, mods, delta, scroll, origin, latest) = ui.input(|i| {
            (i.pointer.hover_pos(), i.modifiers, i.pointer.delta(), i.smooth_scroll_delta.y, i.pointer.press_origin(), i.pointer.latest_pos())
        });
        let ppp = self.ppp;
        let local = |p: Pos2| Vec2::new((p.x - rect.min.x) * ppp, (p.y - rect.min.y) * ppp);
        for button in [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle] {
            // The pen's side button stands in for the middle button.
            let held = resp.dragged_by(button) || (pen && button == PointerButton::Middle);
            if !held {
                continue;
            }
            let does = |nav| drags(controls, kind, nav, button, mods, stencil);
            // With Blender controls, the travel before egui called it a drag counts too,
            // so the point under the cursor stays under it.
            let started = controls.blender() && resp.drag_started_by(button);
            let delta = match (started, origin, latest) {
                (true, Some(a), Some(b)) => b - a,
                _ => delta,
            };
            if started {
                self.nav.snapped = false;
            }
            if does(Nav::Orbit) {
                if controls.blender() {
                    let k = BLENDER_ORBIT * self.prefs.orbit_speed;
                    self.cam.turn(-delta.x * k, delta.y * k);
                } else {
                    let k = 0.008 * self.prefs.orbit_speed;
                    self.cam.yaw -= delta.x * k;
                    self.cam.pitch = (self.cam.pitch + delta.y * k).clamp(-1.55, 1.55);
                }
            }
            if does(Nav::Pan) {
                match kind {
                    ViewKind::V2d => self.cam2d.pan += Vec2::new(delta.x, delta.y) * ppp,
                    ViewKind::V3d if controls.blender() => {
                        if started || pen {
                            self.nav.pan_depth = origin.filter(|_| started).or(latest).map_or(self.cam.dist, |p| self.depth_at(local(p)));
                        }
                        self.cam.pan(Vec2::new(delta.x, delta.y), rect.height(), self.nav.pan_depth);
                    }
                    ViewKind::V3d => {
                        let (right, up) = self.cam.basis();
                        let k = self.cam.dist * 0.0016;
                        self.cam.target += (-right * delta.x + up * delta.y) * k;
                    }
                }
            }
            if does(Nav::Zoom) {
                match (controls, kind) {
                    (Controls::Native, _) => self.dolly((delta.y * 0.01).exp()),
                    // Up is closer, as in Blender.
                    (Controls::Blender, ViewKind::V3d) => self.dolly((delta.y * DRAG_ZOOM * self.prefs.zoom_speed).exp()),
                    (Controls::Blender, ViewKind::V2d) => {
                        if let Some(p) = origin {
                            self.zoom_2d(local(p), (-delta.y * DRAG_ZOOM * self.prefs.zoom_speed).exp());
                        }
                    }
                }
            }
            if does(Nav::Snap) && !self.nav.snapped {
                if let (Some(a), Some(b)) = (origin, latest)
                    && a.distance(b) >= SNAP_DRAG
                {
                    let d = b - a;
                    let toward = if d.x.abs() > d.y.abs() { (d.x.signum() as i8, 0) } else { (0, -d.y.signum() as i8) };
                    self.cam.snap_toward(toward.0, toward.1);
                    self.nav.snapped = true;
                }
            }
            if does(Nav::Environment) {
                self.view.env_rotation += delta.x * 0.01;
            }
            if does(Nav::Brush) {
                self.brush.size = (self.brush.size + delta.x).clamp(2.0, 800.0);
                self.brush.hardness = (self.brush.hardness - delta.y * 0.005).clamp(0.0, 0.99);
            }
        }
        if resp.hovered() {
            if controls.blender() {
                let notches = wheel_notches(ui) * self.prefs.zoom_speed * if self.prefs.invert_zoom { -1.0 } else { 1.0 };
                if notches != 0.0 {
                    match kind {
                        ViewKind::V3d => self.dolly(ZOOM_3D.powf(-notches)),
                        ViewKind::V2d => {
                            if let Some(p) = hover {
                                self.zoom_2d(local(p), ZOOM_2D.powf(notches));
                            }
                        }
                    }
                }
            } else if scroll != 0.0 {
                match kind {
                    ViewKind::V3d => self.dolly((-scroll * self.zoom_rate()).exp()),
                    ViewKind::V2d => {
                        if let Some(p) = hover {
                            self.zoom_2d(local(p), (scroll * self.zoom_rate()).exp());
                        }
                    }
                }
            }
        }
        if kind == ViewKind::V3d {
            let center = (resp.double_clicked() && mods.alt) || (controls.blender() && resp.middle_clicked() && mods.alt);
            if let Some(p) = hover.filter(|_| center) {
                let size = Vec2::new(self.views.view3d.size[0] as f32, self.views.view3d.size[1] as f32);
                let (o, d) = self.cam.ray(local(p), size);
                if let Some(hit) = self.bvh.raycast(o, d) {
                    self.cam.target = hit.pos;
                }
            }
        }
        // Blender's right-click in texture paint: the brush settings at the cursor.
        if controls.blender()
            && self.workspace == Workspace::Paint
            && resp.secondary_clicked()
            && !mods.any()
            && !stencil
            && self.tool != Tool::Path
            && !self.cage_brush_active()
            && !self.skew_brush_active()
            && let Some(at) = latest
        {
            self.open_menu(MenuKind::Brush, at);
        }
    }

    /// Camera distance to the mesh under a pixel of the 3D view, for panning.
    fn depth_at(&self, px: Vec2) -> f32 {
        let size = Vec2::new(self.views.view3d.size[0] as f32, self.views.view3d.size[1] as f32);
        let (o, d) = self.cam.ray(px, size);
        let forward = (self.cam.target - o).normalize();
        self.bvh.raycast(o, d).map_or(self.cam.dist, |hit| (hit.pos - o).dot(forward))
    }

    fn dolly(&mut self, factor: f32) {
        self.cam.dist = (self.cam.dist * factor).clamp(*ZOOM_DIST.start(), *ZOOM_DIST.end());
    }

    /// Zooms the 2D view by `factor` about a pixel of it.
    fn zoom_2d(&mut self, about: Vec2, factor: f32) {
        let size = self.views.view2d.size;
        let center = Vec2::new(size[0] as f32, size[1] as f32) * 0.5;
        let anchor = about - center - self.cam2d.pan;
        self.cam2d.zoom *= factor;
        self.cam2d.pan -= anchor * (factor - 1.0);
    }

    fn open_menu(&mut self, kind: MenuKind, at: Pos2) {
        self.nav.menu = Some(Menu { kind, at, rect: Rect::NOTHING });
    }

    /// Drops an open radial control or menu, for a question that comes over them.
    pub(super) fn close_controls(&mut self) {
        (self.nav.radial, self.nav.menu) = (None, None);
    }

    /// Before the other shortcuts: a radial control takes all input, an open menu takes
    /// the click that closes it. True when the keys are spoken for.
    pub(super) fn controls_modal(&mut self, ctx: &egui::Context) -> bool {
        let (lmb, rmb, any, enter, esc, at, interact) = ctx.input(|i| {
            (
                i.pointer.button_pressed(PointerButton::Primary),
                i.pointer.button_pressed(PointerButton::Secondary),
                i.pointer.any_pressed(),
                i.key_pressed(Key::Enter),
                i.key_pressed(Key::Escape),
                i.pointer.latest_pos(),
                i.pointer.interact_pos(),
            )
        });
        if let Some(r) = &self.nav.radial {
            let value = if rmb || esc { r.original } else { at.map_or(r.original, |p| r.value(p)) };
            match r.prop {
                RadialProp::Size => self.brush.size = value,
                RadialProp::Flow => self.brush.flow = value,
                RadialProp::Angle => self.brush.angle = value,
            }
            if lmb || rmb || enter || esc {
                self.nav.radial = None;
                self.nav.swallow = lmb || rmb;
            }
            return true;
        }
        if let Some(m) = &self.nav.menu {
            let kind = m.kind;
            let again = kind == MenuKind::Shading && ctx.input(|i| i.key_pressed(Key::Z));
            let outside = any && interact.is_some_and(|p| m.rect.is_positive() && !m.rect.contains(p));
            // A color picker opened from the menu reaches past it.
            if esc || again || (outside && !egui::Popup::is_any_open(ctx)) {
                self.nav.menu = None;
                self.nav.swallow = outside;
                return true;
            }
            // The pie's number keys are the menu's, not the tools'.
            return kind != MenuKind::Brush;
        }
        false
    }

    /// The radial control's circle or the open menu, over everything.
    pub(super) fn controls_overlay(&mut self, ctx: &egui::Context) {
        if let Some(r) = &self.nav.radial {
            let screen = ctx.content_rect();
            egui::Area::new(egui::Id::unique("radial control")).order(egui::Order::Foreground).fixed_pos(screen.min).show(ctx, |ui| {
                // Takes the pointer, so nothing under it is clicked.
                ui.allocate_response(screen.size(), egui::Sense::click_and_drag());
                let painter = ui.painter();
                let ring = |radius: f32, alpha: u8| {
                    painter.circle_stroke(r.start, radius + 1.0, Stroke::new(1.0, Color32::from_black_alpha(160)));
                    painter.circle_stroke(r.start, radius, Stroke::new(1.5, Color32::from_white_alpha(alpha)));
                };
                let label = match r.prop {
                    RadialProp::Size => {
                        ring(self.brush.size * 0.5, 230);
                        format!("Size {:.0}", self.brush.size)
                    }
                    RadialProp::Flow => {
                        ring(RADIAL_RING, 90);
                        ring(RADIAL_RING * self.brush.flow, 230);
                        format!("Flow {:.2}", self.brush.flow)
                    }
                    RadialProp::Angle => {
                        ring(RADIAL_RING, 90);
                        let tip = r.start + RADIAL_RING * egui::Vec2::angled(self.brush.angle.to_radians());
                        painter.line_segment([r.start, tip], Stroke::new(1.5, Color32::WHITE));
                        format!("Angle {:.0}°", self.brush.angle)
                    }
                };
                painter.text(r.start, egui::Align2::CENTER_CENTER, label, egui::FontId::proportional(13.0), Color32::WHITE);
            });
            return;
        }
        let Some(m) = &self.nav.menu else { return };
        let (kind, at) = (m.kind, m.at);
        let number = ctx.input(|i| [Key::Num2, Key::Num4, Key::Num6, Key::Num8].into_iter().find(|k| i.key_pressed(*k)));
        let mut close = false;
        let area = egui::Area::new(egui::Id::unique("controls menu")).order(egui::Order::Foreground).fixed_pos(at).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| match kind {
                MenuKind::Brush => {
                    ui.set_width(240.0);
                    super::slider(ui, "Size", &mut self.brush.size, 2.0..=800.0);
                    super::slider(ui, "Flow", &mut self.brush.flow, 0.01..=1.0);
                    super::slider(ui, "Stroke opacity", &mut self.brush.opacity, 0.01..=1.0);
                    super::slider(ui, "Hardness", &mut self.brush.hardness, 0.0..=0.99);
                    super::labeled(ui, "Color", |ui| super::color_edit(ui, &mut self.brush.mat.color));
                }
                MenuKind::Shading => {
                    // The places of Blender's shading pie on the keypad: 4, 6, 2, 8.
                    let entries = [("8  Ray traced", Key::Num8), ("4  Wireframe", Key::Num4), ("6  Solid (baked model)", Key::Num6), ("2  Material", Key::Num2)];
                    for (name, key) in entries {
                        if ui.add(egui::Button::new(name).min_size(vec2(170.0, 0.0))).clicked() || number == Some(key) {
                            if key == Key::Num4 {
                                self.view.show_wire_3d = !self.view.show_wire_3d;
                            } else {
                                self.view.mode = if key == Key::Num6 { ViewMode::BakedModel } else { ViewMode::Material };
                                self.rt.enabled = key == Key::Num8;
                            }
                            close = true;
                        }
                    }
                }
                MenuKind::NewProject => {
                    ui.label(egui::RichText::new("New project").color(theme::TEXT_DIM));
                    for p in Primitive::ALL {
                        if ui.add(egui::Button::new(p.name()).min_size(vec2(170.0, 0.0))).clicked() {
                            self.pending.push(Action::NewProject(p));
                            close = true;
                        }
                    }
                }
            });
        });
        match &mut self.nav.menu {
            Some(m) if !close => m.rect = area.response.rect,
            _ => self.nav.menu = None,
        }
    }

    /// The plain (and, with Blender controls, modified) keys; not while typing.
    pub(super) fn command_keys(&mut self, ctx: &egui::Context) {
        let controls = self.controls();
        let commands: Vec<Command> = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|e| {
                    let egui::Event::Key { key, physical_key, pressed: true, modifiers, .. } = e else { return None };
                    // With Num Lock off the keypad sends Home, arrows and so on.
                    let at = physical_key.unwrap_or(*key);
                    let numpad = controls.blender() && crate::pen::from_numpad(at);
                    command(controls, if numpad { at } else { *key }, *modifiers, numpad)
                })
                .collect()
        });
        for c in commands {
            self.run_command(c, ctx);
        }
    }

    fn run_command(&mut self, command: Command, ctx: &egui::Context) {
        use Command as C;
        let blender = self.controls().blender();
        // The graph editor has its own keys (Blender's: X deletes a node, A selects).
        if blender && self.graphs.editor.hovered && !matches!(command, C::Help | C::Quit | C::Menu(MenuKind::NewProject) | C::Delete) {
            return;
        }
        let view = self.nav.hover.unwrap_or(ViewKind::V3d);
        let pointer = ctx.input(|i| i.pointer.latest_pos());
        match command {
            C::Tool(t) => self.tool = t,
            C::BrushSize(f) => self.brush.size = (self.brush.size * f).clamp(2.0, 800.0),
            C::Radial(prop) => {
                if let (Some(_), Some(start), None) = (self.nav.hover, pointer, &self.stroke) {
                    if prop == RadialProp::Angle && self.brush.tip.is_none() {
                        self.status = "The round brush has no angle; pick a brush tip.".into();
                        return;
                    }
                    let original = match prop {
                        RadialProp::Size => self.brush.size,
                        RadialProp::Flow => self.brush.flow,
                        RadialProp::Angle => self.brush.angle,
                    };
                    self.nav.menu = None;
                    self.nav.radial = Some(Radial { prop, start, original });
                }
            }
            C::Symmetry => self.brush.symmetry = if self.brush.symmetry == 1 { 0 } else { 1 },
            C::Wireframe => self.view.show_wire_3d = !self.view.show_wire_3d,
            C::Stabilizer => {
                if self.brush.stabilize > 0.0 {
                    self.nav.stabilize = std::mem::take(&mut self.brush.stabilize);
                } else {
                    self.brush.stabilize = if self.nav.stabilize > 0.0 { self.nav.stabilize } else { 40.0 };
                }
                self.status = if self.brush.stabilize > 0.0 { "Stabilizer on." } else { "Stabilizer off." }.into();
            }
            C::SampleColor => {
                let rect = match self.nav.hover {
                    Some(ViewKind::V3d) => self.custom_ui.view_rect,
                    Some(ViewKind::V2d) => self.nav.view2d_rect,
                    None => None,
                };
                if let (Some(rect), Some(p)) = (rect, pointer) {
                    let tool = self.tool;
                    self.pick_material(view, Vec2::new((p.x - rect.min.x) * self.ppp, (p.y - rect.min.y) * self.ppp));
                    self.tool = tool;
                }
            }
            C::Reframe => {
                self.cam = OrbitCam { yaw: self.cam.yaw, pitch: self.cam.pitch, fov_y: self.cam.fov_y, ..OrbitCam::default() };
                self.cam2d.zoom = 0.0;
            }
            C::Frame => match view {
                ViewKind::V3d => self.cam = OrbitCam { yaw: self.cam.yaw, pitch: self.cam.pitch, fov_y: self.cam.fov_y, ..OrbitCam::default() },
                ViewKind::V2d => self.cam2d.zoom = 0.0,
            },
            C::MaterialView => self.view.mode = ViewMode::Material,
            C::StepView(by) => self.step_view_mode(by),
            C::Layout(l) => self.layout = l,
            C::Maximize => {
                let full = self.nav.hover.map(|v| if v == ViewKind::V3d { Layout::View3d } else { Layout::View2d });
                match (self.nav.restore_layout.take(), full) {
                    (Some(back), full) if full.is_none_or(|f| f == self.layout) => self.layout = back,
                    (_, Some(full)) if full != self.layout => {
                        self.nav.restore_layout = Some(self.layout);
                        self.layout = full;
                    }
                    _ => {}
                }
            }
            C::Help => self.show_help = !self.show_help,
            C::RayTrace => self.rt.enabled = !self.rt.enabled,
            // What the layer stack highlights: the mask, or else the layer. Only where the
            // stack is on screen; the graph editor deletes its nodes with the same key.
            C::Delete => {
                if self.workspace == Workspace::Paint && self.stroke.is_none()
                    && let Some(layer) = self.engine.layers.get(self.selected)
                {
                    match self.target {
                        crate::undo::StrokeTarget::Mask if layer.mask.is_some() => self.pending.push(Action::RemoveMask),
                        crate::undo::StrokeTarget::BakeFix(_) => {}
                        _ => self.pending.push(Action::Delete),
                    }
                }
            }
            C::Menu(kind) => {
                let at = pointer.unwrap_or_else(|| ctx.content_rect().center());
                self.open_menu(kind, at);
            }
            C::Sidebar => self.nav.hide_sidebar = !self.nav.hide_sidebar,
            C::Toolbar => self.nav.hide_toolbar = !self.nav.hide_toolbar,
            C::Quit => self.pending.push(Action::Exit),
            C::Axis(v) => self.cam.look(v),
            C::Orbit(x, y) => self.cam.turn(x as f32 * ORBIT_STEP, y as f32 * ORBIT_STEP),
            C::Pan(x, y) => {
                let height = self.custom_ui.view_rect.map_or(600.0, |r| r.height());
                // The view moves one way, so the picture moves the other.
                self.cam.pan(Vec2::new(-x as f32, y as f32) * PAN_STEP, height, self.cam.dist);
            }
            C::Opposite => self.cam.yaw = crate::viewport::wrap_angle(self.cam.yaw + std::f32::consts::PI),
            C::Zoom(n) => match view {
                ViewKind::V3d => self.dolly(ZOOM_3D.powi(-(n as i32))),
                ViewKind::V2d => {
                    let size = self.views.view2d.size;
                    self.zoom_2d(Vec2::new(size[0] as f32, size[1] as f32) * 0.5 + self.cam2d.pan, ZOOM_2D.powi(n as i32));
                }
            },
            C::Orthographic => self.status = "There's no orthographic view; the camera is always in perspective.".into(),
        }
    }
}

/// Zoom per wheel notch and per Ctrl+MMB point in the graph editor.
pub(super) fn graph_zoom(ui: &egui::Ui, controls: Controls, drag_y: f32) -> f32 {
    match controls {
        Controls::Native => (ui.input(|i| i.smooth_scroll_delta.y) * 0.0015).exp(),
        Controls::Blender => {
            let keys = ui.input(|i| {
                let pad = |k| i.key_pressed(k) && !i.modifiers.command && crate::pen::from_numpad(k);
                i32::from(pad(Key::Plus)) - i32::from(pad(Key::Minus))
            });
            ZOOM_GRAPH.powf(wheel_notches(ui) + keys as f32) * (-drag_y * DRAG_ZOOM).exp()
        }
    }
}

#[cfg(test)]
impl PainterApp {
    pub(crate) fn test_set_controls(&mut self, name: &str) {
        self.prefs.controls = Controls::ALL.into_iter().find(|c| c.key() == name).expect("a preset");
    }

    /// Yaw, pitch, distance and target.
    pub(crate) fn test_camera(&self) -> (f32, f32, f32, glam::Vec3) {
        (self.cam.yaw, self.cam.pitch, self.cam.dist, self.cam.target)
    }

    pub(crate) fn test_set_camera(&mut self, yaw: f32, pitch: f32, dist: f32) {
        self.cam = OrbitCam { yaw, pitch, dist, target: glam::Vec3::ZERO, fov_y: self.cam.fov_y };
    }

    pub(crate) fn test_cam2d(&self) -> (f32, Vec2) {
        (self.cam2d.zoom, self.cam2d.pan)
    }

    /// Size, flow, angle and hardness.
    pub(crate) fn test_brush(&self) -> [f32; 4] {
        [self.brush.size, self.brush.flow, self.brush.angle, self.brush.hardness]
    }

    pub(crate) fn test_radial_or_menu(&self) -> (bool, bool) {
        (self.nav.radial.is_some(), self.nav.menu.is_some())
    }

    pub(crate) fn test_show_windows(&mut self, help: bool, prefs: bool) {
        self.show_help = help;
        self.prefs_ui.open = prefs;
        self.prefs_ui.page = super::prefs::Page::Viewport;
    }

    pub(crate) fn test_2d_rect(&self) -> Option<Rect> {
        self.nav.view2d_rect
    }

    /// Screen point of a world point in the 3D view.
    pub(crate) fn test_project(&self, p: glam::Vec3) -> Pos2 {
        let r = self.custom_ui.view_rect.expect("the 3D view");
        let v = self.cam.view_proj(r.width() / r.height()).project_point3(p);
        egui::pos2(r.min.x + (v.x + 1.0) * 0.5 * r.width(), r.min.y + (1.0 - v.y) * 0.5 * r.height())
    }

    /// The mesh point under a screen point of the 3D view.
    pub(crate) fn test_hit(&self, at: Pos2) -> Option<glam::Vec3> {
        let r = self.custom_ui.view_rect?;
        let size = Vec2::new(self.views.view3d.size[0] as f32, self.views.view3d.size[1] as f32);
        let px = Vec2::new(at.x - r.min.x, at.y - r.min.y) * self.ppp;
        let (o, d) = self.cam.ray(px, size);
        self.bvh.raycast(o, d).map(|h| h.pos)
    }

    pub(crate) fn test_add_paint_layer(&mut self) {
        let at = self.engine.layers.len();
        self.selected = self.engine.add_paint_layer(at, None, None, &mut self.undo);
        self.target = crate::undo::StrokeTarget::Content;
    }

    pub(crate) fn test_add_graph_layer(&mut self) {
        self.pending.push(Action::AddGraphLayer);
    }

    /// Nodes in the open graph, selected ones, and whether the add menu is open.
    pub(crate) fn test_graph(&self) -> (usize, usize, bool) {
        self.graphs.test_state()
    }

    pub(crate) fn test_sidebar_and_toolbar_hidden(&self) -> (bool, bool) {
        (self.sidebar_hidden(), self.toolbar_hidden())
    }

    pub(crate) fn test_layout(&self) -> u8 {
        match self.layout {
            Layout::Split => 0,
            Layout::View3d => 1,
            Layout::View2d => 2,
        }
    }

    pub(crate) fn test_symmetry_and_wire(&self) -> (u8, bool) {
        (self.brush.symmetry, self.view.show_wire_3d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(controls: Controls, k: Key, mods: Modifiers) -> Option<Command> {
        command(controls, k, mods, false)
    }

    #[test]
    fn the_apps_own_keys_stay() {
        use Command as C;
        let n = Controls::Native;
        assert_eq!(key(n, Key::F, Modifiers::NONE), Some(C::Reframe));
        assert_eq!(key(n, Key::F1, Modifiers::NONE), Some(C::Layout(Layout::Split)));
        assert_eq!(key(n, Key::Num1, Modifiers::NONE), Some(C::Tool(Tool::Paint)));
        assert_eq!(command(n, Key::Num1, Modifiers::NONE, true), Some(C::Tool(Tool::Paint)));
        for k in [Key::F, Key::X, Key::Z] {
            assert_eq!(key(n, k, Modifiers::SHIFT), None);
        }
        assert_eq!(key(n, Key::Home, Modifiers::NONE), None);
    }

    #[test]
    fn blender_keys() {
        use Command as C;
        let b = Controls::Blender;
        assert_eq!(key(b, Key::F, Modifiers::NONE), Some(C::Radial(RadialProp::Size)));
        assert_eq!(key(b, Key::F, Modifiers::SHIFT), Some(C::Radial(RadialProp::Flow)));
        assert_eq!(key(b, Key::F, Modifiers::CTRL), Some(C::Radial(RadialProp::Angle)));
        assert_eq!(key(b, Key::X, Modifiers::SHIFT), Some(C::SampleColor));
        assert_eq!(key(b, Key::F1, Modifiers::NONE), Some(C::Help));
        assert_eq!(command(b, Key::Num1, Modifiers::NONE, true), Some(C::Axis(AxisView::Front)));
        assert_eq!(command(b, Key::Num7, Modifiers::CTRL, true), Some(C::Axis(AxisView::Bottom)));
        assert_eq!(command(b, Key::Num4, Modifiers::NONE, true), Some(C::Orbit(-1, 0)));
        assert_eq!(command(b, Key::Num0, Modifiers::NONE, true), None, "no tool from the keypad");
        assert_eq!(key(b, Key::Num1, Modifiers::NONE), Some(C::Tool(Tool::Paint)), "the top row picks tools");
        // The keys asked for in both presets.
        for c in Controls::ALL {
            assert_eq!(key(c, Key::Delete, Modifiers::NONE), Some(C::Delete));
            assert_eq!(key(c, Key::ArrowUp, Modifiers::NONE), Some(C::StepView(-1)));
            assert_eq!(key(c, Key::ArrowDown, Modifiers::NONE), Some(C::StepView(1)));
        }
    }

    #[test]
    fn the_right_and_middle_buttons_navigate_by_preset() {
        use PointerButton::{Middle, Secondary};
        let (b, n, v) = (Controls::Blender, Controls::Native, ViewKind::V3d);
        let none = Modifiers::NONE;
        assert!(drags(n, v, Nav::Orbit, Secondary, none, false));
        assert!(drags(n, v, Nav::Pan, Middle, none, false));
        assert!(drags(b, v, Nav::Orbit, Middle, none, false));
        assert!(!drags(b, v, Nav::Pan, Middle, none, false));
        assert!(drags(b, v, Nav::Pan, Middle, Modifiers::SHIFT, false));
        assert!(drags(b, v, Nav::Zoom, Middle, Modifiers::CTRL, false));
        for nav in [Nav::Orbit, Nav::Pan, Nav::Zoom, Nav::Environment, Nav::Brush] {
            assert!(!drags(b, v, nav, Secondary, none, false), "{nav:?}");
        }
        assert!(!drags(b, v, Nav::Environment, Secondary, Modifiers::SHIFT, true), "the stencil scales");
    }

    #[test]
    fn radial_controls_follow_the_mouse() {
        let start = egui::pos2(400.0, 300.0);
        let r = |prop, original| Radial { prop, start, original };
        assert_eq!(r(RadialProp::Size, 70.0).value(start), 70.0);
        assert_eq!(r(RadialProp::Size, 70.0).value(start + vec2(30.0, 50.0)), 130.0);
        assert_eq!(r(RadialProp::Size, 70.0).value(start - vec2(300.0, 0.0)), 2.0);
        assert!((r(RadialProp::Flow, 0.5).value(start - vec2(33.0, 0.0)) - 0.7).abs() < 1e-5, "left is stronger");
        assert!((r(RadialProp::Angle, 30.0).value(start) - 30.0).abs() < 1e-3);
        assert!((r(RadialProp::Angle, 0.0).value(start + vec2(-100.0, 100.0)) - 90.0).abs() < 1e-3);
    }
}
