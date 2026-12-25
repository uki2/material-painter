//! Skew painting for high-poly bakes: a mask per texture set, in UV space,
//! that turns each bake ray from the averaged cage direction (0) toward the
//! flat face normal of its low-poly triangle (1). Averaged directions keep
//! the cage closed over hard edges, but lean across the faces next to them,
//! so bolts and grooves there bake slanted; the mask straightens them where
//! it matters and leaves the edges alone.
//!
//! The mask is data only here: rasterizing the low poly to know where each
//! texel lies, the brush, the Auto estimate and saving. `cs_surface` in
//! `bake.wgsl` and the cage probe apply it.

use crate::cage::projection_dirs;
use crate::mesh::{Mesh, weld_positions};
use crate::viewport::OverlayVertex;
use glam::{IVec3, Vec2, Vec3};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

/// Mask size. Finer than a brush stroke needs at any bake resolution.
pub const SKEW_RES: u32 = 1024;
const RES: usize = SKEW_RES as usize;
const NONE: u32 = u32::MAX;

/// One texture set's mask. Compared, hashed (bake keys) and printed by
/// content digest.
#[derive(Clone)]
pub struct SkewMask {
    data: Vec<u8>,
    digest: u64,
    /// The mesh it was painted on (see [`mesh_key`]): texels mean nothing on another.
    pub mesh: u64,
}

impl SkewMask {
    /// `None` for an empty mask, which is the same as no mask.
    pub fn new(data: Vec<u8>, mesh: u64) -> Option<SkewMask> {
        assert_eq!(data.len(), RES * RES, "skew mask size");
        if data.iter().all(|&v| v == 0) {
            return None;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        data.hash(&mut h);
        Some(SkewMask { digest: h.finish(), data, mesh })
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Bilinear, as the bake shader reads it.
    pub fn sample(&self, uv: Vec2) -> f32 {
        let p = uv * SKEW_RES as f32 - 0.5;
        let (i, f) = (p.floor(), p - p.floor());
        let at = |x: f32, y: f32| {
            let c = |v: f32| (v as i64).clamp(0, RES as i64 - 1) as usize;
            self.data[c(i.y + y) * RES + c(i.x + x)] as f32 / 255.0
        };
        let a = at(0.0, 0.0) + (at(1.0, 0.0) - at(0.0, 0.0)) * f.x;
        let b = at(0.0, 1.0) + (at(1.0, 1.0) - at(0.0, 1.0)) * f.x;
        a + (b - a) * f.y
    }
}

impl PartialEq for SkewMask {
    fn eq(&self, o: &Self) -> bool {
        self.digest == o.digest && self.mesh == o.mesh
    }
}

impl std::fmt::Debug for SkewMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SkewMask({:016x})", self.digest)
    }
}

/// The painted masks by texture set; a set without one isn't skewed.
pub type SkewMasks = BTreeMap<usize, Arc<SkewMask>>;

/// Identifies what a mask was painted on: the surface and its UV layout.
pub fn mesh_key(mesh: &Mesh) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for v in &mesh.vertices {
        [v.pos[0], v.pos[1], v.pos[2], v.uv[0], v.uv[1]].map(f32::to_bits).hash(&mut h);
    }
    mesh.indices.hash(&mut h);
    for s in &mesh.sets {
        (s.tris.start, s.tris.end).hash(&mut h);
    }
    h.finish()
}

/// Drops the masks of any other mesh.
pub fn keep_for(masks: &mut SkewMasks, mesh: &Mesh) {
    if !masks.is_empty() {
        let key = mesh_key(mesh);
        masks.retain(|&set, m| set < mesh.sets.len().max(1) && m.mesh == key);
    }
}

/// The triangles of texture set `set`.
pub fn set_tris(mesh: &Mesh, set: usize) -> Range<u32> {
    mesh.sets.get(set).map_or(0..(mesh.indices.len() / 3) as u32, |s| s.tris.clone())
}

/// The exact (flat) normal of every triangle; zero where it is degenerate.
pub fn face_normals(mesh: &Mesh) -> Vec<Vec3> {
    mesh.indices
        .chunks_exact(3)
        .map(|t| {
            let p = [0, 1, 2].map(|k| Vec3::from_array(mesh.vertices[t[k] as usize].pos));
            (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero()
        })
        .collect()
}

/// The ray direction (outward) with `skew` of the way from the cage's
/// direction to the face normal; the same arithmetic as `cs_surface`.
pub fn skewed(dir: Vec3, face: Vec3, skew: f32) -> Vec3 {
    if skew <= 0.0 || face == Vec3::ZERO {
        return dir;
    }
    let d = dir.normalize_or_zero().lerp(face, skew);
    if d.length_squared() < 1e-12 { dir } else { d.normalize() }
}

/// Where each texel of a set's mask lies on the low poly. Texels just past an
/// island's border carry the border's point, so whatever is computed from the
/// points is already padded for filtering.
pub struct TexelMap {
    pos: Vec<Vec3>,
    tri: Vec<u32>,
    /// World bounds per 32x32 block, so a brush only looks at blocks it touches.
    blocks: Vec<(Vec3, Vec3)>,
}

const BLOCK: usize = 32;
const BLOCKS: usize = RES / BLOCK;
/// Texels the islands are padded by.
const PADDING: usize = 6;

impl TexelMap {
    pub fn build(mesh: &Mesh, set: usize) -> TexelMap {
        let mut pos = vec![Vec3::ZERO; RES * RES];
        let mut tri = vec![NONE; RES * RES];
        // Center-inside texels first, then those a triangle only grazes
        // (slivers and tiny islands would otherwise get none).
        for grazing in [false, true] {
            for t in set_tris(mesh, set) {
                let v = [0, 1, 2].map(|k| &mesh.vertices[mesh.indices[t as usize * 3 + k] as usize]);
                let uv = v.map(|v| Vec2::from_array(v.uv) * SKEW_RES as f32 - 0.5);
                let p = v.map(|v| Vec3::from_array(v.pos));
                let area = (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]);
                if area.abs() < 1e-12 {
                    continue;
                }
                let lo = uv[0].min(uv[1]).min(uv[2]).floor().max(Vec2::ZERO);
                let hi = uv[0].max(uv[1]).max(uv[2]).ceil().min(Vec2::splat((RES - 1) as f32));
                for y in lo.y as usize..=hi.y.max(0.0) as usize {
                    for x in lo.x as usize..=hi.x.max(0.0) as usize {
                        let i = y * RES + x;
                        if tri[i] != NONE {
                            continue;
                        }
                        let q = Vec2::new(x as f32, y as f32);
                        let w1 = (q - uv[0]).perp_dot(uv[2] - uv[0]) / area;
                        let w2 = (uv[1] - uv[0]).perp_dot(q - uv[0]) / area;
                        let mut w = Vec3::new(1.0 - w1 - w2, w1, w2);
                        if w.min_element() < -1e-5 {
                            if !grazing {
                                continue;
                            }
                            w = w.max(Vec3::ZERO);
                            w /= w.element_sum().max(1e-9);
                            if (uv[0] * w.x + uv[1] * w.y + uv[2] * w.z).distance(q) > 1.0 {
                                continue;
                            }
                        }
                        pos[i] = p[0] * w.x + p[1] * w.y + p[2] * w.z;
                        tri[i] = t;
                    }
                }
            }
        }
        for _ in 0..PADDING {
            let grown: Vec<(usize, usize)> = (0..RES * RES)
                .into_par_iter()
                .filter(|&i| tri[i] == NONE)
                .filter_map(|i| {
                    let (x, y) = ((i % RES) as i64, (i / RES) as i64);
                    [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().find_map(|(dx, dy)| {
                        let (a, b) = (x + dx, y + dy);
                        let inside = (0..RES as i64).contains(&a) && (0..RES as i64).contains(&b);
                        let j = (b * RES as i64 + a) as usize;
                        (inside && tri[j] != NONE).then_some((i, j))
                    })
                })
                .collect();
            for (i, j) in grown {
                pos[i] = pos[j];
                tri[i] = tri[j];
            }
        }
        let blocks = (0..BLOCKS * BLOCKS)
            .into_par_iter()
            .map(|b| {
                let (bx, by) = (b % BLOCKS * BLOCK, b / BLOCKS * BLOCK);
                let mut bounds = (Vec3::MAX, Vec3::MIN);
                for y in by..by + BLOCK {
                    for x in bx..bx + BLOCK {
                        let i = y * RES + x;
                        if tri[i] != NONE {
                            bounds = (bounds.0.min(pos[i]), bounds.1.max(pos[i]));
                        }
                    }
                }
                bounds
            })
            .collect();
        TexelMap { pos, tri, blocks }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stroke {
    Straighten,
    /// Back toward the averaged direction.
    Back,
    /// Removes the paint quickly.
    Clear,
}

/// One frame of a brush stroke: texels within `radius` of the segment `a`..`b`
/// (world space, so it crosses UV seams) on faces turned toward `toward`.
pub struct Dab {
    pub a: Vec3,
    pub b: Vec3,
    pub radius: f32,
    pub toward: Vec3,
    pub amount: f32,
    pub stroke: Stroke,
}

impl Dab {
    /// Applies the dab to a set's values (0..1, one per texel); false when
    /// nothing moved.
    pub fn apply(&self, map: &TexelMap, faces: &[Vec3], values: &mut [f32]) -> bool {
        let (lo, hi) = (self.a.min(self.b) - self.radius, self.a.max(self.b) + self.radius);
        let near: Vec<bool> = map.blocks.iter().map(|(a, b)| a.cmple(hi).all() && b.cmpge(lo).all()).collect();
        let ab = self.b - self.a;
        values
            .par_chunks_mut(RES)
            .enumerate()
            .map(|(y, row)| {
                let mut changed = false;
                for (bx, block) in row.chunks_mut(BLOCK).enumerate() {
                    if !near[y / BLOCK * BLOCKS + bx] {
                        continue;
                    }
                    for (x, s) in block.iter_mut().enumerate() {
                        let i = y * RES + bx * BLOCK + x;
                        let t = map.tri[i];
                        // Not the far side of a thin part, nor the face round a hard edge.
                        if t == NONE || faces[t as usize].dot(self.toward) < 0.2 {
                            continue;
                        }
                        let p = map.pos[i];
                        let along = ((p - self.a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
                        let dist = p.distance(self.a + ab * along);
                        if dist >= self.radius {
                            continue;
                        }
                        // Smooth falloff to the rim.
                        let r = dist / self.radius;
                        let w = self.amount * (1.0 - r * r * (3.0 - 2.0 * r));
                        let next = match self.stroke {
                            Stroke::Straighten => (*s + w).min(1.0),
                            Stroke::Back => (*s - w).max(0.0),
                            Stroke::Clear => {
                                let n = *s * (1.0 - w.min(1.0));
                                if n < 0.5 / 255.0 { 0.0 } else { n }
                            }
                        };
                        if next != *s {
                            *s = next;
                            changed = true;
                        }
                    }
                }
                changed
            })
            .reduce(|| false, |a, b| a || b)
    }
}

pub fn to_values(mask: Option<&SkewMask>) -> Vec<f32> {
    mask.map_or_else(|| vec![0.0; RES * RES], |m| m.data.iter().map(|&v| v as f32 / 255.0).collect())
}

pub fn from_values(values: &[f32], mesh: u64) -> Option<SkewMask> {
    SkewMask::new(values.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect(), mesh)
}

/// Faces closer than this to each other count as one flat face.
const FLAT_DEG: f32 = 1.0;
/// A neighbor this large next to a face, across a soft edge, makes the face
/// one facet of a curved surface rather than a flat face with a bevel.
const FACET_SHARE: f32 = 0.3;

/// The flat faces of the low poly that Auto straightens, and their borders.
struct FlatFaces {
    /// Per triangle: its flat region.
    region: Vec<u32>,
    /// Per region: the border segments, for the regions to straighten.
    borders: Vec<Option<Borders>>,
}

struct Borders {
    segments: Vec<[Vec3; 2]>,
    /// Segments by grid cell, those within `fade` of the cell.
    cells: HashMap<IVec3, Vec<u32>>,
    cell: f32,
}

impl Borders {
    fn new(segments: Vec<[Vec3; 2]>, fade: f32) -> Borders {
        let cell = fade.max(1.0 / 16.0);
        let mut cells: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (i, [a, b]) in segments.iter().enumerate() {
            let lo = ((a.min(*b) - fade) / cell).floor().as_ivec3();
            let hi = ((a.max(*b) + fade) / cell).floor().as_ivec3();
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        cells.entry(IVec3::new(x, y, z)).or_default().push(i as u32);
                    }
                }
            }
        }
        Borders { segments, cells, cell }
    }

    /// 0 on the border, rising smoothly to 1 at `fade` from it.
    fn weight(&self, p: Vec3, fade: f32) -> f32 {
        let near = self.cells.get(&(p / self.cell).floor().as_ivec3());
        let d = near.into_iter().flatten().fold(fade, |d, &i| {
            let [a, b] = self.segments[i as usize];
            let ab = b - a;
            let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
            d.min(p.distance(a + ab * t))
        });
        let x = (d / fade).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    }
}

impl FlatFaces {
    fn find(mesh: &Mesh, hard_edge_deg: f32, fade: f32) -> FlatFaces {
        let faces = face_normals(mesh);
        let pos: Vec<Vec3> = mesh.vertices.iter().map(|v| Vec3::from_array(v.pos)).collect();
        let weld = weld_positions(&pos);
        let tris = faces.len();
        let area: Vec<f32> = mesh
            .indices
            .chunks_exact(3)
            .map(|t| {
                let p = [0, 1, 2].map(|k| pos[t[k] as usize]);
                (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5
            })
            .collect();
        let key = |a: u32, b: u32| {
            let (a, b) = (weld[a as usize], weld[b as usize]);
            (a.min(b), a.max(b))
        };
        let mut edges: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
        for (t, v) in mesh.indices.chunks_exact(3).enumerate() {
            for k in 0..3 {
                edges.entry(key(v[k], v[(k + 1) % 3])).or_default().push(t as u32);
            }
        }

        // Flat regions, grown from the largest triangles so the seed's normal
        // stands for the region.
        let mut order: Vec<u32> = (0..tris as u32).collect();
        order.sort_by(|&a, &b| area[b as usize].total_cmp(&area[a as usize]));
        let flat = FLAT_DEG.to_radians().cos();
        let mut region = vec![NONE; tris];
        let mut region_area: Vec<f32> = Vec::new();
        for seed in order {
            if region[seed as usize] != NONE {
                continue;
            }
            let r = region_area.len() as u32;
            let n = faces[seed as usize];
            region[seed as usize] = r;
            region_area.push(0.0);
            let mut stack = vec![seed];
            while let Some(t) = stack.pop() {
                region_area[r as usize] += area[t as usize];
                let v = &mesh.indices[t as usize * 3..t as usize * 3 + 3];
                for k in 0..3 {
                    let shared = &edges[&key(v[k], v[(k + 1) % 3])];
                    if shared.len() != 2 {
                        continue;
                    }
                    for &o in shared {
                        if region[o as usize] == NONE && faces[o as usize].dot(n) > flat {
                            region[o as usize] = r;
                            stack.push(o);
                        }
                    }
                }
            }
        }

        // Curved: a soft edge to a neighbor of comparable size.
        let soft = hard_edge_deg.to_radians().cos();
        let mut curved = vec![false; region_area.len()];
        for shared in edges.values() {
            if let &[a, b] = shared.as_slice() {
                let (ra, rb) = (region[a as usize] as usize, region[b as usize] as usize);
                let (na, nb) = (faces[a as usize], faces[b as usize]);
                if ra == rb || na == Vec3::ZERO || nb == Vec3::ZERO || na.dot(nb) < soft {
                    continue;
                }
                curved[ra] |= region_area[rb] >= region_area[ra] * FACET_SHARE;
                curved[rb] |= region_area[ra] >= region_area[rb] * FACET_SHARE;
            }
        }

        // Leaning: the averaged direction turns away from the face somewhere.
        let dirs = projection_dirs(mesh, true);
        let mut leans = vec![false; region_area.len()];
        for (t, v) in mesh.indices.chunks_exact(3).enumerate() {
            let n = faces[t];
            if n != Vec3::ZERO && v.iter().any(|&i| dirs[i as usize].dot(n) < flat) {
                leans[region[t] as usize] = true;
            }
        }

        let mut segments: Vec<Vec<[Vec3; 2]>> = vec![Vec::new(); region_area.len()];
        for (t, v) in mesh.indices.chunks_exact(3).enumerate() {
            let r = region[t] as usize;
            if curved[r] || !leans[r] {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                let shared = &edges[&key(a, b)];
                if shared.len() != 2 || shared.iter().any(|&o| region[o as usize] as usize != r) {
                    segments[r].push([pos[a as usize], pos[b as usize]]);
                }
            }
        }
        let borders = segments
            .into_iter()
            .enumerate()
            .map(|(r, s)| (!curved[r] && leans[r]).then(|| Borders::new(s, fade)))
            .collect();
        FlatFaces { region, borders }
    }
}

/// The Auto estimate: full skew on flat faces whose averaged directions lean,
/// fading to none over `fade` (the front distance) toward their borders, so
/// the cage stays closed along edges. Curved surfaces get none.
pub fn auto_masks(mesh: &Mesh, hard_edge_deg: f32, fade: f32) -> SkewMasks {
    let fade = fade.max(1e-4);
    let flat = FlatFaces::find(mesh, hard_edge_deg, fade);
    let key = mesh_key(mesh);
    (0..mesh.sets.len().max(1))
        .filter_map(|set| {
            let map = TexelMap::build(mesh, set);
            let data: Vec<u8> = (0..RES * RES)
                .into_par_iter()
                .map(|i| {
                    let t = map.tri[i];
                    if t == NONE {
                        return 0;
                    }
                    let borders = &flat.borders[flat.region[t as usize] as usize];
                    borders.as_ref().map_or(0, |b| (b.weight(map.pos[i], fade) * 255.0).round() as u8)
                })
                .collect();
            SkewMask::new(data, key).map(|m| (set, Arc::new(m)))
        })
        .collect()
}

/// The low poly cut into pieces small enough to show the mask as vertex
/// colors over the 3D view.
pub struct TintMesh {
    /// Three per piece: position, UV and texture set.
    corners: Vec<(Vec3, Vec2, u32)>,
}

impl TintMesh {
    pub fn build(mesh: &Mesh, hidden: impl Fn(usize) -> bool) -> TintMesh {
        const PIECES: usize = 250_000;
        let tri_count = mesh.indices.len() / 3;
        let vertex = |t: usize, k: usize| &mesh.vertices[mesh.indices[t * 3 + k] as usize];
        let longest: Vec<f32> = (0..tri_count)
            .map(|t| {
                (0..3).map(|k| Vec3::from_array(vertex(t, k).pos).distance(Vec3::from_array(vertex(t, (k + 1) % 3).pos))).fold(0.0, f32::max)
            })
            .collect();
        let mut spacing = (mesh.bounds_max - mesh.bounds_min).length() / 256.0;
        let cuts = |t: usize, spacing: f32| ((longest[t] / spacing.max(1e-6)).ceil() as usize).clamp(1, 128);
        while spacing < 1.0 && (0..tri_count).map(|t| cuts(t, spacing).pow(2)).sum::<usize>() > PIECES {
            spacing *= 1.3;
        }
        let mut corners = Vec::new();
        for set in (0..mesh.sets.len().max(1)).filter(|&s| !hidden(s)) {
            for t in set_tris(mesh, set) {
                let t = t as usize;
                let k = cuts(t, spacing);
                let p = [0, 1, 2].map(|c| Vec3::from_array(vertex(t, c).pos));
                let uv = [0, 1, 2].map(|c| Vec2::from_array(vertex(t, c).uv));
                let mut at = |i: usize, j: usize| {
                    let (a, b) = (i as f32 / k as f32, j as f32 / k as f32);
                    let pos = p[0] + (p[1] - p[0]) * a + (p[2] - p[0]) * b;
                    corners.push((pos, uv[0] + (uv[1] - uv[0]) * a + (uv[2] - uv[0]) * b, set as u32));
                };
                for i in 0..k {
                    for j in 0..k - i {
                        at(i, j);
                        at(i + 1, j);
                        at(i, j + 1);
                        if i + j + 1 < k {
                            at(i + 1, j);
                            at(i + 1, j + 1);
                            at(i, j + 1);
                        }
                    }
                }
            }
        }
        TintMesh { corners }
    }

    /// Overlay triangles of the painted pieces, more opaque the more skewed.
    pub fn overlay(&self, masks: &SkewMasks) -> Vec<OverlayVertex> {
        self.corners
            .par_chunks_exact(3)
            .flat_map_iter(|piece| {
                let mask = masks.get(&(piece[0].2 as usize));
                let s = [0, 1, 2].map(|k| mask.map_or(0.0, |m| m.sample(piece[k].1)));
                let painted = s.iter().any(|&v| v > 0.004);
                (0..if painted { 3 } else { 0 }).map(move |k| OverlayVertex {
                    pos: piece[k].0.to_array(),
                    color: [40, 170, 255, (s[k] * 150.0).round() as u8],
                })
            })
            .collect()
    }
}

/// The masks as a project's manifest lists them; `blob` stores one's bytes
/// and returns its reference.
pub fn to_json(masks: &SkewMasks, mut blob: impl FnMut(&[u8]) -> Value) -> Value {
    Value::Array(masks.iter().map(|(set, m)| json!({"set": set, "data": blob(&m.data)})).collect())
}

/// Reads [`to_json`]'s list for the mesh with `key`. Projects from before
/// skew painting have none.
pub fn from_json(v: &Value, key: u64, blob: impl Fn(&Value) -> Result<Vec<u8>, String>) -> Result<SkewMasks, String> {
    let mut masks = SkewMasks::new();
    for entry in v.as_array().into_iter().flatten() {
        let data = blob(&entry["data"])?;
        if data.len() != RES * RES {
            return Err("a skew mask has the wrong size".into());
        }
        if let (Some(set), Some(m)) = (entry["set"].as_u64(), SkewMask::new(data, key)) {
            masks.insert(set as usize, Arc::new(m));
        }
    }
    Ok(masks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Primitive;

    #[test]
    fn skew_turns_toward_the_face() {
        let (dir, face) = (Vec3::new(1.0, 1.0, 0.0).normalize(), Vec3::Y);
        assert_eq!(skewed(dir, face, 0.0), dir);
        assert!(skewed(dir, face, 1.0).distance(face) < 1e-6);
        let half = skewed(dir, face, 0.5);
        assert!(half.y > dir.y && half.x > 0.0 && (half.length() - 1.0).abs() < 1e-6);
        // Degenerate faces and opposite directions keep the cage's direction.
        assert_eq!(skewed(dir, Vec3::ZERO, 1.0), dir);
        assert_eq!(skewed(-face, face, 0.5), -face);
    }

    #[test]
    fn masks_compare_by_content() {
        let mut data = vec![0u8; RES * RES];
        assert!(SkewMask::new(data.clone(), 1).is_none(), "empty is no mask");
        data[5] = 200;
        let a = SkewMask::new(data.clone(), 1).unwrap();
        assert_eq!(a, SkewMask::new(data.clone(), 1).unwrap());
        data[6] = 1;
        let b = SkewMask::new(data, 1).unwrap();
        assert_ne!(a, b);
        assert_ne!(format!("{a:?}"), format!("{b:?}"), "bake keys print the digest");
        // Sampled at texel centers it returns the texel.
        assert!((a.sample(Vec2::new(5.5, 0.5) / SKEW_RES as f32) - 200.0 / 255.0).abs() < 1e-5);
    }

    /// A box with split vertices, one atlas cell per face.
    fn box_mesh() -> Mesh {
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
        Mesh::from_parts("Box".into(), pos, Some(nrm), uv, idx)
    }

    #[test]
    fn auto_straightens_box_faces_and_fades_at_edges() {
        let mesh = box_mesh();
        let masks = auto_masks(&mesh, 35.0, 0.1);
        let mask = &masks[&0];
        // Face 0 spans u 0.033..0.3, v 0.05..0.45.
        let at = |a: f32, b: f32| mask.sample(Vec2::new((0.5 + a * 0.4) / 3.0, (0.5 + b * 0.4) / 2.0));
        assert!(at(0.0, 0.0) > 0.999, "middle {}", at(0.0, 0.0));
        assert!(at(0.999, 0.0) < 0.02 && at(0.0, -0.999) < 0.02, "edges {} {}", at(0.999, 0.0), at(0.0, -0.999));
        let near = at(0.95, 0.0);
        assert!(near > 0.1 && near < 0.9, "fading {near}");
        // Past the island border the padding holds the border's value.
        assert!(at(1.02, 0.0) < 0.02);
    }

    /// Smooth shading over hard corners (one normal per corner of the box)
    /// changes nothing: Auto judges the faces' geometry, not the normals.
    #[test]
    fn auto_ignores_smooth_shading() {
        let hard = box_mesh();
        let mut smooth = box_mesh();
        for v in &mut smooth.vertices {
            v.normal = Vec3::from_array(v.pos).normalize().to_array();
        }
        let masks = auto_masks(&smooth, 35.0, 0.1);
        assert!(!masks.is_empty());
        assert_eq!(masks[&0].data(), auto_masks(&hard, 35.0, 0.1)[&0].data());
    }

    #[test]
    fn auto_leaves_curved_surfaces_alone() {
        for p in [Primitive::Sphere, Primitive::Torus] {
            let masks = auto_masks(&p.build(), 35.0, 0.05);
            assert!(masks.is_empty(), "{:?}", masks.keys());
        }
    }

    #[test]
    fn brush_crosses_seams_but_not_round_edges() {
        let mesh = box_mesh();
        let (map, faces) = (TexelMap::build(&mesh, 0), face_normals(&mesh));
        let mut values = to_values(None);
        // On the +Z face, next to its edge with +X (mesh is normalized to ±1).
        let at = Vec3::new(0.9, 0.0, 1.0);
        let dab = Dab { a: at, b: at, radius: 0.4, toward: Vec3::Z, amount: 1.0, stroke: Stroke::Straighten };
        assert!(dab.apply(&map, &faces, &mut values));
        let mask = from_values(&values, 0).unwrap();
        let uv = |f: usize, a: f32, b: f32| Vec2::new(((f % 3) as f32 + 0.5 + a * 0.4) / 3.0, ((f / 3) as f32 + 0.5 + b * 0.4) / 2.0);
        assert!(mask.sample(uv(0, 0.9, 0.0)) > 0.9);
        assert_eq!(mask.sample(uv(1, -0.9, 0.0)), 0.0, "the side face, round the edge");
        let clear = Dab { stroke: Stroke::Clear, amount: 50.0, radius: 1.0, ..dab };
        clear.apply(&map, &faces, &mut values);
        assert!(from_values(&values, 0).is_none(), "cleared");
    }

    #[test]
    fn masks_survive_saving_and_old_projects_have_none() {
        let mesh = box_mesh();
        let masks = auto_masks(&mesh, 35.0, 0.1);
        let mut blobs: Vec<Vec<u8>> = Vec::new();
        let v = to_json(&masks, |b| {
            blobs.push(b.to_vec());
            json!(blobs.len() - 1)
        });
        let read = |v: &Value| v.as_u64().and_then(|i| blobs.get(i as usize).cloned()).ok_or_else(|| "missing".to_string());
        let back = from_json(&v, mesh_key(&mesh), read).unwrap();
        assert_eq!(back, masks);
        assert!(from_json(&Value::Null, 0, read).unwrap().is_empty());
        let mut kept = back.clone();
        keep_for(&mut kept, &mesh);
        assert_eq!(kept.len(), 1, "same mesh");
        keep_for(&mut kept, &Primitive::Sphere.build());
        assert!(kept.is_empty(), "another mesh drops them");
    }
}
