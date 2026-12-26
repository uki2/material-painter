//! Which high-poly geometry each low-poly part receives: the groups bake and
//! cage-preview rays are limited to, so parts that sit close together don't
//! print on each other.
//!
//! Parts pair by mesh name first. With automatic separation, the loose pieces
//! of both meshes are also paired by shape and position (inside each name
//! group, or across the whole mesh without names). A wrong separation loses
//! detail, while a missed one only bakes as an unseparated mesh does, so every
//! doubt joins pieces.

use crate::bake::{base_name, components};
use crate::bvh::Bvh;
use crate::mesh::weld_positions;
use glam::Vec3;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// The group of a high-poly triangle every low-poly part sees, and of a
/// low-poly triangle that sees everything.
pub const ALL: u32 = 0;

/// Low-poly groups reach the bake shader through a 16-bit float texture,
/// which counts exactly this far.
const MAX_GROUPS: u32 = 2047;

// Distances in the normalized mesh's units (the model is 2 across).
/// A sample this near a surface facing the same way lies on it.
const CLOSE: f32 = 0.02;
/// What facing away costs a candidate surface, per unit of `1 - cos`: parts
/// that touch are at the same distance, but face each other.
const FACING: f32 = 0.015;
/// A high-poly piece typically this far from the low poly belongs to no part.
const FAR: f32 = 0.08;
/// Samples over all pieces of one mesh, and the fewest and most per piece.
const SAMPLES: f32 = 30_000.0;
const MIN_SAMPLES: usize = 16;
const MAX_SAMPLES: usize = 400;

/// A mesh as the pairing reads it.
pub struct Surface<'a> {
    pub positions: &'a [Vec3],
    pub indices: &'a [u32],
    pub tri_object: &'a [u32],
    pub objects: &'a [String],
}

impl Surface<'_> {
    fn tris(&self) -> usize {
        self.indices.len() / 3
    }

    fn corners(&self, t: usize) -> [Vec3; 3] {
        [0, 1, 2].map(|k| self.positions[self.indices[t * 3 + k] as usize])
    }

    fn named(&self) -> bool {
        !self.objects.is_empty() && self.tri_object.len() == self.tris()
    }
}

pub struct Groups {
    /// Per low-poly triangle: its group ([`ALL`] sees everything).
    pub low: Vec<u32>,
    /// Per high-poly triangle: the first and last group that sees it, in the
    /// low and high half ([`ALL`]: every group). See [`sees`].
    pub high: Vec<u32>,
    /// Name groups matched between low and high poly.
    pub matched_names: usize,
    /// Parts told apart by shape and position (0: none were).
    pub matched_parts: usize,
}

/// Whether rays of low-poly group `low` hit high-poly triangles of group
/// `high`. `visible` in `bake.wgsl` is the same test.
pub fn sees(low: u32, high: u32) -> bool {
    low == ALL || high == ALL || (low >= (high & 0xffff) && low <= (high >> 16))
}

fn span(first: u32, last: u32) -> u32 {
    first | (last << 16)
}

/// Pairs `low` with `high`; `high_bvh` is over all of `high`'s triangles.
pub fn pair(low: &Surface, high: &Surface, high_bvh: &Bvh, by_name: bool, by_parts: bool) -> Groups {
    let (low_name, high_name, matched_names) = names(low, high, by_name);
    let mut out = Groups {
        low: low_name.clone(),
        high: high_name.iter().map(|&g| span(g, g)).collect(),
        matched_names,
        matched_parts: 0,
    };
    if !by_parts || low.tris() == 0 || high.tris() == 0 {
        return out;
    }
    // Pieces pair inside each matched name group; without names, the whole
    // mesh is one. Unmatched names stay as they are.
    let domains: Vec<u32> = if matched_names == 0 {
        vec![0]
    } else {
        let mut d: Vec<u32> = high_name.iter().copied().filter(|&g| g != ALL).collect::<HashSet<_>>().into_iter().collect();
        d.sort_unstable();
        d
    };
    let (low_part, _) = components(low.positions, low.indices);
    let high_part = pieces(high);
    let high_part = &high_part[..];
    let low_bvh = Bvh::build((0..low.tris()).map(|t| low.corners(t)).collect());
    let split: Vec<Option<Split>> = domains
        .iter()
        .map(|&g| {
            let a = Side::new(low, &low_part, &low_name, g, &low_bvh);
            let b = Side::new(high, high_part, &high_name, g, high_bvh);
            separate(&a, &b)
        })
        .collect();
    let total: usize = split.iter().map(|s| s.as_ref().map_or(1, |s| s.groups)).sum();
    if split.iter().all(Option::is_none) || total > MAX_GROUPS as usize {
        return out;
    }
    let mut next = 1;
    for (&g, split) in domains.iter().zip(&split) {
        let count = split.as_ref().map_or(1, |s| s.groups) as u32;
        let (first, last) = (next, next + count - 1);
        next += count;
        let of = |piece_group: &HashMap<u32, u32>, part: u32| piece_group.get(&part).map(|&k| first + k);
        for t in (0..low.tris()).filter(|&t| low_name[t] == g) {
            out.low[t] = split.as_ref().and_then(|s| of(&s.low, low_part[t])).unwrap_or(first);
        }
        for t in (0..high.tris()).filter(|&t| high_name[t] == g) {
            out.high[t] = match split.as_ref().and_then(|s| of(&s.high, high_part[t])) {
                Some(id) => span(id, id),
                // In doubt: every part of its name group, or everyone.
                None if g == ALL => ALL,
                None => span(first, last),
            };
        }
        if let Some(s) = split {
            out.matched_parts += s.groups;
        }
    }
    out
}

/// Name groups per triangle of both meshes (1-based per distinct low-poly
/// base name, [`ALL`] unmatched) and how many names matched.
fn names(low: &Surface, high: &Surface, by_name: bool) -> (Vec<u32>, Vec<u32>, usize) {
    let none = || (vec![ALL; low.tris()], vec![ALL; high.tris()], 0);
    if !by_name || !low.named() || !high.named() {
        return none();
    }
    let mut groups: HashMap<String, u32> = HashMap::new();
    for name in low.objects {
        let n = groups.len() as u32 + 1;
        groups.entry(base_name(name)).or_insert(n);
    }
    let high_by_object: Vec<u32> = high.objects.iter().map(|n| groups.get(&base_name(n)).copied().unwrap_or(ALL)).collect();
    let matched: HashSet<u32> = high_by_object.iter().copied().filter(|&g| g != ALL).collect();
    if matched.is_empty() {
        return none();
    }
    let low_by_object: Vec<u32> =
        low.objects.iter().map(|n| groups[&base_name(n)]).map(|g| if matched.contains(&g) { g } else { ALL }).collect();
    let low_group = low.tri_object.iter().map(|&o| low_by_object[o as usize]).collect();
    let high_group = high.tri_object.iter().map(|&o| high_by_object[o as usize]).collect();
    (low_group, high_group, matched.len())
}

/// The loose piece of each triangle, joined across shared edges only: in a
/// dense high poly, separate pieces that cross or touch come to share a welded
/// point here and there, which must not make them one.
fn pieces(mesh: &Surface) -> Vec<u32> {
    let weld = weld_positions(mesh.positions);
    let mut parent: Vec<u32> = (0..mesh.tris() as u32).collect();
    let mut edges: HashMap<(usize, usize), u32> = HashMap::with_capacity(mesh.indices.len());
    for (t, tri) in mesh.indices.chunks_exact(3).enumerate() {
        for k in 0..3 {
            let (a, b) = (weld[tri[k] as usize], weld[tri[(k + 1) % 3] as usize]);
            if a != b {
                let other = *edges.entry((a.min(b), a.max(b))).or_insert(t as u32);
                join(&mut parent, t as u32, other);
            }
        }
    }
    let mut ids: HashMap<u32, u32> = HashMap::new();
    (0..mesh.tris() as u32)
        .map(|t| {
            let next = ids.len() as u32;
            *ids.entry(root(&parent, t)).or_insert(next)
        })
        .collect()
}

/// The loose pieces of one mesh inside one name group.
struct Side<'a> {
    mesh: &'a Surface<'a>,
    name: &'a [u32],
    group: u32,
    bvh: &'a Bvh,
    /// (mesh part, its triangles), in order of first appearance.
    pieces: Vec<(u32, Vec<u32>)>,
    /// Per mesh triangle of this group: its index in `pieces`.
    piece_of: Vec<u32>,
    area: f32,
}

impl<'a> Side<'a> {
    fn new(mesh: &'a Surface<'a>, part: &'a [u32], name: &'a [u32], group: u32, bvh: &'a Bvh) -> Self {
        let mut pieces: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut piece_of = vec![u32::MAX; mesh.tris()];
        let mut index: HashMap<u32, u32> = HashMap::new();
        let mut area = 0.0;
        for t in (0..mesh.tris()).filter(|&t| name[t] == group) {
            let k = *index.entry(part[t]).or_insert_with(|| {
                pieces.push((part[t], Vec::new()));
                pieces.len() as u32 - 1
            });
            pieces[k as usize].1.push(t as u32);
            piece_of[t] = k;
            area += double_area(mesh.corners(t));
        }
        Side { mesh, name, group, bvh, pieces, piece_of, area }
    }

    fn normal(&self, t: u32) -> Vec3 {
        let [a, b, c] = self.mesh.corners(t as usize);
        (b - a).cross(c - a).normalize_or_zero()
    }

    /// Points spread evenly by area over piece `k`, with their face normals.
    fn samples(&self, k: usize) -> Vec<(Vec3, Vec3)> {
        let tris = &self.pieces[k].1;
        let mut total = 0.0;
        let sums: Vec<f32> = tris
            .iter()
            .map(|&t| {
                total += double_area(self.mesh.corners(t as usize));
                total
            })
            .collect();
        let n = ((SAMPLES * total / self.area.max(1e-12)) as usize).clamp(MIN_SAMPLES, MAX_SAMPLES);
        (0..n)
            .map(|i| {
                let at = (i as f32 + 0.5) / n as f32 * total;
                let t = tris[sums.partition_point(|&s| s < at).min(tris.len() - 1)];
                // A low-discrepancy (R2) point of the triangle.
                let u = (0.5 + i as f64 * 0.754_877_666_2).fract() as f32;
                let v = (0.5 + i as f64 * 0.569_840_290_9).fract() as f32;
                let r = u.sqrt();
                let [a, b, c] = self.mesh.corners(t as usize);
                (a * (1.0 - r) + b * (r * (1.0 - v)) + c * (r * v), self.normal(t))
            })
            .collect()
    }

    /// The surface of this group that `p` (facing `n`) most likely lies on,
    /// as (distance, cosine between the normals, triangle). `keep` limits the
    /// triangles by piece and facing; `flipped` marks inside-out pieces.
    fn nearest(&self, p: Vec3, n: Vec3, max: f32, flipped: &[bool], keep: impl Fn(u32, f32) -> bool) -> Option<(f32, f32, u32)> {
        let facing = |t: u32| {
            let cos = self.normal(t).dot(n);
            if flipped.get(self.piece_of[t as usize] as usize).is_some_and(|&f| f) { -cos } else { cos }
        };
        let hit = self.bvh.nearest(p, max, |t, d| {
            if self.name[t as usize] != self.group {
                return None;
            }
            let cos = facing(t);
            keep(self.piece_of[t as usize], cos).then(|| d + FACING * (1.0 - cos))
        })?;
        Some((hit.dist, facing(hit.tri), hit.tri))
    }
}

fn double_area([a, b, c]: [Vec3; 3]) -> f32 {
    (b - a).cross(c - a).length()
}

/// What one high-poly piece was found to be.
struct HighPiece {
    /// The low-poly pieces it covers (to be one group); empty: in doubt.
    covers: Vec<u32>,
    /// Its normals point inwards.
    flipped: bool,
}

fn match_high(low: &Side, high: &Side, k: usize) -> HighPiece {
    let samples = high.samples(k);
    let find = |sign: f32| -> Vec<(f32, f32, u32)> { samples.iter().filter_map(|&(p, n)| low.nearest(p, n * sign, f32::MAX, &[], |_, _| true)).collect() };
    let mut hits = find(1.0);
    // A piece facing against everything around it is inside out.
    let flipped = hits.iter().map(|h| h.1).sum::<f32>() < -0.3 * hits.len() as f32;
    if flipped {
        hits = find(-1.0);
    }
    let doubt = HighPiece { covers: Vec::new(), flipped };
    if hits.is_empty() {
        return doubt;
    }
    let mut distances: Vec<f32> = hits.iter().map(|h| h.0).collect();
    distances.sort_by(f32::total_cmp);
    if distances[distances.len() / 2] > FAR {
        return doubt;
    }
    // Per low piece: samples nearest to it, and those lying on it.
    let mut votes = vec![(0usize, 0usize); low.pieces.len()];
    for &(d, cos, t) in &hits {
        let v = &mut votes[low.piece_of[t as usize] as usize];
        v.0 += 1;
        v.1 += (d <= CLOSE && cos > 0.0) as usize;
    }
    let n = hits.len();
    let first = (0..votes.len()).rev().max_by_key(|&l| votes[l].0).unwrap_or(0);
    let mut covers: Vec<u32> = (0..votes.len()).filter(|&l| votes[l].1 * 5 >= n).map(|l| l as u32).collect();
    if votes[first].0 * 5 >= n * 3 && !covers.contains(&(first as u32)) {
        covers.push(first as u32);
    }
    HighPiece { covers, flipped }
}

/// Pieces to groups, for one name group.
struct Split {
    /// Mesh part to group (0-based), for the low poly and the high poly pieces
    /// that belong to one.
    low: HashMap<u32, u32>,
    high: HashMap<u32, u32>,
    groups: usize,
}

fn root(parent: &[u32], mut x: u32) -> u32 {
    // Joins hang the higher root under the lower, so this walks downwards.
    while parent[x as usize] != x {
        x = parent[x as usize];
    }
    x
}

fn join(parent: &mut [u32], a: u32, b: u32) {
    // Halve the paths on the way: a mesh's edges chain millions of joins.
    let mut find = |mut x: u32| {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    };
    let (a, b) = (find(a), find(b));
    parent[a.max(b) as usize] = a.min(b);
}

/// Splits one name group into groups of pieces that belong together; `None`
/// keeps it whole.
fn separate(low: &Side, high: &Side) -> Option<Split> {
    let count = low.pieces.len();
    if count < 2 || high.pieces.is_empty() {
        return None;
    }
    let found: Vec<HighPiece> = (0..high.pieces.len()).into_par_iter().map(|k| match_high(low, high, k)).collect();
    let mut parent: Vec<u32> = (0..count as u32).collect();
    for h in &found {
        for &l in h.covers.iter().skip(1) {
            join(&mut parent, h.covers[0], l);
        }
    }
    let owner: Vec<Option<u32>> = found.iter().map(|h| h.covers.first().copied()).collect();
    let flipped: Vec<bool> = found.iter().map(|h| h.flipped).collect();

    // The other way round: each low piece must keep the high-poly surface
    // that is really its own.
    struct LowPiece {
        /// Groups whose high poly this piece's surface lies on.
        needs: Vec<u32>,
        /// Mostly covered by high poly in doubt, which everyone sees.
        covered: bool,
        /// The high-poly owner nearest to most of it.
        near: Option<u32>,
    }
    let checked: Vec<LowPiece> = (0..count)
        .into_par_iter()
        .map(|l| {
            let group = root(&parent, l as u32);
            let mine = |h: u32| owner[h as usize].is_none_or(|o| root(&parent, o) == group);
            let samples = low.samples(l);
            let mut foreign = vec![0usize; count];
            let mut near = vec![0usize; count];
            let mut doubtful = 0;
            for &(p, n) in &samples {
                let Some((d, cos, t)) = high.nearest(p, n, f32::MAX, &flipped, |_, _| true) else { continue };
                let on = d <= CLOSE && cos > 0.5;
                match owner[high.piece_of[t as usize] as usize] {
                    None => doubtful += on as usize,
                    Some(o) => {
                        let o = root(&parent, o);
                        near[o as usize] += 1;
                        if on && o != group && high.nearest(p, n, CLOSE, &flipped, |h, cos| cos > 0.5 && mine(h)).is_none() {
                            foreign[o as usize] += 1;
                        }
                    }
                }
            }
            let n = samples.len();
            LowPiece {
                needs: (0..count as u32).filter(|&g| foreign[g as usize] * 12 >= n && foreign[g as usize] > 0).collect(),
                covered: doubtful * 2 >= n,
                near: (0..count).rev().max_by_key(|&g| near[g]).filter(|&g| near[g] > 0).map(|g| g as u32),
            }
        })
        .collect();
    for (l, c) in checked.iter().enumerate() {
        for &g in &c.needs {
            join(&mut parent, l as u32, g);
        }
    }
    // A low piece no high-poly piece belongs to shares its neighbor's.
    for (l, c) in checked.iter().enumerate() {
        let group = root(&parent, l as u32);
        if c.covered || owner.iter().flatten().any(|&o| root(&parent, o) == group) {
            continue;
        }
        join(&mut parent, l as u32, c.near?);
    }

    let mut ids: HashMap<u32, u32> = HashMap::new();
    let low_groups: HashMap<u32, u32> = (0..count)
        .map(|l| {
            let next = ids.len() as u32;
            (low.pieces[l].0, *ids.entry(root(&parent, l as u32)).or_insert(next))
        })
        .collect();
    if ids.len() < 2 {
        return None;
    }
    let high_groups =
        owner.iter().enumerate().filter_map(|(h, o)| o.map(|o| (high.pieces[h].0, ids[&root(&parent, o)]))).collect();
    Some(Split { low: low_groups, high: high_groups, groups: ids.len() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Primitive;

    #[derive(Default)]
    struct Soup {
        positions: Vec<Vec3>,
        indices: Vec<u32>,
        tri_object: Vec<u32>,
        objects: Vec<String>,
    }

    impl Soup {
        /// A quad, counterclockwise seen from outside, with its own vertices
        /// (split at every edge, like a hard-surface low poly).
        fn quad(&mut self, q: [Vec3; 4]) {
            let first = self.positions.len() as u32;
            self.positions.extend(q);
            self.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
            self.tri_object.extend([self.objects.len() as u32 - 1; 2]);
        }

        fn object(mut self, name: &str) -> Self {
            self.objects.push(name.to_string());
            self
        }

        /// A box from `lo` to `hi`.
        fn block(mut self, lo: [f32; 3], hi: [f32; 3]) -> Self {
            if self.objects.is_empty() {
                self = self.object("mesh");
            }
            let p = |x: usize, y: usize, z: usize| Vec3::new([lo[0], hi[0]][x], [lo[1], hi[1]][y], [lo[2], hi[2]][z]);
            self.quad([p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)]);
            self.quad([p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)]);
            self.quad([p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)]);
            self.quad([p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)]);
            self.quad([p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)]);
            self.quad([p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)]);
            self
        }

        /// A round bar along x (`inner` 0) or a sleeve with that bore.
        fn tube(mut self, inner: f32, outer: f32, half: f32, sides: usize) -> Self {
            if self.objects.is_empty() {
                self = self.object("mesh");
            }
            let at = |k: usize, r: f32, x: f32| {
                let a = (k % sides) as f32 / sides as f32 * std::f32::consts::TAU;
                Vec3::new(x, r * a.cos(), r * a.sin())
            };
            for k in 0..sides {
                let (a, b) = (k, k + 1);
                self.quad([at(a, outer, -half), at(b, outer, -half), at(b, outer, half), at(a, outer, half)]);
                if inner > 0.0 {
                    self.quad([at(a, inner, -half), at(a, inner, half), at(b, inner, half), at(b, inner, -half)]);
                }
                for (x, turn) in [(-half, false), (half, true)] {
                    let mut ring = [at(a, inner, x), at(b, inner, x), at(b, outer, x), at(a, outer, x)];
                    if !turn {
                        ring.reverse();
                    }
                    self.quad([ring[0], ring[3], ring[2], ring[1]]);
                }
            }
            self
        }

        fn surface(&self) -> Surface<'_> {
            Surface { positions: &self.positions, indices: &self.indices, tri_object: &self.tri_object, objects: &self.objects }
        }
    }

    fn run(low: &Soup, high: &Soup, by_name: bool) -> Groups {
        let bvh = Bvh::build((0..high.indices.len() / 3).map(|t| high.surface().corners(t)).collect());
        pair(&low.surface(), &high.surface(), &bvh, by_name, true)
    }

    /// The one group of the triangles from `first` on, `count` of them.
    fn group(groups: &[u32], first: usize, count: usize) -> u32 {
        let g = groups[first];
        assert!(groups[first..first + count].iter().all(|&x| x == g), "{groups:?}");
        g
    }

    /// Triangles of a box.
    const BOX: usize = 12;

    #[test]
    fn touching_parts_keep_their_own_surface() {
        // An arm resting on a cup, sticking out past it.
        let mesh = Soup::default().block([-0.5, -0.5, -0.5], [0.5, 0.0, 0.5]).block([-0.8, 0.0, -0.1], [0.8, 0.05, 0.1]);
        let g = run(&mesh, &mesh, true);
        assert_eq!(g.matched_parts, 2);
        let (cup, arm) = (group(&g.low, 0, BOX), group(&g.low, BOX, BOX));
        assert_ne!(cup, arm);
        assert_eq!(group(&g.high, 0, BOX), span(cup, cup));
        assert_eq!(group(&g.high, BOX, BOX), span(arm, arm));
        assert!(!sees(cup, g.high[BOX]) && !sees(arm, g.high[0]));
    }

    #[test]
    fn a_bolt_belongs_to_its_panel() {
        let low = Soup::default().block([-1.0, -0.1, -0.5], [0.0, 0.0, 0.5]).block([0.01, -0.1, -0.5], [0.6, 0.2, 0.5]);
        let high = Soup::default()
            .block([-1.0, -0.1, -0.5], [0.0, 0.0, 0.5])
            .block([0.01, -0.1, -0.5], [0.6, 0.2, 0.5])
            .block([-0.1, 0.004, -0.05], [-0.04, 0.03, 0.05]);
        let g = run(&low, &high, true);
        assert_eq!(g.matched_parts, 2);
        let panel = group(&g.low, 0, BOX);
        assert_eq!(group(&g.high, 2 * BOX, BOX), span(panel, panel));
    }

    #[test]
    fn a_high_piece_over_two_low_pieces_joins_them() {
        let low = Soup::default()
            .block([-0.8, 0.0, 0.0], [-0.005, 0.2, 0.2])
            .block([0.005, 0.0, 0.0], [0.8, 0.2, 0.2])
            .block([-0.8, 0.5, 0.0], [0.8, 0.7, 0.2]);
        let high = Soup::default().block([-0.8, 0.0, 0.0], [0.8, 0.2, 0.2]).block([-0.8, 0.5, 0.0], [0.8, 0.7, 0.2]);
        let g = run(&low, &high, true);
        assert_eq!(g.matched_parts, 2);
        assert_eq!(group(&g.low, 0, BOX), group(&g.low, BOX, BOX));
        assert_ne!(group(&g.low, 0, BOX), group(&g.low, 2 * BOX, BOX));
    }

    #[test]
    fn a_sleeve_and_its_rod_separate() {
        let low = Soup::default().tube(0.0, 0.2, 0.8, 12).tube(0.21, 0.3, 0.3, 12);
        let rod = low.indices.len() / 3 - Soup::default().tube(0.21, 0.3, 0.3, 12).indices.len() / 3;
        let high = Soup::default().tube(0.0, 0.2, 0.8, 48).tube(0.21, 0.3, 0.3, 48);
        let high_rod = Soup::default().tube(0.0, 0.2, 0.8, 48).indices.len() / 3;
        let g = run(&low, &high, true);
        assert_eq!(g.matched_parts, 2);
        let (a, b) = (group(&g.low, 0, rod), group(&g.low, rod, g.low.len() - rod));
        assert_ne!(a, b);
        assert_eq!(group(&g.high, 0, high_rod), span(a, a));
        assert_eq!(group(&g.high, high_rod, g.high.len() - high_rod), span(b, b));
    }

    #[test]
    fn a_floating_piece_is_seen_by_all() {
        let low = Soup::default().block([-1.0, 0.0, 0.0], [-0.5, 0.2, 0.2]).block([0.5, 0.0, 0.0], [1.0, 0.2, 0.2]);
        let high = Soup::default()
            .block([-1.0, 0.0, 0.0], [-0.5, 0.2, 0.2])
            .block([0.5, 0.0, 0.0], [1.0, 0.2, 0.2])
            .block([-0.05, 0.6, 0.0], [0.05, 0.7, 0.1]);
        let g = run(&low, &high, true);
        assert_eq!(g.matched_parts, 2);
        // Every part of its name group, and everyone without names.
        let floating = group(&g.high, 2 * BOX, BOX);
        assert!(g.low.iter().all(|&low| sees(low, floating)));
        assert_eq!(group(&run(&low, &high, false).high, 2 * BOX, BOX), ALL);
    }

    #[test]
    fn a_low_piece_without_high_poly_joins_a_neighbor() {
        let low = Soup::default()
            .block([-1.0, 0.0, 0.0], [-0.5, 0.2, 0.2])
            .block([0.5, 0.0, 0.0], [1.0, 0.2, 0.2])
            .block([0.5, 0.3, 0.0], [1.0, 0.4, 0.2]);
        let high = Soup::default().block([-1.0, 0.0, 0.0], [-0.5, 0.2, 0.2]).block([0.5, 0.0, 0.0], [1.0, 0.2, 0.2]);
        let g = run(&low, &high, true);
        assert_eq!(group(&g.low, 2 * BOX, BOX), group(&g.low, BOX, BOX));
        assert_ne!(group(&g.low, 0, BOX), group(&g.low, BOX, BOX));
    }

    #[test]
    fn pieces_sharing_a_point_stay_apart() {
        let mesh = Soup::default().block([0.0, 0.0, 0.0], [0.5, 0.2, 0.2]).block([0.5, 0.2, 0.2], [1.0, 0.4, 0.4]);
        let pieces = pieces(&mesh.surface());
        assert_ne!(group(&pieces, 0, BOX), group(&pieces, BOX, BOX));
    }

    #[test]
    fn names_still_win() {
        // The geometry says the opposite of the names.
        let low = Soup::default().object("A_low").block([0.0, 0.0, 0.0], [0.2, 0.2, 0.2]).object("B_low").block([0.5, 0.0, 0.0], [0.7, 0.2, 0.2]);
        let high = Soup::default().object("B_high").block([0.0, 0.0, 0.0], [0.2, 0.2, 0.2]).object("A_high").block([0.5, 0.0, 0.0], [0.7, 0.2, 0.2]);
        let g = run(&low, &high, true);
        assert_eq!((g.matched_names, g.matched_parts), (2, 0));
        let (a, b) = (group(&g.low, 0, BOX), group(&g.low, BOX, BOX));
        assert_eq!(group(&g.high, 0, BOX), span(b, b));
        assert_eq!(group(&g.high, BOX, BOX), span(a, a));
        // Without the names, position pairs them.
        let g = run(&low, &high, false);
        assert_eq!((g.matched_names, g.matched_parts), (0, 2));
        assert_eq!(group(&g.high, 0, BOX), span(g.low[0], g.low[0]));
    }

    #[test]
    fn a_primitive_as_its_own_high_poly_pairs_each_part_with_itself() {
        for primitive in Primitive::ALL {
            let mesh = primitive.build();
            let positions: Vec<Vec3> = mesh.vertices.iter().map(|v| Vec3::from_array(v.pos)).collect();
            let surface = Surface { positions: &positions, indices: &mesh.indices, tri_object: &mesh.tri_object, objects: &mesh.objects };
            let (_, parts) = components(&positions, &mesh.indices);
            let bvh = Bvh::from_mesh(&mesh);
            let g = pair(&surface, &surface, &bvh, true, true);
            println!("{}: {parts} loose pieces, {} separated", primitive.name(), g.matched_parts);
            for (t, (&low, &high)) in g.low.iter().zip(&g.high).enumerate() {
                assert_eq!(high, span(low, low), "{} triangle {t}", primitive.name());
            }
        }
    }

    /// Prints the high pieces of a truth file that are hidden from their own
    /// low part (wrong) or seen by more than its group (in doubt).
    fn check_truth(truth: &str, high_path: &str, low_part: &[u32], g: &Groups) {
        let truth: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(truth).expect("truth file")).expect("JSON");
        // The first vertex of each face, in the triangle order of the OBJ.
        let firsts: Vec<u64> = std::fs::read_to_string(high_path)
            .expect("high poly")
            .lines()
            .filter_map(|l| l.strip_prefix("f "))
            .map(|l| l.split(['/', ' ']).next().and_then(|v| v.parse::<u64>().ok()).expect("a face") - 1)
            .collect();
        assert_eq!(firsts.len(), g.high.len(), "the OBJ must hold triangles");
        let low_of = |k: u64| g.low[low_part.iter().position(|&p| p as u64 == k).expect("a low part")];
        let (mut wrong, mut doubt) = (0, 0);
        for (i, piece) in truth["high_pieces"].as_array().expect("high_pieces").iter().enumerate() {
            let range = piece["vertices"][0].as_u64().expect("first")..piece["vertices"][1].as_u64().expect("end");
            let seen: HashSet<u32> = firsts.iter().zip(&g.high).filter(|(v, _)| range.contains(v)).map(|(_, &h)| h).collect();
            let owners: Vec<u32> = piece["low_parts"].as_array().expect("low_parts").iter().map(|k| low_of(k.as_u64().expect("part"))).collect();
            for h in seen {
                let bad = owners.iter().any(|&o| !sees(o, h));
                // Unowned pieces should be seen by all, owned ones by one group.
                let wide = if owners.is_empty() { h != ALL && h & 0xffff == h >> 16 } else { h == ALL || h & 0xffff != h >> 16 };
                if bad || wide {
                    let what = if bad { "WRONG" } else { "in doubt" };
                    println!("  truth piece {i} (groups {owners:?}) seen by {}..{}: {what}", h & 0xffff, h >> 16);
                }
                wrong += bad as usize;
                doubt += wide as usize;
            }
        }
        println!("TRUTH: {wrong} wrong, {doubt} in doubt");
    }

    /// Prints what `MP_PARTS_PAIR="low.obj;high.obj"` pairs, and how long it
    /// takes. `MP_PARTS_TRUTH` may name a JSON saying what each high piece
    /// belongs to: `{"high_pieces": [{"vertices": [first, end], "low_parts":
    /// [..]}]}`, `vertices` counting the OBJ's `v` lines and `low_parts` the
    /// low poly's loose pieces in file order.
    #[test]
    #[ignore]
    fn print_pairing() {
        let Ok(files) = std::env::var("MP_PARTS_PAIR") else { return };
        let (low_path, high_path) = files.split_once(';').expect("MP_PARTS_PAIR=low;high");
        let mesh = crate::mesh::Mesh::load_file(std::path::Path::new(low_path)).expect("low poly");
        let hp = crate::mesh::HighPoly::load(std::path::Path::new(high_path), mesh.center, mesh.scale).expect("high poly");
        let positions: Vec<Vec3> = mesh.vertices.iter().map(|v| Vec3::from_array(v.pos)).collect();
        let low = Surface { positions: &positions, indices: &mesh.indices, tri_object: &mesh.tri_object, objects: &mesh.objects };
        let high = Surface { positions: &hp.positions, indices: &hp.indices, tri_object: &hp.tri_object, objects: &hp.objects };
        let high_part = pieces(&high);
        let high_parts = high_part.iter().max().map_or(0, |m| m + 1);
        let bvh = Bvh::build((0..high.tris()).map(|t| high.corners(t)).collect());
        let start = std::time::Instant::now();
        let g = pair(&low, &high, &bvh, true, true);
        let time = start.elapsed();
        let (low_part, low_parts) = components(&positions, &mesh.indices);
        println!(
            "low {} tris, {low_parts} pieces; high {} tris, {high_parts} pieces; {} names, {} groups, {time:.2?}",
            low.tris(), high.tris(), g.matched_names, g.matched_parts
        );
        if let Ok(truth) = std::env::var("MP_PARTS_TRUTH") {
            check_truth(&truth, high_path, &low_part, &g);
        }
        let low_bvh = Bvh::build((0..low.tris()).map(|t| low.corners(t)).collect());
        let report = |title: &str, s: &Surface, part: &[u32], parts: u32, group: &dyn Fn(usize) -> String, other: &Bvh, other_part: &[u32]| {
            println!("{title}: piece, tris, groups, center, size, distance median/max, nearest pieces");
            for k in 0..parts {
                let tris: Vec<usize> = (0..s.tris()).filter(|&t| part[t] == k).collect();
                let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
                let mut distances = Vec::new();
                let mut near: HashMap<u32, usize> = HashMap::new();
                for &t in &tris {
                    let c = s.corners(t);
                    for p in c {
                        lo = lo.min(p);
                        hi = hi.max(p);
                    }
                    let n = other.nearest((c[0] + c[1] + c[2]) / 3.0, f32::MAX, |_, d| Some(d)).expect("a surface");
                    distances.push(n.dist);
                    *near.entry(other_part[n.tri as usize]).or_default() += 1;
                }
                distances.sort_by(f32::total_cmp);
                let mut near: Vec<(u32, usize)> = near.into_iter().collect();
                near.sort_by_key(|&(p, n)| (usize::MAX - n, p));
                let near: Vec<String> = near.iter().take(4).map(|&(p, n)| format!("{p}:{}%", n * 100 / tris.len())).collect();
                let (c, e) = ((lo + hi) * 0.5, hi - lo);
                println!(
                    "  {k}: {} tris, {}, ({:.2} {:.2} {:.2}), ({:.3} {:.3} {:.3}), {:.4}/{:.4}, {}",
                    tris.len(), group(tris[0]), c.x, c.y, c.z, e.x, e.y, e.z,
                    distances[distances.len() / 2], distances[distances.len() - 1], near.join(" ")
                );
            }
        };
        report("low", &low, &low_part, low_parts, &|t| format!("group {}", g.low[t]), &bvh, &high_part);
        report("high", &high, &high_part, high_parts, &|t| format!("seen by {}..{}", g.high[t] & 0xffff, g.high[t] >> 16), &low_bvh, &low_part);
    }
}
