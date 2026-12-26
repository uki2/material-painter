//! What the soft curvature edges of a high poly average. The pass looks at
//! everything within the edge radius of a texel, so on the high poly itself its
//! cost would grow with the mesh's density without end, past the GPU time limit.
//! Triangles small beside the radius are gathered into points instead: a disk
//! then holds a few hundred items however many triangles the mesh has.

use crate::bvh::Bvh;
use glam::Vec3;
use rayon::prelude::*;

/// Triangles with a longest edge under this part of the radius are gathered...
const SMALL: f32 = 1.0 / 6.0;
/// ...into cells this part of the radius wide.
const CELL: f32 = 1.0 / 8.0;

/// The buffers `bake_edges.wgsl` walks (its `soft_nodes` and `soft_items`).
pub(super) struct Source {
    pub nodes: Vec<[f32; 4]>,
    pub items: Vec<[f32; 4]>,
}

/// What small triangles must share to become one point: the groups that see
/// them, their part, the way they face (the two sides of a thin wall or of a
/// sharp edge stay apart) and their cell.
type Key = (u32, u32, u8, [i32; 3]);

/// The source for edges `radius` wide from the baker's triangles (three
/// entries each; `pos.w` of the corners: part, ID, groups).
pub(super) fn source(tri_pos: &[[f32; 4]], tri_nrm: &[[f32; 4]], radius: f32) -> Source {
    let corner = |a: &[[f32; 4]], i: usize| Vec3::new(a[i][0], a[i][1], a[i][2]);
    let (small, mut large): (Vec<_>, Vec<_>) = (0..tri_pos.len() / 3).into_par_iter().partition_map(|t| {
        let v = [0, 1, 2].map(|k| corner(tri_pos, t * 3 + k));
        let longest = (v[1] - v[0]).length().max((v[2] - v[1]).length()).max((v[0] - v[2]).length());
        if longest >= radius * SMALL {
            return rayon::iter::Either::Right(t as u32);
        }
        let n: Vec3 = (0..3).map(|k| corner(tri_nrm, t * 3 + k)).sum();
        let a = n.abs();
        let axis = if a.x >= a.y && a.x >= a.z { 0 } else if a.y >= a.z { 1 } else { 2 };
        let facing = axis as u8 * 2 + u8::from(n[axis] < 0.0);
        let cell = ((v[0] + v[1] + v[2]) / (3.0 * radius * CELL)).floor().as_ivec3().to_array();
        let key: Key = (tri_pos[t * 3 + 2][3].to_bits(), tri_pos[t * 3][3].to_bits(), facing, cell);
        rayon::iter::Either::Left((key, t as u32))
    });
    // Sorted, so the same mesh always sums in the same order.
    let mut small: Vec<(Key, u32)> = small;
    small.par_sort_unstable();
    large.par_sort_unstable();

    let mut items: Vec<[f32; 4]> = Vec::with_capacity(large.len() * 6);
    let mut bounds: Vec<[Vec3; 3]> = Vec::with_capacity(large.len());
    for &t in &large {
        let t = t as usize;
        let v = [0, 1, 2].map(|k| corner(tri_pos, t * 3 + k));
        for (k, w) in [tri_pos[t * 3][3], 0.0, tri_pos[t * 3 + 2][3]].into_iter().enumerate() {
            items.push([v[k].x, v[k].y, v[k].z, w]);
        }
        items.extend_from_slice(&tri_nrm[t * 3..t * 3 + 3]);
        bounds.push(v);
    }
    for run in small.chunk_by(|a, b| a.0 == b.0) {
        let (mut area, mut centre, mut normal) = (0.0f32, Vec3::ZERO, Vec3::ZERO);
        for &(_, t) in run {
            let t = t as usize;
            let v = [0, 1, 2].map(|k| corner(tri_pos, t * 3 + k));
            let a = 0.5 * (v[1] - v[0]).cross(v[2] - v[0]).length();
            area += a;
            centre += (v[0] + v[1] + v[2]) * (a / 3.0);
            normal += (0..3).map(|k| corner(tri_nrm, t * 3 + k)).sum::<Vec3>().normalize_or_zero() * a;
        }
        if area <= 0.0 {
            continue;
        }
        let c = centre / area;
        let n = normal.normalize_or_zero();
        let (groups, part, ..) = run[0].0;
        items.push([c.x, c.y, c.z, f32::from_bits(part)]);
        items.push([area, 0.0, 0.0, 1.0]);
        items.push([0.0, 0.0, 0.0, f32::from_bits(groups)]);
        items.push([n.x, n.y, n.z, 0.0]);
        items.extend_from_slice(&[[0.0; 4]; 2]);
        bounds.push([c; 3]);
    }

    let bvh = Bvh::build(bounds);
    let nodes = bvh
        .nodes
        .iter()
        .flat_map(|n| {
            [[n.min.x, n.min.y, n.min.z, f32::from_bits(n.first)], [n.max.x, n.max.y, n.max.z, f32::from_bits(n.count)]]
        })
        .collect();
    let items = bvh.order.iter().flat_map(|&i| items[i as usize * 6..][..6].iter().copied()).collect::<Vec<_>>();
    Source { nodes, items }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dense_face_becomes_a_few_points() {
        // A unit square of 20000 triangles: 100 x 100 quads.
        let (mut pos, mut nrm) = (Vec::new(), Vec::new());
        for y in 0..100 {
            for x in 0..100 {
                let p = |i: i32, j: i32| [(x + i) as f32 * 0.01, (y + j) as f32 * 0.01, 0.0, 0.0];
                pos.extend([p(0, 0), p(1, 0), p(1, 1), p(0, 0), p(1, 1), p(0, 1)]);
                nrm.extend([[0.0, 0.0, 1.0, 0.0]; 6]);
            }
        }
        let gathered = source(&pos, &nrm, 0.4);
        assert!(gathered.items.len() / 6 <= 500, "cells 0.05 wide: {}", gathered.items.len() / 6);
        let area: f32 = gathered.items.chunks(6).map(|i| i[1][0]).sum();
        assert!((area - 1.0).abs() < 1e-3, "no surface lost: {area}");
        // Triangles large beside the radius stay themselves.
        assert_eq!(source(&pos, &nrm, 0.04).items.len() / 6, 20_000);
    }
}
