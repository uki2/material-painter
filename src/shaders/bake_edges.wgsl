
// ------------------------------------------------------------------ soft edges of a high poly

// Hard edges and tight detail of a high poly have no vertex curvature to show
// (split normals) or a hairline of it. Near them the curvature map takes the
// bevel's (see `bevel`), which spreads an edge over a physical radius; smooth
// surfaces keep the vertex curvature, which has no triangle facets.

// The bevel's curvature and how much of it the map takes, per texel.
@group(0) @binding(41) var soft_t: texture_2d<f32>;
@group(0) @binding(42) var soft_w: texture_storage_2d<rgba16float, write>;

// The surface the soft edges average (see `bake/soft.rs`): the high poly with
// its small triangles gathered into points, so that a disk holds a few hundred
// items however dense the mesh. A BVH like `nodes`, and six vec4 an item: a
// triangle's corners (w: part, 0, the groups that see it) and their normals,
// or a point (w: part, 1, groups), its area in the second x and its normal.
@group(0) @binding(43) var<storage, read> soft_nodes: array<vec4<f32>>;
@group(0) @binding(44) var<storage, read> soft_items: array<vec4<f32>>;

// The surface turns from `n` by more than this where there is something for
// the bevel to add.
const BEND: f32 = 0.06;

// Walks the items within `r` of `p`: adds them to the bevel sum, or with
// `probe` only answers whether any of them bends enough to need it. Most of a
// model is flat or gently curved at that scale, where the vertex curvature
// serves alone and the bevel is not worth its cost: some surface must turn
// from `n` right where it comes nearest (a split edge, a wall, another part),
// or faster than `BEND` per radius (tight detail).
fn soft_walk(p: vec3<f32>, n: vec3<f32>, part: u32, r: f32, all_parts: bool, probe: bool) -> bool {
    var stack: array<u32, 64>;
    var sp = 1u;
    stack[0] = 0u;
    loop {
        if (sp == 0u) {
            break;
        }
        sp -= 1u;
        let ni = stack[sp];
        let a = soft_nodes[ni * 2u];
        let b = soft_nodes[ni * 2u + 1u];
        if (length(max(max(a.xyz - p, p - b.xyz), vec3<f32>(0.0))) >= r) {
            continue;
        }
        let first = bitcast<u32>(a.w);
        let count = bitcast<u32>(b.w);
        if (count == 0u) {
            if (sp + 2u <= STACK) {
                stack[sp] = first;
                stack[sp + 1u] = first + 1u;
                sp += 2u;
            }
            continue;
        }
        for (var i = 0u; i < count; i++) {
            let at = (first + i) * 6u;
            let v0 = soft_items[at];
            let v1 = soft_items[at + 1u];
            let v2 = soft_items[at + 2u];
            if (!all_parts && bitcast<u32>(v0.w) != part) {
                continue;
            }
            if (!sees(bitcast<u32>(v2.w))) {
                continue;
            }
            let n0 = soft_items[at + 3u].xyz;
            if (v1.w > 0.5) {
                let x = (v0.xyz - p) / r;
                let dist = length(x);
                if (dist >= 1.0 || dot(n0, n) < -0.7) {
                    continue;
                }
                if (probe) {
                    if (length(n0 - n) > BEND) {
                        return true;
                    }
                    continue;
                }
                let area = v1.x / (r * r);
                let f = 1.0 - dist;
                bevel_sum.n += n0 * (f * f * f * area);
                let slope = 3.0 * f * f / max(dist, 1e-4) * area;
                bevel_sum.dt += n0 * (dot(x, bevel_t) * slope);
                bevel_sum.db += n0 * (dot(x, bevel_b) * slope);
                continue;
            }
            let n1 = soft_items[at + 4u].xyz;
            let n2 = soft_items[at + 5u].xyz;
            if (!probe) {
                bevel_add(p, n, r, v0.xyz, v1.xyz, v2.xyz, n0, n1, n2);
                continue;
            }
            let w = nearest_on_tri(p, v0.xyz, v1.xyz, v2.xyz);
            if (distance(p, v0.xyz * w.x + v1.xyz * w.y + v2.xyz * w.z) >= r) {
                continue;
            }
            if (length(n0 * w.x + n1 * w.y + n2 * w.z - n) > BEND
                || length(n0 - n) * r > BEND * max(distance(v0.xyz, p), r)
                || length(n1 - n) * r > BEND * max(distance(v1.xyz, p), r)
                || length(n2 - n) * r > BEND * max(distance(v2.xyz, p), r)) {
                return true;
            }
        }
    }
    return false;
}

@compute @workgroup_size(8, 8)
fn cs_soft_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy) + vec2<i32>(u.e.xy);
    if (!in_bounds(c)) {
        return;
    }
    let sp = textureLoad(surf_pos, c, 0);
    let geo = textureLoad(surf_geo, c, 0);
    let sc = textureLoad(surf_curv, c, 0);
    if (sp.w < 0.0 || geo.w < 0.0) {
        textureStore(soft_w, c, vec4<f32>(0.0));
        return;
    }
    let tri = u32(sc.a);
    let n = hit_normal(surface_hit(tri, sp.xyz), -geo.xyz);
    // At least a texel and a half, or a small map would lose the edges. Where
    // islands touch, a texel measures the gap between them: uncapped, its disk
    // could hold the whole model and outlast the GPU time limit.
    let r = max(u.h.x, 1.5 * min(texel_size(c, textureLoad(low_pos, c, 0).xyz), u.g.z));
    // The first of the groups that see the surface hit (see `visible`).
    match_group = bitcast<u32>(tri_pos[tri * 3u + 2u].w) & 0xffffu;
    bevel_high = true;
    let all_parts = (u32(u.g.w + 0.5) & 8u) != 0u;
    if (!soft_walk(sp.xyz, n, u32(geo.w), r, all_parts, true)) {
        textureStore(soft_w, c, vec4<f32>(0.0));
        return;
    }
    bevel_begin(n);
    soft_walk(sp.xyz, n, u32(geo.w), r, all_parts, false);
    let k = bevel_end(n, r).w;
    // Within reach of a split edge the bevel takes over whole: its kernel is
    // zero at the radius, so it meets the flat surface without a border.
    var hard = min(
        nearest_segment(sp.xyz, i32(u.f.x), geo.w, r, true),
        nearest_segment(sp.xyz, i32(u.f.y), geo.w, r, true),
    );
    hard = 1.0 - smoothstep(0.75 * r, r, hard);
    // Elsewhere where it bends fast for the radius: tight bevels, parts
    // meeting. A gently curved surface stays out, where the bevel would show
    // its triangles. By the bevel alone: weighed against the vertex curvature,
    // the choice flickers along a rounded rim and breaks it into dashes.
    let tight = smoothstep(0.02, 0.12, abs(k) * r);
    textureStore(soft_w, c, vec4<f32>(k, max(hard, tight), 0.0, 0.0));
}

// `cs_curvature` with the soft edges alongside (`cs_pack` blends them; edge
// distances still come from the vertex curvature alone).
@compute @workgroup_size(8, 8)
fn cs_curvature_soft(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    if (!in_bounds(c)) {
        return;
    }
    if (textureLoad(surf_pos, c, 0).w < 0.0) {
        textureStore(curv_w, c, vec4<f32>(0.0));
        return;
    }
    let soft = textureLoad(soft_t, c, 0);
    textureStore(curv_w, c, vec4<f32>(textureLoad(surf_curv, c, 0).r, soft.r, soft.g, 0.0));
}
