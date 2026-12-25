
// ------------------------------------------------------------------ soft edges of a high poly

// Hard edges and tight detail of a high poly have no vertex curvature to show
// (split normals) or a hairline of it. Near them the curvature map takes the
// bevel's (see `bevel`), which spreads an edge over a physical radius; smooth
// surfaces keep the vertex curvature, which has no triangle facets.

// The bevel's curvature and how much of it the map takes, per texel.
@group(0) @binding(39) var soft_t: texture_2d<f32>;
@group(0) @binding(40) var soft_w: texture_storage_2d<rgba16float, write>;

// Whether the surface within the radius bends enough for the bevel to add
// anything. Most of a model is flat or gently curved at that scale, where the
// vertex curvature serves alone and the bevel is not worth its cost: some
// surface must turn from `n` right where it comes nearest (a split edge, a
// wall, another part), or faster than `BEND` per radius (tight detail).
const BEND: f32 = 0.06;

fn bevel_bends(p: vec3<f32>, n: vec3<f32>, part: u32, r: f32, all_parts: bool) -> bool {
    var stack: array<u32, 64>;
    var sp = 1u;
    stack[0] = 0u;
    loop {
        if (sp == 0u) {
            break;
        }
        sp -= 1u;
        let ni = stack[sp];
        let a = nodes[ni * 2u];
        let b = nodes[ni * 2u + 1u];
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
            let ti = first + i;
            if (!all_parts && bitcast<u32>(tri_pos[ti * 3u].w) != part) {
                continue;
            }
            let tg = bitcast<u32>(tri_pos[ti * 3u + 2u].w);
            if (match_group != 0u && tg != 0u && tg != match_group) {
                continue;
            }
            let v0 = tri_pos[ti * 3u].xyz;
            let v1 = tri_pos[ti * 3u + 1u].xyz;
            let v2 = tri_pos[ti * 3u + 2u].xyz;
            let w = nearest_on_tri(p, v0, v1, v2);
            if (distance(p, v0 * w.x + v1 * w.y + v2 * w.z) >= r) {
                continue;
            }
            let n0 = tri_nrm[ti * 3u].xyz;
            let n1 = tri_nrm[ti * 3u + 1u].xyz;
            let n2 = tri_nrm[ti * 3u + 2u].xyz;
            if (length(n0 * w.x + n1 * w.y + n2 * w.z - n) > BEND
                || length(n0 - n) * r > BEND * max(distance(v0, p), r)
                || length(n1 - n) * r > BEND * max(distance(v1, p), r)
                || length(n2 - n) * r > BEND * max(distance(v2, p), r)) {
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
    // At least a texel and a half, or a small map would lose the edges.
    let r = max(u.h.x, 1.5 * texel_size(c, textureLoad(low_pos, c, 0).xyz));
    match_group = bitcast<u32>(tri_pos[tri * 3u + 2u].w);
    bevel_high = true;
    let all_parts = (u32(u.g.w + 0.5) & 8u) != 0u;
    if (!bevel_bends(sp.xyz, n, u32(geo.w), r, all_parts)) {
        textureStore(soft_w, c, vec4<f32>(0.0));
        return;
    }
    let k = bevel(sp.xyz, n, u32(geo.w), r, all_parts).w;
    // Within reach of a split edge the bevel takes over whole: its kernel is
    // zero at the radius, so it meets the flat surface without a border.
    var hard = min(
        nearest_segment(sp.xyz, i32(u.f.x), geo.w, r, true),
        nearest_segment(sp.xyz, i32(u.f.y), geo.w, r, true),
    );
    hard = 1.0 - smoothstep(0.75 * r, r, hard);
    // Elsewhere only where the bevel bends much faster than the radius and
    // than the vertex curvature says: tight bevels, parts meeting. A gently
    // curved surface stays out, where the bevel would show its triangles.
    let tight = smoothstep(0.03, 0.12, (abs(k - sc.r) - 0.5 * abs(sc.r)) * r);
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
