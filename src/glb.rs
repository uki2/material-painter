//! GLB (binary glTF 2.0) export: the model and its textures in one file, one
//! material per texture set.

use crate::export::PbrImages;
use crate::mesh::Mesh;
use glam::Vec3;
use serde_json::{Value, json};
use std::path::Path;

const FLOAT: u32 = 5126;
const UNSIGNED_INT: u32 = 5125;
const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;

/// The binary chunk and the glTF objects that point into it.
#[derive(Default)]
struct Builder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
    images: Vec<Value>,
    textures: Vec<Value>,
}

impl Builder {
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        // Accessors must start on a multiple of their component size.
        self.bin.resize(self.bin.len().next_multiple_of(4), 0);
        let mut view = json!({"buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            view["target"] = json!(t);
        }
        self.bin.extend_from_slice(bytes);
        self.views.push(view);
        self.views.len() - 1
    }

    fn accessor(&mut self, bytes: &[u8], target: u32, component: u32, count: usize, kind: &str) -> usize {
        let view = self.view(bytes, Some(target));
        self.accessors.push(json!({"bufferView": view, "componentType": component, "count": count, "type": kind}));
        self.accessors.len() - 1
    }

    fn texture(&mut self, name: String, png: &[u8]) -> Value {
        let view = self.view(png, None);
        self.images.push(json!({"name": name, "bufferView": view, "mimeType": "image/png"}));
        self.textures.push(json!({"source": self.images.len() - 1, "sampler": 0}));
        json!({"index": self.textures.len() - 1})
    }
}

/// Writes the mesh in its original units and placement; `images` has one entry
/// per texture set, in order.
pub fn write(path: &Path, mesh: &Mesh, images: &[PbrImages]) -> Result<(), String> {
    let bytes = build(mesh, images)?;
    std::fs::write(path, bytes).map_err(|e| format!("Couldn't write {}: {e}", path.display()))
}

fn build(mesh: &Mesh, images: &[PbrImages]) -> Result<Vec<u8>, String> {
    let mut b = Builder::default();
    let n = mesh.vertices.len();
    let positions: Vec<Vec3> = mesh.vertices.iter().map(|v| Vec3::from_array(v.pos) / mesh.scale + mesh.center).collect();
    let (lo, hi) = positions.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let positions: Vec<[f32; 3]> = positions.iter().map(|p| p.to_array()).collect();
    let normals: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| Vec3::from_array(v.normal).normalize_or(Vec3::Y).to_array()).collect();
    // Our bitangent points down the texture; glTF's, like the normal map's green, points up.
    let tangents: Vec<[f32; 4]> = mesh
        .vertices
        .iter()
        .map(|v| {
            let t = Vec3::from_slice(&v.tangent[..3]).normalize_or(Vec3::X);
            [t.x, t.y, t.z, -v.tangent[3]]
        })
        .collect();
    // glTF's UVs are texture-down, as ours. UDIM sets have textures of their own, so
    // their UVs stay in 0..1.
    let uvs: Vec<[f32; 2]> = mesh.vertices.iter().map(|v| v.uv).collect();

    let position = b.accessor(bytemuck::cast_slice(&positions), ARRAY_BUFFER, FLOAT, n, "VEC3");
    b.accessors[position]["min"] = json!(lo.to_array());
    b.accessors[position]["max"] = json!(hi.to_array());
    let normal = b.accessor(bytemuck::cast_slice(&normals), ARRAY_BUFFER, FLOAT, n, "VEC3");
    let tangent = b.accessor(bytemuck::cast_slice(&tangents), ARRAY_BUFFER, FLOAT, n, "VEC4");
    let uv = b.accessor(bytemuck::cast_slice(&uvs), ARRAY_BUFFER, FLOAT, n, "VEC2");

    let (mut primitives, mut materials) = (Vec::new(), Vec::new());
    for (set, maps) in mesh.sets.iter().zip(images) {
        let range = set.index_range();
        let indices = &mesh.indices[range.start as usize..range.end as usize];
        let index = b.accessor(bytemuck::cast_slice(indices), ELEMENT_ARRAY_BUFFER, UNSIGNED_INT, indices.len(), "SCALAR");
        primitives.push(json!({
            "attributes": {"POSITION": position, "NORMAL": normal, "TANGENT": tangent, "TEXCOORD_0": uv},
            "indices": index,
            "material": materials.len(),
        }));

        let base = b.texture(format!("{}_baseColor", set.name), &maps.base_color);
        let orm = b.texture(format!("{}_occlusionRoughnessMetallic", set.name), &maps.orm);
        let mut material = json!({
            "name": set.name,
            "pbrMetallicRoughness": {"baseColorTexture": base, "metallicRoughnessTexture": orm},
            "normalTexture": b.texture(format!("{}_normal", set.name), &maps.normal),
            // The views draw both sides too.
            "doubleSided": true,
        });
        if maps.occlusion {
            material["occlusionTexture"] = orm;
        }
        if let Some(png) = &maps.emissive {
            material["emissiveTexture"] = b.texture(format!("{}_emissive", set.name), png);
            material["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
        }
        if maps.see_through {
            material["alphaMode"] = json!("BLEND");
        }
        materials.push(material);
    }

    b.bin.resize(b.bin.len().next_multiple_of(4), 0);
    let gltf = json!({
        "asset": {"version": "2.0", "generator": "Material Painter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": mesh.name, "mesh": 0}],
        "meshes": [{"name": mesh.name, "primitives": primitives}],
        "materials": materials,
        "textures": b.textures,
        "images": b.images,
        // Linear filtering with mipmaps.
        "samplers": [{"magFilter": 9729, "minFilter": 9987}],
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{"byteLength": b.bin.len()}],
    });
    let mut text = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    text.resize(text.len().next_multiple_of(4), b' ');

    let total = 12 + 8 + text.len() + 8 + b.bin.len();
    let total = u32::try_from(total).map_err(|_| "The file would be over 4 GB, more than GLB can hold. Choose a smaller export size.".to_string())?;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    for (kind, data) in [(b"JSON", &text), (b"BIN\0", &b.bin)] {
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
    }
    Ok(out)
}
