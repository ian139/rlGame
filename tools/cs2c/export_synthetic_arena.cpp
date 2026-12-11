// Export cs2.c's zero-VPK synthetic arena as files the batched C API can load.
//
// cs2.c (github.com/Infatoshi/cs2.c, MIT) builds its synthetic arena only in memory inside
// src/tools/bench.cu, while `cs2_wm_create` loads a `.cs2map` file plus the character/weapon model
// pack (`cs2_models.cs2mdl`, next to the map). This tool writes both:
//   - synthetic_arena.cs2map: the bench arena (1024 x 1024 x 256 room, floor + 4 walls, one CT and
//     one T spawn), with its checker textures upsampled to the loader's 512 x 512 layers;
//   - cs2_models.cs2mdl: a stub pack whose every model is one tiny triangle, valid for the loader.
//     Use it with players and the viewmodel not drawn (plumbing and throughput tests only).
// Geometry and materials are adapted from cs2.c src/tools/bench.cu (MIT, (c) the cs2.c authors).
//
// Build (headers only): g++ -O2 -std=c++17 -I<cs2.c>/src export_synthetic_arena.cpp -o export_synthetic_arena
// Run:                  ./export_synthetic_arena <out_dir>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine/types.h"

namespace {

uint64_t align64(uint64_t x) { return (x + 63) & ~uint64_t(63); }

struct Writer {
    std::vector<uint8_t> buf;
    uint64_t put(const void* p, size_t n) {
        uint64_t off = align64(buf.size());
        buf.resize(off);
        const uint8_t* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
        return off;
    }
    bool save(const std::string& path) const {
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) return false;
        bool ok = fwrite(buf.data(), 1, buf.size(), f) == buf.size();
        return fclose(f) == 0 && ok;
    }
};

void push_quad(std::vector<CS2TriGeom>& tris, std::vector<CS2PhysTri>& ptris, std::vector<CS2VisTriAttr>& attrs,
               const float a[3], const float b[3], const float c[3], const float d[3], const float n[3], uint32_t mat) {
    auto add = [&](const float* p0, const float* p1, const float* p2, float u0, float v0, float u1, float v1, float u2, float v2) {
        CS2TriGeom g{};
        CS2PhysTri pt{};
        for (int k = 0; k < 3; ++k) {
            g.v0[k] = p0[k];
            g.e1[k] = p1[k] - p0[k];
            g.e2[k] = p2[k] - p0[k];
            pt.v0[k] = g.v0[k];
            pt.e1[k] = g.e1[k];
            pt.e2[k] = g.e2[k];
            pt.normal[k] = n[k];
        }
        pt.area = 100.f;
        tris.push_back(g);
        ptris.push_back(pt);
        CS2VisTriAttr at{};
        for (int k = 0; k < 3; ++k) at.normal[k] = n[k];
        at.mat_id = mat;
        at.uv0[0] = u0; at.uv0[1] = v0; at.uv1[0] = u1; at.uv1[1] = v1; at.uv2[0] = u2; at.uv2[1] = v2;
        at.color_rgba8 = 0xFFFFFFFFu;
        attrs.push_back(at);
    };
    add(a, b, c, 0.f, 0.f, 4.f, 0.f, 4.f, 4.f);
    add(a, c, d, 0.f, 0.f, 4.f, 4.f, 0.f, 4.f);
}

bool write_map(const std::string& path) {
    const float R = 512.f, H = 256.f;
    std::vector<CS2TriGeom> tris;
    std::vector<CS2PhysTri> ptris;
    std::vector<CS2VisTriAttr> attrs;
    const float q[5][5][3] = {
        {{-R, -R, 0}, {R, -R, 0}, {R, R, 0}, {-R, R, 0}, {0, 0, 1}},
        {{-R, -R, 0}, {R, -R, 0}, {R, -R, H}, {-R, -R, H}, {0, 1, 0}},
        {{R, -R, 0}, {R, R, 0}, {R, R, H}, {R, -R, H}, {-1, 0, 0}},
        {{R, R, 0}, {-R, R, 0}, {-R, R, H}, {R, R, H}, {0, -1, 0}},
        {{-R, R, 0}, {-R, -R, 0}, {-R, -R, H}, {-R, R, H}, {1, 0, 0}},
    };
    for (int i = 0; i < 5; ++i) push_quad(tris, ptris, attrs, q[i][0], q[i][1], q[i][2], q[i][3], q[i][4], i == 0 ? 0u : 1u);
    const uint32_t nt = static_cast<uint32_t>(tris.size());

    CS2BVHNode root{};
    root.bmin[0] = -R; root.bmin[1] = -R; root.bmin[2] = -1.f;
    root.bmax[0] = R; root.bmax[1] = R; root.bmax[2] = H + 1.f;
    root.left_first = -1;  // leaf holding primitives [0, count)
    root.count = static_cast<int32_t>(nt);

    CS2Material mats[2]{};
    const float base[2][3] = {{0.78f, 0.70f, 0.56f}, {0.65f, 0.42f, 0.32f}};
    const float rough[2] = {0.85f, 0.80f};
    for (int m = 0; m < 2; ++m) {
        mats[m].tex_layer = m; mats[m].pbr_layer = -1; mats[m].tex_layer2 = -1;
        for (int k = 0; k < 3; ++k) mats[m].base_color[k] = base[m][k];
        mats[m].base_color[3] = 1.f;
        mats[m].uv_scale[0] = 1.f; mats[m].uv_scale[1] = 1.f;
        mats[m].roughness = rough[m];
    }

    // The bench's 64 x 64 checker (8-texel squares), upsampled 8x to the loader's 512 x 512 layers.
    const int S = CS2_TEX_SIZE;
    std::vector<uint8_t> tex(static_cast<size_t>(2) * S * S * 4);
    for (int t = 0; t < 2; ++t)
        for (int y = 0; y < S; ++y)
            for (int x = 0; x < S; ++x) {
                uint8_t* p = &tex[((static_cast<size_t>(t) * S + y) * S + x) * 4];
                int chk = (((x * 64 / S) >> 3) ^ ((y * 64 / S) >> 3)) & 1;
                p[0] = static_cast<uint8_t>(t == 0 ? (chk ? 205 : 180) : (chk ? 175 : 140));
                p[1] = static_cast<uint8_t>(t == 0 ? (chk ? 185 : 160) : (chk ? 115 : 95));
                p[2] = static_cast<uint8_t>(t == 0 ? (chk ? 145 : 125) : (chk ? 90 : 75));
                p[3] = 255;
            }

    CS2MapHeader h{};
    h.magic = CS2_MAP_MAGIC;
    h.version = CS2_MAP_VERSION;
    snprintf(h.map_name, sizeof(h.map_name), "synthetic_arena");
    h.world_min[0] = -R; h.world_min[1] = -R; h.world_min[2] = 0.f;
    h.world_max[0] = R; h.world_max[1] = R; h.world_max[2] = H;
    h.sun_dir[0] = 0.45f; h.sun_dir[1] = 0.35f; h.sun_dir[2] = 0.82f;
    h.sun_color[0] = 1.0f; h.sun_color[1] = 0.95f; h.sun_color[2] = 0.85f;
    h.sky_top[0] = 0.25f; h.sky_top[1] = 0.48f; h.sky_top[2] = 0.88f;
    h.sky_horizon[0] = 0.62f; h.sky_horizon[1] = 0.76f; h.sky_horizon[2] = 0.92f;
    h.num_ct_spawns = 1; h.num_t_spawns = 1;
    h.ct_spawns[0].pos[0] = -256.f; h.ct_spawns[0].pos[2] = 2.f; h.ct_spawns[0].yaw = 0.f;
    h.t_spawns[0].pos[0] = 256.f; h.t_spawns[0].pos[2] = 2.f; h.t_spawns[0].yaw = 180.f;
    h.num_phys_nodes = 1; h.num_phys_tris = nt;
    h.num_vis_nodes = 1; h.num_vis_tris = nt;
    h.num_materials = 2; h.num_textures = 2;
    h.tex_size = CS2_TEX_SIZE;

    Writer w;
    w.put(&h, sizeof h);
    h.off_phys_nodes = w.put(&root, sizeof root);
    h.off_phys_tris = w.put(ptris.data(), ptris.size() * sizeof(CS2PhysTri));
    h.off_vis_nodes = w.put(&root, sizeof root);
    h.off_vis_tris = w.put(tris.data(), tris.size() * sizeof(CS2TriGeom));
    h.off_vis_attrs = w.put(attrs.data(), attrs.size() * sizeof(CS2VisTriAttr));
    h.off_materials = w.put(mats, sizeof mats);
    h.off_textures = w.put(tex.data(), tex.size());
    const uint64_t end = align64(w.buf.size());
    w.buf.resize(end);
    // Absent sections: count 0 with an offset inside the file.
    h.off_lm_irradiance = h.off_lm_shadows = h.off_nav_areas = h.off_nav_next_hop = h.off_nav_grid = end;
    h.off_pbr_textures = h.off_sky = end;
    memcpy(w.buf.data(), &h, sizeof h);
    return w.save(path);
}

bool write_model_pack(const std::string& path) {
    CS2ModelPackHeader h{};
    h.magic = CS2_MDL_MAGIC;
    h.version = CS2_MDL_VERSION;
    h.num_models = CS2_NUM_MODELS;
    h.total_nodes = 1;
    h.total_tris = 1;
    h.num_materials = 1;
    h.num_textures = 0;
    h.tex_size = CS2_TEX_SIZE;
    for (int i = 0; i < CS2_NUM_MODELS; ++i) {
        CS2ModelDesc& d = h.models[i];
        d.bmin[0] = d.bmin[1] = d.bmin[2] = -1.f;
        d.bmax[0] = d.bmax[1] = d.bmax[2] = 1.f;
        d.node_offset = 0; d.num_nodes = 1; d.tri_offset = 0; d.num_tris = 1;
        d.attach_fwd[0] = 1.f; d.attach_left[1] = 1.f; d.attach_up[2] = 1.f;
    }
    CS2BVHNode node{};
    node.bmin[0] = node.bmin[1] = node.bmin[2] = -1.f;
    node.bmax[0] = node.bmax[1] = node.bmax[2] = 1.f;
    node.left_first = -1;
    node.count = 1;
    CS2TriGeom tri{};
    tri.e1[0] = 1.f; tri.e2[1] = 1.f;
    CS2VisTriAttr attr{};
    attr.normal[2] = 1.f;
    attr.mat_id = 0;
    attr.color_rgba8 = 0xFFFFFFFFu;
    CS2Material mat{};
    mat.tex_layer = -1; mat.pbr_layer = -1; mat.tex_layer2 = -1;
    mat.base_color[0] = mat.base_color[1] = mat.base_color[2] = mat.base_color[3] = 1.f;
    mat.uv_scale[0] = mat.uv_scale[1] = 1.f;

    Writer w;
    w.put(&h, sizeof h);
    h.off_nodes = w.put(&node, sizeof node);
    h.off_tris = w.put(&tri, sizeof tri);
    h.off_attrs = w.put(&attr, sizeof attr);
    h.off_materials = w.put(&mat, sizeof mat);
    const uint64_t end = align64(w.buf.size());
    w.buf.resize(end);
    h.off_textures = h.off_pbr_textures = end;
    memcpy(w.buf.data(), &h, sizeof h);
    return w.save(path);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <out_dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    if (!write_map(dir + "/synthetic_arena.cs2map") || !write_model_pack(dir + "/cs2_models.cs2mdl")) {
        fprintf(stderr, "write failed under %s\n", dir.c_str());
        return 1;
    }
    printf("wrote %s/synthetic_arena.cs2map and %s/cs2_models.cs2mdl\n", dir.c_str(), dir.c_str());
    return 0;
}
