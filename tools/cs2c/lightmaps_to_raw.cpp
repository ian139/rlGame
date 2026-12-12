// lightmaps_to_raw: convert Valve lightmaps as Source2Viewer-CLI decodes them into the raw files cs2.c's
// map_compiler reads (<v2dir>/lightmaps/<map>/):
//   irradiance.exr            (BC6H decoded, linear HDR RGBA)  -> irradiance_2048.f16        2048^2 RGBA16F
//   direct_light_shadows.png  (BC7 decoded, RGBA8, R = sun)    -> direct_shadows_2048.rgba8  2048^2 RGBA8
// Row 0 stays row 0 (both the PNG/EXR and map_compiler use row 0 = lightmap v 0).
// CS2 ships these at 8192^2 (de_dust2, 2026); cs2.c's format is fixed at CS2_LM_SIZE = 2048, so each output
// texel is the mean of an f x f block (f = src / 2048) over the texels Valve actually wrote (irradiance RGB
// sum > 0), so chart edges are not darkened by the empty atlas background. Blocks with no written texel
// take the plain mean (zero). The shadow mask uses the same per-block coverage.
//
// Build (needs cs2.c's third_party headers):
//   g++ -O2 -fopenmp -std=c++17 -I <cs2.c>/third_party lightmaps_to_raw.cpp <cs2.c>/out/obj/miniz.o -o lightmaps_to_raw
// Usage: lightmaps_to_raw <irradiance.exr> <direct_light_shadows.png> <out_dir>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define TINYEXR_USE_MINIZ 1
#define TINYEXR_IMPLEMENTATION
#include "miniz.h"
#include "tinyexr.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

static const int OUT = 2048;

static uint16_t float_to_half(float f) {  // round-to-nearest-even, same as map_compiler's
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7FFFFFFFu;
    if (x >= 0x7F800000u) return (uint16_t)(sign | 0x7C00u | (x > 0x7F800000u ? 0x200u : 0u));
    if (x >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);
    if (x < 0x38800000u) {
        if (x < 0x33000000u) return (uint16_t)sign;
        const uint32_t e = x >> 23, m = (x & 0x7FFFFFu) | 0x800000u, sh = 126 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half_ulp = 1u << (sh - 1);
        if (rem > half_ulp || (rem == half_ulp && (r & 1u))) ++r;
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((x - 0x38000000u) >> 13);
    const uint32_t rem = x & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t)(sign | r);
}

[[noreturn]] static void die(const char* m, const char* a = "") {
    fprintf(stderr, "lightmaps_to_raw: %s %s\n", m, a);
    exit(1);
}

int main(int argc, char** argv) {
    if (argc != 4) die("usage: lightmaps_to_raw <irradiance.exr> <direct_light_shadows.png> <out_dir>");
    float* irr = nullptr;
    int iw = 0, ih = 0;
    const char* err = nullptr;
    if (LoadEXR(&irr, &iw, &ih, argv[1], &err) != TINYEXR_SUCCESS) die("cannot load", err ? err : argv[1]);
    int sw = 0, sh = 0, sc = 0;
    uint8_t* shd = stbi_load(argv[2], &sw, &sh, &sc, 4);
    if (!shd) die("cannot load", argv[2]);
    if (iw != ih || sw != sh || iw != sw || iw % OUT) die("lightmaps must be square, equal size, multiple of 2048");
    const int f = iw / OUT;
    printf("irradiance %dx%d, shadows %dx%d (%d channels) -> %dx%d, block %dx%d\n", iw, ih, sw, sh, sc, OUT, OUT, f, f);

    std::vector<uint16_t> oi((size_t)OUT * OUT * 4);
    std::vector<uint8_t> os((size_t)OUT * OUT * 4);
    size_t covered = 0, nonfinite = 0;
    double sum_rgb = 0;
    float mx = 0;
#pragma omp parallel for schedule(static) reduction(+ : covered, nonfinite, sum_rgb) reduction(max : mx)
    for (int oy = 0; oy < OUT; ++oy)
        for (int ox = 0; ox < OUT; ++ox) {
            double ai[4] = {0, 0, 0, 0}, as[4] = {0, 0, 0, 0}, bi[4] = {0, 0, 0, 0}, bs[4] = {0, 0, 0, 0};
            int n = 0;
            for (int dy = 0; dy < f; ++dy)
                for (int dx = 0; dx < f; ++dx) {
                    const size_t p = ((size_t)(oy * f + dy) * iw + (size_t)(ox * f + dx)) * 4;
                    float px[4];
                    for (int c = 0; c < 4; ++c) {
                        px[c] = irr[p + c];
                        if (!std::isfinite(px[c])) { px[c] = 0.f; ++nonfinite; }
                    }
                    const bool w = px[0] + px[1] + px[2] > 0.f;
                    for (int c = 0; c < 4; ++c) {
                        bi[c] += px[c];
                        bs[c] += shd[p + c];
                        if (w) { ai[c] += px[c]; as[c] += shd[p + c]; }
                    }
                    n += w;
                }
            const size_t o = ((size_t)oy * OUT + ox) * 4;
            const double inv = n ? 1.0 / n : 1.0 / (f * f);
            const double* si = n ? ai : bi;
            const double* ss = n ? as : bs;
            for (int c = 0; c < 4; ++c) {
                const float v = (float)(si[c] * inv);
                oi[o + c] = float_to_half(c == 3 ? (n ? 1.0f : 0.0f) : std::max(v, 0.0f));
                os[o + c] = (uint8_t)std::lround(std::min(255.0, std::max(0.0, ss[c] * inv)));
                if (c < 3) { sum_rgb += v; mx = std::max(mx, v); }
            }
            covered += n > 0;
        }
    free(irr);
    stbi_image_free(shd);
    const std::string d = argv[3];
    auto put = [&](const std::string& name, const void* p, size_t bytes) {
        FILE* fo = fopen((d + "/" + name).c_str(), "wb");
        if (!fo || fwrite(p, 1, bytes, fo) != bytes) die("cannot write", (d + "/" + name).c_str());
        fclose(fo);
        printf("wrote %s/%s (%zu bytes)\n", d.c_str(), name.c_str(), bytes);
    };
    put("irradiance_2048.f16", oi.data(), oi.size() * 2);
    put("direct_shadows_2048.rgba8", os.data(), os.size());
    printf("%.2f%% of output texels covered by written lightmap texels; mean RGB %.4f, max %.3f; %zu non-finite inputs zeroed\n",
           100.0 * covered / ((double)OUT * OUT), sum_rgb / (3.0 * OUT * OUT), mx, nonfinite);
    return 0;
}
