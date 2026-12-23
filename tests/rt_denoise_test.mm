// MetalFX's denoiser of the lit scene (gfx/rt_denoise.h) and the soft
// shadows' cone (gfx/rt_shadow.h: rt_cone_dir). On the CPU: a camera split
// into view and projection (rigid view, view * proj == vp, an off-centre
// projection, an orthographic one refused); the guides' roughness and
// Fresnel. On a GPU that traces rays: the cone's directions stay within the
// cone, spread over it and average to the light's direction (a pixel's over
// frames, and all), none for a cone of 0. Where MetalFX has the denoiser
// (macOS 26, Apple9; else exit 77 after the rest): the scaler made at 1:1
// (its scales logged); the guides' kernel (albedo, decoded normal,
// roughness, specular albedo with the Fresnel of the pixel's view
// direction) and the masks' (reactive where the depth changed, counted; the
// hit distance, the sky's where none) against CPU references; the masks'
// two kernels, a pixel and a tile at a time, bit for bit alike; a static
// scene with noise denoised over frames (its mean kept, its variance down);
// a pattern panning by a known motion followed without a ghost; a reset
// dropping the history.
//
//   rt_denoise_test        (exit 77 without MetalFX's denoiser)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "runtime/gfx/matrix4.h"
#include "runtime/gfx/rt_denoise.h"
#include "runtime/gfx/rt_reflection.h"
#include "runtime/gfx/rt_scene.h"
#include "runtime/gfx/rt_shadow.h"
#include "runtime/gfx/rt_support.h"

namespace {

using namespace recomp::gfx;

int Check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
  return ok ? 0 : 1;
}

struct V3 {
  double x, y, z;
};
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(V3 a, double k) { return {a.x * k, a.y * k, a.z * k}; }
double Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 Cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 Unit(V3 a) { return a * (1.0 / std::sqrt(Dot(a, a))); }

// D3D's left-handed camera at `eye` looking at `at` (z up), its perspective
// (depth 0..1 at near..far), off centre by (cx, cy), as rows.
void Camera(V3 eye, V3 at, double fov_y, double aspect, double n, double f, double cx, double cy, double view[16],
            double proj[16]) {
  const V3 fw = Unit(at - eye), rt = Unit(Cross({0, 0, 1}, fw)), up = Cross(fw, rt);
  const double v[16] = {rt.x, up.x, fw.x, 0, rt.y, up.y, fw.y, 0, rt.z, up.z, fw.z, 0,
                        -Dot(rt, eye), -Dot(up, eye), -Dot(fw, eye), 1};
  const double ys = 1.0 / std::tan(fov_y / 2), xs = ys / aspect;
  double p[16] = {};
  p[0] = xs;
  p[5] = ys;
  p[8] = cx;
  p[9] = cy;
  p[10] = f / (f - n);
  p[11] = 1;
  p[14] = -n * f / (f - n);
  std::memcpy(view, v, sizeof v);
  std::memcpy(proj, p, sizeof p);
}

double MaxDiff(const double* a, const double* b, int n) {
  double m = 0;
  for (int i = 0; i < n; i++) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

int CpuChecks() {
  int fails = 0;
  for (int k = 0; k < 2; k++) {
    double v[16], p[16], vp[16], sv[16], sp[16], back[16];
    Camera({1200.5, -830.25, 35}, {1180, -790, 30}, 0.9, 16.0 / 9.0, 0.25, 3000, k ? 0.1 : 0, k ? -0.05 : 0, v, p);
    Mul4(v, p, vp);
    const bool ok = RtSplitCamera(vp, sv, sp);
    Mul4(sv, sp, back);
    // The view's axes: unit and orthogonal.
    double ortho = 0;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        double d = 0;
        for (int r = 0; r < 3; r++) d += sv[r * 4 + i] * sv[r * 4 + j];
        ortho = std::max(ortho, std::fabs(d - (i == j ? 1.0 : 0.0)));
      }
    char what[160];
    std::snprintf(what, sizeof what,
                  "camera split%s: view %.2g and projection %.2g from the originals, view * proj %.2g from vp, axes "
                  "%.2g from orthonormal",
                  k ? " (off centre)" : "", MaxDiff(sv, v, 16), MaxDiff(sp, p, 16), MaxDiff(back, vp, 16), ortho);
    fails += Check(ok && MaxDiff(sv, v, 16) < 1e-9 && MaxDiff(sp, p, 16) < 1e-9 && MaxDiff(back, vp, 16) < 1e-6 &&
                       ortho < 1e-12,
                   what);
  }
  const double ortho_vp[16] = {0.01, 0, 0, 0, 0, 0.02, 0, 0, 0, 0, 0.001, 0, 0, 0, 0.5, 1};
  double a[16], b[16];
  fails += Check(!RtSplitCamera(ortho_vp, a, b), "camera split: an orthographic camera refused");
  fails += Check(RtDenoiseRoughness(0.0f, 512.0f) == 1.0f &&
                     std::fabs(RtDenoiseRoughness(1.0f, 512.0f) - std::sqrt(2.0f / 514.0f)) < 1e-7f,
                 "roughness: 1 at gloss 0, sqrt(2 / (e + 2)) at gloss 1");
  fails += Check(std::fabs(RtDenoiseSpecular(0.5f, 1.0f, 2.0f, 0.25f, 4.0f) - 0.25f) < 1e-7f &&
                     std::fabs(RtDenoiseSpecular(0.5f, 0.0f, 2.0f, 0.25f, 4.0f) - 1.0f) < 1e-7f &&
                     RtDenoiseSpecular(1.0f, 0.0f, 2.0f, 0.25f, 4.0f) == 1.0f,
                 "specular albedo: the Fresnel's minimum facing, all at grazing, clamped to 1");
  return fails;
}

// ---- the GPU

struct Gpu {
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
};

id<MTLTexture> Texture(const Gpu& g, MTLPixelFormat pf, uint32_t w, uint32_t h, MTLTextureUsage usage) {
  MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  td.storageMode = MTLStorageModePrivate;
  td.usage = usage;
  return [g.dev newTextureWithDescriptor:td];
}

void Upload(const Gpu& g, id<MTLTexture> t, const void* data, size_t bpp) {
  const size_t row = t.width * bpp, size = row * t.height;
  id<MTLBuffer> b = [g.dev newBufferWithBytes:data length:size options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  [bl copyFromBuffer:b
             sourceOffset:0
        sourceBytesPerRow:row
      sourceBytesPerImage:size
               sourceSize:MTLSizeMake(t.width, t.height, 1)
                toTexture:t
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

std::vector<uint8_t> Download(const Gpu& g, id<MTLTexture> t, size_t bpp) {
  const size_t row = t.width * bpp, size = row * t.height;
  id<MTLBuffer> b = [g.dev newBufferWithLength:size options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  [bl copyFromTexture:t
                   sourceSlice:0
                   sourceLevel:0
                  sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(t.width, t.height, 1)
                      toBuffer:b
             destinationOffset:0
        destinationBytesPerRow:row
      destinationBytesPerImage:size];
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  std::vector<uint8_t> out(size);
  std::memcpy(out.data(), b.contents, size);
  return out;
}

std::vector<float> Halves(const std::vector<uint8_t>& d) {
  std::vector<float> out(d.size() / 2);
  for (size_t i = 0; i < out.size(); i++) {
    __fp16 h;
    std::memcpy(&h, d.data() + 2 * i, 2);
    out[i] = float(h);
  }
  return out;
}
std::vector<__fp16> ToHalves(const std::vector<float>& v) {
  std::vector<__fp16> out(v.size());
  for (size_t i = 0; i < v.size(); i++) out[i] = __fp16(v[i]);
  return out;
}

// The cone's directions (rt_cone_dir) for 16 x 16 pixels over 64 frames.
int ConeChecks(const Gpu& g) {
  int fails = 0;
  const std::string msl = std::string(kRtMsl) + kRtShadowMsl + R"(
kernel void cone_test(device float4* out [[buffer(0)]], constant float4& l [[buffer(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
  for (uint f = 0; f < 64u; f++) out[(gid.y * 16u + gid.x) * 64u + f] = float4(rt_cone_dir(l.xyz, l.w, gid, f), 0.0);
}
)";
  NSError* err = nil;
  id<MTLLibrary> lib = [g.dev newLibraryWithSource:@(msl.c_str()) options:nil error:&err];
  id<MTLComputePipelineState> pipe =
      lib ? [g.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cone_test"] error:&err] : nil;
  if (!pipe) {
    std::printf("FAIL the cone's test kernel: %s\n", err.localizedDescription.UTF8String);
    return 1;
  }
  const V3 l = Unit({0.3, -0.5, 0.81});
  for (float cone : {kRtShadowCone, 0.0f}) {
    const float lv[4] = {float(l.x), float(l.y), float(l.z), cone};
    id<MTLBuffer> out = [g.dev newBufferWithLength:16 * 16 * 64 * 16 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setBuffer:out offset:0 atIndex:0];
    [e setBytes:lv length:sizeof lv atIndex:1];
    [e dispatchThreads:MTLSizeMake(16, 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const float* d = static_cast<const float*>(out.contents);
    double widest = 0, worst_pixel_mean = 0, sum[3] = {};
    bool exact = true;
    for (int p = 0; p < 256; p++) {
      double m[3] = {};
      for (int f = 0; f < 64; f++) {
        const float* v = d + (p * 64 + f) * 4;
        const V3 dir = {v[0], v[1], v[2]};
        const V3 c = Cross(dir, l);
        widest = std::max(widest, std::asin(std::min(1.0, std::sqrt(Dot(c, c)))));
        exact = exact && v[0] == lv[0] && v[1] == lv[1] && v[2] == lv[2];
        for (int k = 0; k < 3; k++) m[k] += v[k] / 64.0, sum[k] += v[k] / (64.0 * 256.0);
      }
      const V3 c = Cross(Unit({m[0], m[1], m[2]}), l);
      worst_pixel_mean = std::max(worst_pixel_mean, std::asin(std::min(1.0, std::sqrt(Dot(c, c)))));
    }
    const V3 c = Cross(Unit({sum[0], sum[1], sum[2]}), l);
    const double mean = std::asin(std::min(1.0, std::sqrt(Dot(c, c))));
    char what[200];
    if (cone > 0) {
      std::snprintf(what, sizeof what,
                    "the cone (%.4f rad): directions at most %.5f from the light's, a pixel's mean over 64 frames at "
                    "most %.5f, all pixels' %.6f",
                    cone, widest, worst_pixel_mean, mean);
      fails += Check(widest <= cone * 1.01 + 1e-5 && widest >= cone * 0.8 && worst_pixel_mean < 0.2 * cone &&
                         mean < 0.05 * cone,
                     what);
    } else {
      fails += Check(exact, "a cone of 0: the light's direction itself");
    }
  }
  return fails;
}

// The denoiser's tests at 64 x 64.
constexpr uint32_t kW = 64, kH = 64;

struct Scene {
  double view[16], proj[16], vp[16], inv[16];
};
Scene MakeScene() {
  Scene s;
  Camera({10, 20, 5}, {10, 40, 4}, 1.0, 1.0, 0.5, 1000, 0, 0, s.view, s.proj);
  Mul4(s.view, s.proj, s.vp);
  Invert4(s.vp, s.inv);
  return s;
}

RtDenoiseGuideParams GuideParams(const Scene& s, float jx, float jy) {
  RtDenoiseGuideParams p{};
  for (int i = 0; i < 16; i++) p.inv_view_proj[i] = float(s.inv[i]);
  p.jitter[0] = jx;
  p.jitter[1] = jy;
  p.exponent_scale = 512.0f;
  p.spec_scale = 2.0f;
  p.fresnel_min = 0.25f;
  p.fresnel_power = 4.0f;
  p.spec_channel = 0;
  p.gloss_channel = 1;
  return p;
}

V3 World(const Scene& s, double x, double y, double z) {
  double o[4] = {};
  const double v[4] = {x, y, z, 1};
  for (int k = 0; k < 4; k++)
    for (int i = 0; i < 4; i++) o[k] += v[i] * s.inv[i * 4 + k];
  return {o[0] / o[3], o[1] / o[3], o[2] / o[3]};
}

struct GBuffer {
  id<MTLTexture> albedo, normal, surface, depth;
  std::vector<uint8_t> a, n, su;
};

// A G-buffer: varying albedo, normals, spec (y) and gloss (x) where
// `varied`, else flat (grey, up, half spec, half gloss); depth `z` everywhere.
GBuffer MakeGBuffer(const Gpu& g, bool varied, float z) {
  GBuffer b;
  b.a.resize(kW * kH * 4);
  b.n.resize(kW * kH * 4);
  b.su.resize(kW * kH * 4);
  for (uint32_t y = 0; y < kH; y++)
    for (uint32_t x = 0; x < kW; x++) {
      uint8_t* a = &b.a[(y * kW + x) * 4];
      uint8_t* n = &b.n[(y * kW + x) * 4];
      uint8_t* s = &b.su[(y * kW + x) * 4];
      if (varied) {
        const V3 nv = Unit({std::sin(x * 0.3) * 0.8, std::cos(y * 0.2) * 0.8, 0.4 + 0.5 * ((x + y) % 3)});
        a[0] = uint8_t(x * 4), a[1] = uint8_t(y * 4), a[2] = 200, a[3] = 255;
        n[0] = uint8_t(std::lround((nv.x * 0.5 + 0.5) * 255)), n[1] = uint8_t(std::lround((nv.y * 0.5 + 0.5) * 255)),
        n[2] = uint8_t(std::lround((nv.z * 0.5 + 0.5) * 255)), n[3] = 255;
        s[0] = uint8_t(y * 4), s[1] = uint8_t(x * 4), s[2] = 0, s[3] = 0;
      } else {
        a[0] = a[1] = a[2] = 128, a[3] = 255;
        n[0] = n[1] = 128, n[2] = 255, n[3] = 255;
        s[0] = s[1] = 128, s[2] = s[3] = 0;
      }
    }
  b.albedo = Texture(g, MTLPixelFormatRGBA8Unorm, kW, kH, MTLTextureUsageShaderRead);
  b.normal = Texture(g, MTLPixelFormatRGBA8Unorm, kW, kH, MTLTextureUsageShaderRead);
  b.surface = Texture(g, MTLPixelFormatRGBA8Unorm, kW, kH, MTLTextureUsageShaderRead);
  Upload(g, b.albedo, b.a.data(), 4);
  Upload(g, b.normal, b.n.data(), 4);
  Upload(g, b.surface, b.su.data(), 4);
  b.depth = Texture(g, MTLPixelFormatDepth32Float, kW, kH, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget);
  const std::vector<float> d(kW * kH, z);
  Upload(g, b.depth, d.data(), 4);
  return b;
}

void Run(const Gpu& g, void (^encode)(id<MTLCommandBuffer>)) {
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  encode(cb);
  [cb commit];
  [cb waitUntilCompleted];
}

int GuideChecks(const Gpu& g, RtDenoiser* dn) {
  int fails = 0;
  const Scene sc = MakeScene();
  GBuffer b = MakeGBuffer(g, true, 0.5f);
  const RtDenoiser::Set set = dn->Current();
  const RtDenoiseGuideParams p = GuideParams(sc, 0.25f, -0.125f);
  Run(g, ^(id<MTLCommandBuffer> cb) {
    dn->EncodeGuides(cb, set, b.albedo, b.normal, b.surface, b.depth, p);
  });
  const std::vector<float> al = Halves(Download(g, set.albedo, 8)), nm = Halves(Download(g, set.normal, 8)),
                           ro = Halves(Download(g, set.roughness, 2)), sp = Halves(Download(g, set.specular, 8));
  double ea = 0, en = 0, er = 0, es = 0;
  for (uint32_t y = 0; y < kH; y++)
    for (uint32_t x = 0; x < kW; x++) {
      const size_t i = y * kW + x;
      for (int k = 0; k < 3; k++) ea = std::max(ea, std::fabs(al[i * 4 + k] - b.a[i * 4 + k] / 255.0));
      const V3 n = Unit({b.n[i * 4] / 255.0 * 2 - 1, b.n[i * 4 + 1] / 255.0 * 2 - 1, b.n[i * 4 + 2] / 255.0 * 2 - 1});
      en = std::max({en, std::fabs(nm[i * 4] - n.x), std::fabs(nm[i * 4 + 1] - n.y), std::fabs(nm[i * 4 + 2] - n.z)});
      const float spec = b.su[i * 4] / 255.0f, gloss = b.su[i * 4 + 1] / 255.0f;
      er = std::max(er, double(std::fabs(ro[i] - RtDenoiseRoughness(gloss, 512.0f))));
      const double cx = 2.0 * (x - 0.25) / kW - 1, cy = 1.0 - 2.0 * (y + 0.125) / kH;
      const V3 view = Unit(World(sc, cx, cy, 1) - World(sc, cx, cy, 0));
      const float ref = RtDenoiseSpecular(spec, float(Dot(view, n)), 2.0f, 0.25f, 4.0f);
      for (int k = 0; k < 3; k++) es = std::max(es, std::fabs(sp[i * 4 + k] - double(ref)));
    }
  char what[200];
  std::snprintf(what, sizeof what,
                "guides against the CPU: albedo %.4f, normal %.4f, roughness %.4f, specular albedo %.4f at most off",
                ea, en, er, es);
  fails += Check(ea < 2e-3 && en < 2e-3 && er < 2e-3 && es < 4e-3, what);

  // The masks: the depth moved in a 10 x 10 square; hit distances in the
  // right half, none traced in the left.
  std::vector<float> d(kW * kH, 0.5f);
  for (uint32_t y = 20; y < 30; y++)
    for (uint32_t x = 10; x < 20; x++) d[y * kW + x] = 0.25f;
  id<MTLTexture> moved = Texture(g, MTLPixelFormatDepth32Float, kW, kH, MTLTextureUsageShaderRead);
  Upload(g, moved, d.data(), 4);
  std::vector<float> hd(kW * kH, 0.0f);
  for (uint32_t y = 0; y < kH; y++)
    for (uint32_t x = kW / 2; x < kW; x++) hd[y * kW + x] = 5.0f;
  id<MTLTexture> hit = Texture(g, MTLPixelFormatR16Float, kW, kH, MTLTextureUsageShaderRead);
  const std::vector<__fp16> hh = ToHalves(hd);
  Upload(g, hit, hh.data(), 2);
  id<MTLBuffer> counts = [g.dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  std::memset(counts.contents, 0, 16);
  Run(g, ^(id<MTLCommandBuffer> cb) {
    dn->EncodeMasks(cb, set, moved, hit, counts, 0);
  });
  const std::vector<uint8_t> re = Download(g, set.reactive, 1);
  const std::vector<float> ho = Halves(Download(g, set.hit, 2));
  int wrong = 0, hit_wrong = 0;
  for (uint32_t y = 0; y < kH; y++)
    for (uint32_t x = 0; x < kW; x++) {
      const bool in = x >= 10 && x < 20 && y >= 20 && y < 30;
      wrong += re[y * kW + x] != (in ? 255 : 0);
      const float want = x >= kW / 2 ? 5.0f : kRtReflectionSkyDistance;
      hit_wrong += ho[y * kW + x] != want;
    }
  const uint32_t counted = *static_cast<const uint32_t*>(counts.contents);
  std::snprintf(what, sizeof what,
                "masks: reactive where the depth changed (%d pixels wrong, %u counted of 100), the hit distance or "
                "the sky's (%d wrong)",
                wrong, counted, hit_wrong);
  fails += Check(wrong == 0 && counted == 100 && hit_wrong == 0, what);
  return fails;
}

// A run of frames: colour(k) each frame, motion `mv` (texture coordinates),
// the depth constant, flat guides; the output of the last.
struct Runner {
  const Gpu& g;
  RtDenoiser* dn;
  Scene sc = MakeScene();
  GBuffer b;
  id<MTLTexture> color, out;
  id<MTLBuffer> counts;
  Runner(const Gpu& gpu, RtDenoiser* d) : g(gpu), dn(d) {
    b = MakeGBuffer(g, false, 0.5f);
    color = Texture(g, MTLPixelFormatRGBA16Float, kW, kH, dn->ColorUsage() | MTLTextureUsageShaderRead);
    out = dn->NewOutput(MTLTextureUsageShaderRead);
    counts = [g.dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
  }
  void SetMotion(float mx, float my) {
    std::vector<float> m(kW * kH * 2);
    for (size_t i = 0; i < m.size(); i += 2) m[i] = mx, m[i + 1] = my;
    const std::vector<__fp16> h = ToHalves(m);
    Upload(g, dn->Current().motion, h.data(), 4);
    const std::vector<float> d(kW * kH, 0.5f);
    Upload(g, dn->Current().depth, d.data(), 4);
  }
  // One frame of grey values `v` (kW x kH), jitter phase k; the output's
  // reds.
  std::vector<float> Frame(const std::vector<float>& v, int k, bool reset) {
    std::vector<float> rgba(kW * kH * 4);
    for (size_t i = 0; i < v.size(); i++) rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = v[i], rgba[i * 4 + 3] = 1;
    const std::vector<__fp16> h = ToHalves(rgba);
    Upload(g, color, h.data(), 8);
    RtDenoiseFrame f;
    auto halton = [](int i, int base) {
      float fr = 1, r = 0;
      for (; i > 0; i /= base) fr /= float(base), r += fr * float(i % base);
      return r;
    };
    f.jitter[0] = halton(k % 8 + 1, 2) - 0.5f;
    f.jitter[1] = halton(k % 8 + 1, 3) - 0.5f;
    f.motion_scale[0] = float(kW);
    f.motion_scale[1] = float(kH);
    std::memcpy(f.view, sc.view, sizeof f.view);
    std::memcpy(f.proj, sc.proj, sizeof f.proj);
    f.depth_reversed = false;
    f.reset = reset;
    const RtDenoiser::Set set = dn->Current();
    const RtDenoiseGuideParams p = GuideParams(sc, f.jitter[0], f.jitter[1]);
    id<MTLTexture> c = color, o = out;
    GBuffer& gb = b;
    id<MTLBuffer> cn = counts;
    RtDenoiser* d = dn;
    Run(g, ^(id<MTLCommandBuffer> cb) {
      d->EncodeGuides(cb, set, gb.albedo, gb.normal, gb.surface, gb.depth, p);
      d->EncodeMasks(cb, set, gb.depth, nil, cn, 0);
      RtDenoiser::EncodeDenoise(cb, set, c, o, f);
    });
    const std::vector<float> all = Halves(Download(g, out, 8));
    std::vector<float> red(kW * kH);
    for (size_t i = 0; i < red.size(); i++) red[i] = all[i * 4];
    return red;
  }
};

void Stats(const std::vector<float>& v, double* mean, double* var) {
  double s = 0, s2 = 0;
  for (float x : v) s += x, s2 += double(x) * x;
  *mean = s / double(v.size());
  *var = s2 / double(v.size()) - *mean * *mean;
}

float Noise(uint32_t i, uint32_t k) {
  uint32_t h = i * 0x9E3779B1u ^ (k + 1) * 0x85EBCA77u;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  return float(h & 0xFFFF) / 65535.0f * 2.0f - 1.0f;
}

int DenoiseChecks(const Gpu& g, RtDenoiser* dn) {
  int fails = 0;
  char what[200];
  {
    // A static scene with noise: the mean kept, the variance down.
    Runner r(g, dn);
    r.SetMotion(0, 0);
    std::vector<float> in(kW * kH), out;
    double in_mean = 0, in_var = 0;
    for (int k = 0; k < 48; k++) {
      for (uint32_t i = 0; i < kW * kH; i++) in[i] = 0.5f + 0.2f * Noise(i, uint32_t(k));
      out = r.Frame(in, k, k == 0);
    }
    Stats(in, &in_mean, &in_var);
    double m, v;
    Stats(out, &m, &v);
    std::snprintf(what, sizeof what,
                  "static noise over 48 frames: mean %.4f (input %.4f), variance %.5f (input %.5f, %.0f%%)", m,
                  in_mean, v, in_var, 100.0 * v / in_var);
    fails += Check(std::fabs(m - 0.5) < 0.03 && v < 0.25 * in_var, what);
  }
  {
    // A pattern panning left by 2 pixels a frame (each pixel was 2 to the
    // right last frame: the motion +2 / kW), against the same pattern
    // standing still (what the denoiser makes of it without motion) and
    // panning with the motion wrong (none, or the other way): followed, no
    // ghost beyond the still pattern's error, and well under the wrong ones'.
    auto pan = [&](float speed, float motion) {
      Runner r(g, dn);
      r.SetMotion(motion / float(kW), 0.0f);
      std::vector<float> in(kW * kH), out;
      for (int k = 0; k < 32; k++) {
        for (uint32_t y = 0; y < kH; y++)
          for (uint32_t x = 0; x < kW; x++)
            in[y * kW + x] = 0.5f + 0.3f * float(std::sin(2.0 * M_PI * (double(x) + speed * k) / 16.0));
        out = r.Frame(in, k, k == 0);
      }
      // (Away from the left and right edges, where the content enters.)
      double err = 0;
      int n = 0;
      for (uint32_t y = 0; y < kH; y++)
        for (uint32_t x = 8; x < kW - 8; x++, n++) err += std::fabs(out[y * kW + x] - in[y * kW + x]);
      return err / n;
    };
    const double still = pan(0, 0), right = pan(2, 2), none = pan(2, 0), back = pan(2, -2);
    std::snprintf(what, sizeof what,
                  "a pattern panning 2 pixels a frame for 32 frames: mean error %.4f with its motion (%.4f standing "
                  "still; %.4f without motion, %.4f with it reversed)",
                  right, still, none, back);
    fails += Check(right < still + 0.01 && right < 0.5 * std::min(none, back), what);
  }
  {
    // A reset drops the history: after 24 frames of 0.2, one of 0.8.
    Runner r(g, dn);
    r.SetMotion(0, 0);
    std::vector<float> lo(kW * kH, 0.2f), hi(kW * kH, 0.8f), out;
    for (int k = 0; k < 24; k++) out = r.Frame(lo, k, k == 0);
    double before, v;
    Stats(out, &before, &v);
    out = r.Frame(hi, 24, true);
    double after;
    Stats(out, &after, &v);
    std::snprintf(what, sizeof what, "a reset: %.4f after 24 frames of 0.2, %.4f the first of 0.8 with a reset",
                  before, after);
    fails += Check(std::fabs(before - 0.2) < 0.02 && std::fabs(after - 0.8) < 0.02, what);
  }
  {
    // Combined denoising + 2x upscaling (64x64 -> 128x128) on MetalFX.
    std::vector<id> retired;
    const bool ok = dn->Ensure(kW, kH, kW * 2, kH * 2, MTLPixelFormatRGBA16Float, true, &retired);
    id<MTLTexture> out_up = ok ? dn->NewOutput(MTLTextureUsageShaderRead) : nil;
    fails += Check(ok && out_up && out_up.width == kW * 2 && out_up.height == kH * 2 &&
                       dn->Current().w == kW && dn->Current().out_w == kW * 2,
                   "denoiser + 2x upscaling (64x64 -> 128x128)");
    std::printf("MetalFX frame interpolation supported: %s\n",
                recomp::gfx::FrameGenSupported(g.dev) ? "yes" : "no");
  }
  {
    // Off-thread Prepare + atomic Adopt + tiled vs untiled reactive mask parity
    // with history, reversed depth, shifted/off-screen reprojection, and odd
    // dimensions (non-multiple of 16x8).
    const uint32_t ow = 137, oh = 73;
    auto prep = RtDenoiser::Prepare(g.dev, ow, oh, ow, oh, MTLPixelFormatRGBA16Float, true);
    fails += Check(prep != nullptr, "off-thread RtDenoiser::Prepare for odd dimensions (137x73)");
    if (prep) {
      std::vector<id> retired;
      const bool adopted = dn->Adopt(std::move(prep), &retired);
      fails += Check(adopted && dn->Current().w == ow && dn->Current().h == oh,
                     "atomic RtDenoiser::Adopt for odd dimensions");
      if (adopted) {
        const RtDenoiser::Set s = dn->Current();
        // Seed prev_depth and depth_lit with non-trivial depth gradient + moving patch.
        std::vector<float> d_prev(ow * oh), d_cur(ow * oh), d_moved(ow * oh);
        for (uint32_t y = 0; y < oh; y++) {
          for (uint32_t x = 0; x < ow; x++) {
            const float base = 0.15f + 0.7f * (float(x) / float(ow)) * (float(y) / float(oh));
            d_prev[y * ow + x] = base;
            const bool patch = (x >= 30 && x < 55 && y >= 15 && y < 40);
            d_cur[y * ow + x] = patch ? 0.08f : base;
            d_moved[y * ow + x] = (x >= 120 && x < 135 && y >= 60 && y < 71) ? 0.9f : d_cur[y * ow + x];
          }
        }
        id<MTLTexture> t_depth = Texture(g, MTLPixelFormatDepth32Float, ow, oh, MTLTextureUsageShaderRead);
        id<MTLTexture> t_hit = Texture(g, MTLPixelFormatR16Float, ow, oh, MTLTextureUsageShaderRead);
        Upload(g, t_depth, d_moved.data(), 4);
        std::vector<float> hd(ow * oh, 3.5f);
        const std::vector<__fp16> hh = ToHalves(hd);
        Upload(g, t_hit, hh.data(), 2);

        // Populate depth_lit and prev_depth through private staging copies.
        id<MTLTexture> st_prev = Texture(g, MTLPixelFormatR32Float, ow, oh, MTLTextureUsageShaderRead);
        id<MTLTexture> st_cur = Texture(g, MTLPixelFormatR32Float, ow, oh, MTLTextureUsageShaderRead);
        Upload(g, st_prev, d_prev.data(), 4);
        Upload(g, st_cur, d_cur.data(), 4);

        const float shifted_m[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.22f, -0.15f, 0.0f, 1.0f,  // pushes right/top edges off-screen
        };
        const float ident_m[16] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f,
        };
        id<MTLBuffer> c0 = [g.dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> c1 = [g.dev newBufferWithLength:16 options:MTLResourceStorageModeShared];

        for (int variant = 0; variant < 2; variant++) {
          const bool reversed = variant == 1;
          const float* mat = variant == 0 ? ident_m : shifted_m;
          auto run_mode = [&](bool tiled, id<MTLBuffer> cb_counts, std::vector<uint8_t>* out_r,
                              std::vector<uint8_t>* out_h) {
            std::memset(cb_counts.contents, 0, 16);
            dn->SetTiledMask(tiled);
            Run(g, ^(id<MTLCommandBuffer> cb) {
              id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
              [bl copyFromTexture:st_prev toTexture:s.prev_depth];
              [bl copyFromTexture:st_cur toTexture:s.depth_lit];
              [bl endEncoding];
              dn->EncodeMasks(cb, s, t_depth, t_hit, cb_counts, 0, true, mat, reversed);
            });
            *out_r = Download(g, s.reactive, 1);
            *out_h = Download(g, s.hit, 2);
          };
          std::vector<uint8_t> r_orig, h_orig, r_tile, h_tile;
          run_mode(false, c0, &r_orig, &h_orig);
          run_mode(true, c1, &r_tile, &h_tile);
          const uint32_t cnt0 = *static_cast<const uint32_t*>(c0.contents);
          const uint32_t cnt1 = *static_cast<const uint32_t*>(c1.contents);
          char msg[160];
          std::snprintf(msg, sizeof msg,
                        "tiled mask matches untiled byte-for-byte (%s, 137x73; count %u vs %u)",
                        reversed ? "reversed + shifted" : "standard", cnt0, cnt1);
          fails += Check(r_orig == r_tile && h_orig == h_tile && cnt0 == cnt1 && cnt0 > 0, msg);
        }
        dn->SetTiledMask(true);
      }
    }
  }
  return fails;
}

// The mask's two kernels, a pixel at a time and a tile of 16 x 8 at a time
// with its depth comparisons shared, have to give the same mask, bit for
// bit: the tiled one is only a faster way to it. A frame of what they read,
// at w x h:
// - the ground and a far wall, each pixel's depth off by up to a little more
//   than the mask's range every other frame, so that much of it is neither
//   nothing nor everything (where the neighbours' order and the stop at 0.99
//   show);
// - `camera`: seen by one that walks and turns; else moved by half pixels, to
//   where the last bit of a pixel's place in the last frame decides which
//   texels are read;
// - an albedo that changed here and there, hit distances from a smaller
//   picture, a square drawn since the lighting.
struct MaskFrame {
  std::vector<float> depth, lit;
  std::vector<__fp16> albedo, motion, hit;
  uint32_t hw, hh;
  float m[16];
};
MaskFrame MakeMaskFrame(uint32_t w, uint32_t h, int k, bool camera, bool reversed) {
  constexpr double n = 0.25, f = 3000;
  MaskFrame o;
  o.hw = (w + 1) / 2, o.hh = (h + 2) / 3;
  double view[16], proj[16], vp[2][16], inv[16], m[16];
  for (int j = 0; j < 2; j++) {  // (this frame's camera and the last one's)
    const double t = k - j;
    Camera({0.3 * t, 0.2 * t, 1.7}, {0.3 * t + std::sin(0.02 * t), 0.2 * t + std::cos(0.02 * t), 1.6}, 0.9, double(w) / h, n, f,
           0, 0, view, proj);
    Mul4(view, proj, vp[j]);
  }
  Invert4(vp[0], inv);
  Mul4(inv, vp[1], m);
  for (int i = 0; i < 16; i++) o.m[i] = camera ? float(m[i]) : i % 5 == 0 ? 1.0f : 0.0f;
  if (!camera) o.m[12] = float(2 * k - 3) / float(w), o.m[13] = float(3 - k) / float(h);
  if (reversed)  // (the depth as stored, 1 - d: the row for it, then the one for 1)
    for (int c = 0; c < 4; c++) o.m[12 + c] += o.m[8 + c], o.m[8 + c] = -o.m[8 + c];
  const size_t px = size_t(w) * h;
  o.lit.resize(px), o.albedo.resize(px * 4), o.motion.resize(px * 2), o.hit.resize(size_t(o.hw) * o.hh);
  for (uint32_t y = 0; y < h; y++)
    for (uint32_t x = 0; x < w; x++) {
      const uint32_t i = y * w + x, seed = uint32_t(k) * 8;
      // One over the view depth: the ground 1.7 below, the wall 60 away.
      const double up = (1.0 - 2.0 * (y + 0.5) / h) * std::tan(0.45) - 0.1;
      const double z = std::max(1.0 / 60, -up / 1.7) * (1.0 + (k & 1 ? 0.15 * Noise(i, seed) : 0.0));
      const double d = f / (f - n) * (1.0 - n * z);
      o.lit[i] = float(reversed ? 1.0 - d : d);
      float at[4];
      for (int c = 0; c < 4; c++)
        at[c] = (2 * (float(x) + 0.5f) / float(w) - 1) * o.m[c] + (1 - 2 * (float(y) + 0.5f) / float(h)) * o.m[4 + c] +
                o.lit[i] * o.m[8 + c] + o.m[12 + c];
      o.motion[i * 2] = __fp16(at[0] / at[3] * 0.5f + 0.5f - (float(x) + 0.5f) / float(w));
      o.motion[i * 2 + 1] = __fp16(0.5f - at[1] / at[3] * 0.5f - (float(y) + 0.5f) / float(h));
      for (int c = 0; c < 4; c++)
        o.albedo[i * 4 + size_t(c)] = __fp16(0.5f + 0.02f * Noise(i, seed + 1) + (Noise(i, seed + 2) > 0.8f ? 0.3f * Noise(i, seed + 3) : 0.0f));
    }
  o.depth = o.lit;
  for (uint32_t y = h / 4; y < h / 2; y++)
    for (uint32_t x = w / 3; x < w / 2; x++) o.depth[y * w + x] = 0.9f;
  for (size_t i = 0; i < o.hit.size(); i++) o.hit[i] = __fp16(std::max(0.0f, 40.0f * Noise(uint32_t(i), uint32_t(k) * 8 + 4)));
  return o;
}

struct MaskTally {
  size_t pixels = 0, wrong = 0, hit_wrong = 0, counts_wrong = 0, partial = 0;
  float worst = 0;
  std::string first;
};
// `frames` in a row, each kernel with a history of its own, which is what
// EncodeMasks copied after the frame before; none after a cut (the fourth).
void MaskFrames(const Gpu& g, RtDenoiser* dn, uint32_t w, uint32_t h, bool camera, bool reversed, int frames,
                MaskTally* t) {
  const MTLTextureUsage r = MTLTextureUsageShaderRead, rw = r | MTLTextureUsageShaderWrite;
  id<MTLTexture> lit = Texture(g, MTLPixelFormatR32Float, w, h, rw), albedo = Texture(g, MTLPixelFormatRGBA16Float, w, h, rw),
                 motion = Texture(g, MTLPixelFormatRG16Float, w, h, r), depth = Texture(g, MTLPixelFormatDepth32Float, w, h, r);
  id<MTLTexture> hit = nil;
  std::vector<id<MTLTexture>> own[2];
  RtDenoiser::Set s[2];
  for (int k = 0; k < 2; k++) {
    // (The mask in the 16 bits the kernels write: finer than the denoiser's 8.)
    own[k] = {Texture(g, MTLPixelFormatRGBA16Float, w, h, r), Texture(g, MTLPixelFormatR32Float, w, h, r),
              Texture(g, MTLPixelFormatR16Float, w, h, rw), Texture(g, MTLPixelFormatR16Float, w, h, rw)};
    s[k] = dn->Current();
    s[k].w = w, s[k].h = h, s[k].hit_on = true;
    s[k].depth_lit = lit, s[k].albedo = albedo, s[k].motion = motion;
    s[k].prev_albedo = own[k][0], s[k].prev_depth = own[k][1], s[k].reactive = own[k][2], s[k].hit = own[k][3];
  }
  id<MTLBuffer> counts = [g.dev newBufferWithLength:32 options:MTLResourceStorageModeShared];
  for (int k = 0; k < frames; k++) {
    const MaskFrame f = MakeMaskFrame(w, h, k, camera, reversed);
    if (!hit) hit = Texture(g, MTLPixelFormatR16Float, f.hw, f.hh, r);
    Upload(g, lit, f.lit.data(), 4);
    Upload(g, depth, f.depth.data(), 4);
    Upload(g, albedo, f.albedo.data(), 8);
    Upload(g, motion, f.motion.data(), 4);
    Upload(g, hit, f.hit.data(), 2);
    std::memset(counts.contents, 0, 32);
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    for (int tiled = 0; tiled < 2; tiled++) {
      dn->SetTiledMask(tiled == 1);
      dn->EncodeMasks(cb, s[tiled], depth, hit, counts, size_t(tiled) * 16, k != 0 && k != 3, f.m, reversed);
    }
    [cb commit];
    [cb waitUntilCompleted];
    const std::vector<uint8_t> a = Download(g, s[0].reactive, 2), b = Download(g, s[1].reactive, 2),
                               ha = Download(g, s[0].hit, 2), hb = Download(g, s[1].hit, 2);
    const std::vector<float> va = Halves(a), vb = Halves(b);
    for (size_t i = 0; i < va.size(); i++) {
      t->partial += va[i] > 0 && va[i] < 1;
      t->hit_wrong += std::memcmp(&ha[i * 2], &hb[i * 2], 2) != 0;
      if (!std::memcmp(&a[i * 2], &b[i * 2], 2)) continue;
      if (!t->wrong++) {
        char at[128];
        std::snprintf(at, sizeof at, "; the first at (%zu, %zu) of %ux%u, frame %d: %.4f and %.4f", i % w, i / w, w, h, k, va[i],
                      vb[i]);
        t->first = at;
      }
      t->worst = std::max(t->worst, std::fabs(va[i] - vb[i]));
    }
    t->pixels += va.size();
    const uint32_t* c = static_cast<const uint32_t*>(counts.contents);
    t->counts_wrong += c[0] != c[4];
  }
  dn->SetTiledMask(true);
}

int MaskParityChecks(const Gpu& g, RtDenoiser* dn) {
  int fails = 0;
  auto check = [&](const char* sizes, const MaskTally& t, bool camera, bool reversed) {
    char what[400];
    std::snprintf(what, sizeof what,
                  "the mask a tile at a time and a pixel at a time, %s, %s%s: %zu of %zu pixels differ (by %.4f at most), %zu "
                  "hit distances, %zu counts; %zu pixels between 0 and 1%s",
                  sizes, camera ? "a camera walking and turning" : "moved by half pixels", reversed ? ", reversed depth" : "",
                  t.wrong, t.pixels, t.worst, t.hit_wrong, t.counts_wrong, t.partial, t.first.c_str());
    return Check(!t.wrong && !t.hit_wrong && !t.counts_wrong && t.partial > t.pixels / 50, what);
  };
  for (int kind = 0; kind < 4; kind++) {
    const bool camera = kind & 1, reversed = kind & 2;
    // Every remainder of a tile, alone and after a whole one.
    MaskTally small, frames;
    for (uint32_t h : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17})
      for (uint32_t w : {1, 2, 3, 5, 8, 11, 14, 15, 16, 17, 18, 24, 31, 32, 33})
        @autoreleasepool {
          MaskFrames(g, dn, w, h, camera, reversed, 2, &small);
        }
    fails += check("1x1 to 33x17", small, camera, reversed);
    // An internal resolution's sizes, five frames in a row.
    const uint32_t sizes[2][2] = {{1114, 626}, {806, 454}};
    for (const auto& z : sizes) @autoreleasepool {
        MaskFrames(g, dn, z[0], z[1], camera, reversed, 5, &frames);
      }
    fails += check("1114x626 and 806x454, frames in a row", frames, camera, reversed);
  }
  return fails;
}

}  // namespace

int main() {
  @autoreleasepool {
    int fails = CpuChecks();
    Gpu g{MTLCreateSystemDefaultDevice(), nil};
    if (!g.dev) {
      std::printf("no GPU: the GPU parts skipped\n");
      return fails ? 1 : 77;
    }
    g.queue = [g.dev newCommandQueue];
    if (RtSupported(g.dev))
      fails += ConeChecks(g);
    else
      std::printf("no hardware ray tracing: the cone's checks skipped\n");
    std::string why;
    float lo = 0, hi = 0;
    if (!RtDenoiseSupported(g.dev, &why, &lo, &hi)) {
      std::printf("MetalFX's denoiser is not here (%s): its checks skipped\n", why.c_str());
      return fails ? 1 : 77;
    }
    std::printf("MetalFX's denoiser takes input scales %.3g to %.3g\n", lo, hi);
    std::unique_ptr<RtDenoiser> dn = RtDenoiser::Make(g.dev, &why);
    fails += Check(dn != nullptr, ("the denoiser's kernels" + (dn ? std::string() : ": " + why)).c_str());
    if (!dn) return 1;
    const bool made = dn->Ensure(kW, kH, MTLPixelFormatRGBA16Float, true);
    fails += Check(made && dn->Current().w == kW && dn->Current().h == kH, "the scaler at 1:1, 64 x 64");
    if (!made) return 1;
    fails += GuideChecks(g, dn.get());
    fails += DenoiseChecks(g, dn.get());
    fails += MaskParityChecks(g, dn.get());
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
  }
}
