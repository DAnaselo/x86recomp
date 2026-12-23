// MetalFX's denoiser over the lit scene (rt_denoise.h).

#import "runtime/gfx/rt_denoise.h"

#import <MetalFX/MetalFX.h>
#include <simd/simd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "runtime/gfx/gpu_timer.h"
#include "runtime/gfx/rt_reflection.h"

namespace recomp::gfx {

namespace {

// The guides' and masks' kernels: a thread a pixel of the lit scene.
const char* const kRtDenoiseMsl = R"(
#include <metal_stdlib>
using namespace metal;
struct RtDenoiseGuideParams {
  float4x4 inv_view_proj;  // as uploaded (rows of the row-vector matrix): m * v is v's product
  uint2 size;
  float2 jitter;
  float exponent_scale, spec_scale, fresnel_min, fresnel_power;
  uint spec_channel, gloss_channel, pad0, pad1;
};
struct RtDenoiseMaskParams {
  float4x4 m;
  uint2 size;
  float sky_distance;
  uint flags;  // bit 0: hit valid, bit 1: prev_albedo valid, bit 2: prev_depth+m valid, bit 3: reversed
};
// Texel of t at pixel gid of a size-sized grid (nearest, scaled).
template <typename T>
uint2 rt_dn_at(T t, uint2 gid, uint2 size) {
  const uint2 ts = uint2(t.get_width(), t.get_height());
  return min(uint2((float2(gid) + 0.5) * float2(ts) / float2(size)), ts - 1u);
}
float3 rt_dn_world(constant RtDenoiseGuideParams& p, float x, float y, float z) {
  const float4 h = p.inv_view_proj * float4(x, y, z, 1.0);
  return h.xyz / h.w;
}
kernel void rt_denoise_guides_cs(constant RtDenoiseGuideParams& p [[buffer(0)]],
                                 texture2d<float, access::read> albedo [[texture(0)]],
                                 texture2d<float, access::read> normal [[texture(1)]],
                                 texture2d<float, access::read> surface [[texture(2)]],
                                 depth2d<float, access::read> depth [[texture(3)]],
                                 texture2d<half, access::write> out_albedo [[texture(4)]],
                                 texture2d<half, access::write> out_normal [[texture(5)]],
                                 texture2d<half, access::write> out_roughness [[texture(6)]],
                                 texture2d<half, access::write> out_specular [[texture(7)]],
                                 texture2d<float, access::write> depth_lit [[texture(8)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.size.x || gid.y >= p.size.y) return;
  out_albedo.write(half4(half3(albedo.read(rt_dn_at(albedo, gid, p.size)).rgb), 1.0h), gid);
  float3 n = normal.read(rt_dn_at(normal, gid, p.size)).xyz * 2.0 - 1.0;
  n = length_squared(n) > 0.0 ? normalize(n) : float3(0.0, 0.0, 1.0);
  out_normal.write(half4(half3(n), 0.0h), gid);
  const float4 s = surface.read(rt_dn_at(surface, gid, p.size));
  const float spec = s[p.spec_channel & 3u], gloss = s[p.gloss_channel & 3u];
  const float e = p.exponent_scale * gloss * gloss;
  out_roughness.write(half4(half(sqrt(2.0 / (e + 2.0)))), gid);
  // The view direction at the pixel (D3D9's pixel centre, less the jitter).
  const float x = 2.0 * (float(gid.x) - p.jitter.x) / float(p.size.x) - 1.0;
  const float y = 1.0 - 2.0 * (float(gid.y) - p.jitter.y) / float(p.size.y);
  const float3 i = normalize(rt_dn_world(p, x, y, 1.0) - rt_dn_world(p, x, y, 0.0));
  const float c = min(abs(dot(i, n)), 1.0);
  const float f = p.fresnel_min + (1.0 - p.fresnel_min) * pow(1.0 - c, p.fresnel_power);
  out_specular.write(half4(half3(saturate(p.spec_scale * spec * f)), 1.0h), gid);
  depth_lit.write(float4(depth.read(rt_dn_at(depth, gid, p.size))), gid);
}
static float rt_dn_depth_disocc(texture2d<float, access::read> depth_lit,
                                texture2d<float, access::read> prev_depth,
                                constant RtDenoiseMaskParams& p, int2 px, int2 sz) {
  const uint2 upx = uint2(clamp(px, int2(0), sz - 1));
  const float d = depth_lit.read(upx).r;
  const float2 uv = (float2(upx) + 0.5) / float2(p.size);
  // (p.m * float4(x, y, d, 1), its sums in one fixed order: the two mask
  // kernels are compiled apart, and fast math took the library's product in
  // another order in each. A last bit here decides which 3x3 is read below.)
  const float4 prev_h = fma(p.m[0], float4(uv.x * 2.0 - 1.0),
                            fma(p.m[1], float4(1.0 - uv.y * 2.0), fma(p.m[2], float4(d), p.m[3])));
  if (prev_h.w <= 1e-6) return 1.0;
  const float2 pr = prev_h.xy / prev_h.w;
  const float2 prev_uv = float2(pr.x * 0.5 + 0.5, 0.5 - pr.y * 0.5);
  if (any(prev_uv < 0.0) || any(prev_uv > 1.0)) return 1.0;
  const bool rev = (p.flags & 8u) != 0u;
  float exp_d = prev_h.z / prev_h.w;
  if (rev) exp_d = 1.0 - exp_d;
  const int2 ppx = clamp(int2(prev_uv * float2(sz)), int2(0), sz - 1);
  float pd_lo = 1.0, pd_hi = 0.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      const float pd = prev_depth.read(uint2(clamp(ppx + int2(dx, dy), int2(0), sz - 1))).r;
      pd_lo = min(pd_lo, pd);
      pd_hi = max(pd_hi, pd);
    }
  }
  if (rev && exp_d < 1e-5 && pd_hi < 1e-5) return 0.0;
  const float d_err = max(max(pd_lo - exp_d, exp_d - pd_hi), 0.0);
  const float denom = rev ? max(max(exp_d, pd_hi), 1e-4) : max(1.0 - min(exp_d, pd_lo), 1e-4);
  return smoothstep(0.035, 0.11, d_err / denom);
}
kernel void rt_denoise_masks_cs(constant RtDenoiseMaskParams& p [[buffer(0)]],
                                device atomic_uint* counts [[buffer(1)]],
                                depth2d<float, access::read> depth [[texture(0)]],
                                texture2d<float, access::read> depth_lit [[texture(1)]],
                                texture2d<half, access::read> hit [[texture(2)]],
                                texture2d<half, access::read> albedo [[texture(3)]],
                                texture2d<half, access::read> prev_albedo [[texture(4)]],
                                texture2d<half, access::read> motion [[texture(5)]],
                                texture2d<half, access::write> reactive [[texture(6)]],
                                texture2d<half, access::write> hit_out [[texture(7)]],
                                texture2d<float, access::read> prev_depth [[texture(8)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const bool in = gid.x < p.size.x && gid.y < p.size.y;
  bool moved = false;
  if (in) {
    moved = depth.read(rt_dn_at(depth, gid, p.size)) != depth_lit.read(gid).r;
    float react = moved ? 1.0 : 0.0;
    const int2 ig = int2(gid);
    const int2 sz = int2(p.size);
    // Depth disocclusion / moving-object check (dark-on-dark cars, Niko, peds).
    if (!moved && (p.flags & 4u) != 0u) {
      float dr = rt_dn_depth_disocc(depth_lit, prev_depth, p, ig, sz);
      if (dr < 0.99) dr = max(dr, rt_dn_depth_disocc(depth_lit, prev_depth, p, ig + int2(1, 0), sz));
      if (dr < 0.99) dr = max(dr, rt_dn_depth_disocc(depth_lit, prev_depth, p, ig + int2(-1, 0), sz));
      if (dr < 0.99) dr = max(dr, rt_dn_depth_disocc(depth_lit, prev_depth, p, ig + int2(0, 1), sz));
      if (dr < 0.99) dr = max(dr, rt_dn_depth_disocc(depth_lit, prev_depth, p, ig + int2(0, -1), sz));
      react = max(react, dr);
      if (react > 0.25) moved = true;
    }
    // Detect moving G-buffer geometry whose depth matched (e.g. rotating wheels,
    // animated textures): compare camera-reprojected noise-free previous-frame
    // G-buffer albedo against the current 3x3 albedo bounds.
    if (react < 0.99 && (p.flags & 2u) != 0u) {
      const float2 inv_sz = 1.0 / float2(p.size);
      const float2 uv = (float2(gid) + 0.5) * inv_sz;
      const float2 prev_uv = uv + float2(motion.read(gid).rg);
      if (prev_uv.x >= 0.0 && prev_uv.x < 1.0 && prev_uv.y >= 0.0 && prev_uv.y < 1.0) {
        const uint2 pxy = min(uint2(prev_uv * float2(p.size)), p.size - 1u);
        const float3 prev_a = float3(prev_albedo.read(pxy).rgb);
        const int2 lim = sz - 1;
        float3 mn = float3(1e6), mx = float3(-1e6);
        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            const uint2 q = uint2(clamp(ig + int2(dx, dy), int2(0), lim));
            const float3 a = float3(albedo.read(q).rgb);
            mn = min(mn, a);
            mx = max(mx, a);
          }
        }
        const float3 excess = max(max(mn - prev_a, prev_a - mx), float3(0.0));
        const float diff = max(excess.r, max(excess.g, excess.b));
        react = max(react, saturate((diff - 0.04) * 5.0) * 0.90);
        if (react > 0.25) moved = true;
      }
    }
    reactive.write(half4(half(react)), gid);
    float d = (p.flags & 1u) != 0u ? float(hit.read(rt_dn_at(hit, gid, p.size)).r) : 0.0;
    hit_out.write(half4(half(d > 0.0 ? d : p.sky_distance)), gid);
  }
  const uint n = simd_sum(moved ? 1u : 0u);
  if (simd_is_first() && n) atomic_fetch_add_explicit(counts, n, memory_order_relaxed);
}
// Shared-tile variant: computes the 18x10 neighborhood of depth disocclusion
// once per 16x8 threadgroup (180 evaluations vs up to 640 per full group),
// preserving exact neighbor-check order and 0.99 cutoff. Must be dispatched
// with full 16x8 threadgroups (dispatchThreadgroups).
kernel void rt_denoise_masks_tiled_cs(constant RtDenoiseMaskParams& p [[buffer(0)]],
                                      device atomic_uint* counts [[buffer(1)]],
                                      depth2d<float, access::read> depth [[texture(0)]],
                                      texture2d<float, access::read> depth_lit [[texture(1)]],
                                      texture2d<half, access::read> hit [[texture(2)]],
                                      texture2d<half, access::read> albedo [[texture(3)]],
                                      texture2d<half, access::read> prev_albedo [[texture(4)]],
                                      texture2d<half, access::read> motion [[texture(5)]],
                                      texture2d<half, access::write> reactive [[texture(6)]],
                                      texture2d<half, access::write> hit_out [[texture(7)]],
                                      texture2d<float, access::read> prev_depth [[texture(8)]],
                                      uint2 gid [[thread_position_in_grid]]) {
  threadgroup float grid[180];
  const uint tid = (gid.y % 8u) * 16u + (gid.x % 16u);
  const int2 origin = int2((gid.x / 16u) * 16u, (gid.y / 8u) * 8u) - 1;
  if ((p.flags & 4u) != 0u) {
    for (uint h = tid; h < 180u; h += 128u) {
      grid[h] = rt_dn_depth_disocc(depth_lit, prev_depth, p,
                                   origin + int2(int(h % 18u), int(h / 18u)), int2(p.size));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const bool in = gid.x < p.size.x && gid.y < p.size.y;
  bool moved = false;
  if (in) {
    moved = depth.read(rt_dn_at(depth, gid, p.size)) != depth_lit.read(gid).r;
    float react = moved ? 1.0 : 0.0;
    const int2 ig = int2(gid);
    const int2 sz = int2(p.size);
    if (!moved && (p.flags & 4u) != 0u) {
      const uint n = (gid.y % 8u + 1u) * 18u + (gid.x % 16u) + 1u;
      float dr = grid[n];
      if (dr < 0.99) dr = max(dr, grid[n + 1u]);
      if (dr < 0.99) dr = max(dr, grid[n - 1u]);
      if (dr < 0.99) dr = max(dr, grid[n + 18u]);
      if (dr < 0.99) dr = max(dr, grid[n - 18u]);
      react = max(react, dr);
      if (react > 0.25) moved = true;
    }
    if (react < 0.99 && (p.flags & 2u) != 0u) {
      const float2 inv_sz = 1.0 / float2(p.size);
      const float2 uv = (float2(gid) + 0.5) * inv_sz;
      const float2 prev_uv = uv + float2(motion.read(gid).rg);
      if (prev_uv.x >= 0.0 && prev_uv.x < 1.0 && prev_uv.y >= 0.0 && prev_uv.y < 1.0) {
        const uint2 pxy = min(uint2(prev_uv * float2(p.size)), p.size - 1u);
        const float3 prev_a = float3(prev_albedo.read(pxy).rgb);
        const int2 lim = sz - 1;
        float3 mn = float3(1e6), mx = float3(-1e6);
        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            const uint2 q = uint2(clamp(ig + int2(dx, dy), int2(0), lim));
            const float3 a = float3(albedo.read(q).rgb);
            mn = min(mn, a);
            mx = max(mx, a);
          }
        }
        const float3 excess = max(max(mn - prev_a, prev_a - mx), float3(0.0));
        const float diff = max(excess.r, max(excess.g, excess.b));
        react = max(react, saturate((diff - 0.04) * 5.0) * 0.90);
        if (react > 0.25) moved = true;
      }
    }
    reactive.write(half4(half(react)), gid);
    float d = (p.flags & 1u) != 0u ? float(hit.read(rt_dn_at(hit, gid, p.size)).r) : 0.0;
    hit_out.write(half4(half(d > 0.0 ? d : p.sky_distance)), gid);
  }
  const uint n = simd_sum(moved ? 1u : 0u);
  if (simd_is_first() && n) atomic_fetch_add_explicit(counts, n, memory_order_relaxed);
}
)";

struct RtDenoiseMaskParams {
  float m[16];
  uint32_t size[2];
  float sky_distance;
  uint32_t flags;
};
static_assert(sizeof(RtDenoiseMaskParams) == 80, "kRtDenoiseMsl's RtDenoiseMaskParams");

id<MTLTexture> PrivateTexture(id<MTLDevice> dev, MTLPixelFormat pf, uint32_t w, uint32_t h, MTLTextureUsage usage) {
  MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                width:w
                                                                               height:h
                                                                            mipmapped:NO];
  td.storageMode = MTLStorageModePrivate;
  td.usage = usage;
  return [dev newTextureWithDescriptor:td];
}

// Row-vector matrix m (row-major) as simd's column-vector one: its
// transpose, which is m's memory read column by column.
simd_float4x4 Simd(const double* m) {
  simd_float4x4 r;
  for (int i = 0; i < 4; i++) r.columns[i] = simd_make_float4(float(m[i * 4]), float(m[i * 4 + 1]),
                                                              float(m[i * 4 + 2]), float(m[i * 4 + 3]));
  return r;
}

}  // namespace

bool RtSplitCamera(const double vp[16], double view[16], double proj[16]) {
  auto at = [&](int r, int c) { return vp[r * 4 + c]; };
  auto dot3 = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  auto len3 = [&](const double* a) { return std::sqrt(dot3(a, a)); };
  // Column 3 (w) is k times the view's forward axis, plus k tz.
  double f[3] = {at(0, 3), at(1, 3), at(2, 3)};
  const double k = len3(f);
  if (!(k > 1e-12) || !std::isfinite(k)) return false;
  for (double& v : f) v /= k;
  const double tz = at(3, 3) / k;
  // Column 0: sx right + cx forward.
  double r[3], c0[3] = {at(0, 0), at(1, 0), at(2, 0)};
  const double cx = dot3(c0, f);
  for (int i = 0; i < 3; i++) r[i] = c0[i] - cx * f[i];
  const double sx = len3(r);
  if (!(sx > 1e-12)) return false;
  for (double& v : r) v /= sx;
  // Column 1: shear right + sy up + cy forward.
  double u[3], c1[3] = {at(0, 1), at(1, 1), at(2, 1)};
  const double s01 = dot3(c1, r), cy = dot3(c1, f);
  for (int i = 0; i < 3; i++) u[i] = c1[i] - s01 * r[i] - cy * f[i];
  const double sy = len3(u);
  if (!(sy > 1e-12)) return false;
  for (double& v : u) v /= sy;
  const double tx = (at(3, 0) - cx * tz) / sx;
  const double ty = (at(3, 1) - s01 * tx - cy * tz) / sy;
  // Column 2: its parts along the axes, and what is left of row 3.
  const double c2[3] = {at(0, 2), at(1, 2), at(2, 2)};
  const double p02 = dot3(c2, r), p12 = dot3(c2, u), p22 = dot3(c2, f);
  const double p32 = at(3, 2) - (p02 * tx + p12 * ty + p22 * tz);
  const double v[16] = {r[0], u[0], f[0], 0, r[1], u[1], f[1], 0, r[2], u[2], f[2], 0, tx, ty, tz, 1};
  const double p[16] = {sx, s01, p02, 0, 0, sy, p12, 0, cx, cy, p22, k, 0, 0, p32, 0};
  for (int i = 0; i < 16; i++) {
    if (!std::isfinite(v[i]) || !std::isfinite(p[i])) return false;
    view[i] = v[i];
    proj[i] = p[i];
  }
  return true;
}

bool RtDenoiseSupported(id<MTLDevice> dev, std::string* why, float* min_scale, float* max_scale) {
  auto no = [&](const char* w) {
    if (why) *why = w;
    return false;
  };
  if (!dev) return no("no GPU");
  if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, *)) {
    if (![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:dev]) return no("the GPU does not have it");
    const float lo = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:dev];
    const float hi = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:dev];
    if (min_scale) *min_scale = lo;
    if (max_scale) *max_scale = hi;
    if (!(lo <= 1.0f && hi >= 1.0f)) {
      if (why) {
        char b[96];
        std::snprintf(b, sizeof b, "it takes input scales %.3g to %.3g, not 1", lo, hi);
        *why = b;
      }
      return false;
    }
    return true;
  }
  return no("it needs macOS 26 or iOS 26");
}

bool FrameGenSupported(id<MTLDevice> dev) {
  if (!dev) return false;
#if defined(__MAC_26_0) || defined(__IPHONE_26_0)
  if (@available(macOS 26.0, iOS 26.0, *)) {
    return [MTLFXFrameInterpolatorDescriptor supportsDevice:dev];
  }
#endif
  return false;
}

bool FrameGenSupportedHere() { return FrameGenSupported(MTLCreateSystemDefaultDevice()); }

std::unique_ptr<RtDenoiser> RtDenoiser::Make(id<MTLDevice> dev, std::string* why) {
  if (!RtDenoiseSupported(dev, why)) return nullptr;
  auto m = std::make_unique<RtDenoiser>();
  m->dev_ = dev;
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:@(kRtDenoiseMsl) options:nil error:&err];
  if (lib) {
    m->guide_pipe_ = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rt_denoise_guides_cs"]
                                                        error:&err];
    if (m->guide_pipe_)
      m->mask_pipe_ = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rt_denoise_masks_cs"]
                                                         error:&err];
    if (m->mask_pipe_)
      m->mask_tiled_pipe_ =
          [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rt_denoise_masks_tiled_cs"] error:&err];
  }
  if (!m->guide_pipe_ || !m->mask_pipe_ || !m->mask_tiled_pipe_) {
    if (why) *why = std::string("its kernels: ") + err.localizedDescription.UTF8String;
    return nullptr;
  }
  if (const char* e = std::getenv("RECOMP_RT_DENOISE_TILED_MASK")) m->tiled_mask_ = *e != '0';
  return m;
}

std::unique_ptr<RtDenoiser::Prepared> RtDenoiser::Prepare(id<MTLDevice> dev, uint32_t in_w, uint32_t in_h,
                                                          uint32_t out_w, uint32_t out_h, MTLPixelFormat color,
                                                          bool hit_distance) {
  if (!dev || !in_w || !in_h || !out_w || !out_h) return nullptr;
  const uint32_t w = in_w, h = in_h;
  if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, *)) {
    const auto t0 = std::chrono::steady_clock::now();
    MTLFXTemporalDenoisedScalerDescriptor* sd = [MTLFXTemporalDenoisedScalerDescriptor new];
    sd.colorTextureFormat = color;
    sd.depthTextureFormat = MTLPixelFormatDepth32Float;
    sd.motionTextureFormat = MTLPixelFormatRG16Float;
    sd.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
    sd.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
    sd.normalTextureFormat = MTLPixelFormatRGBA16Float;
    sd.roughnessTextureFormat = MTLPixelFormatR16Float;
    sd.specularHitDistanceTextureFormat = MTLPixelFormatR16Float;
    sd.specularHitDistanceTextureEnabled = hit_distance;
    sd.reactiveMaskTextureEnabled = YES;
    sd.reactiveMaskTextureFormat = MTLPixelFormatR8Unorm;
    sd.denoiseStrengthMaskTextureEnabled = NO;
    sd.transparencyOverlayTextureEnabled = NO;
    sd.autoExposureEnabled = YES;
    sd.requiresSynchronousInitialization = YES;
    sd.outputTextureFormat = color;
    sd.inputWidth = in_w;
    sd.inputHeight = in_h;
    sd.outputWidth = out_w;
    sd.outputHeight = out_h;
    id<MTLFXTemporalDenoisedScaler> sc = [sd newTemporalDenoisedScalerWithDevice:dev];
    if (!sc) {
      std::fprintf(stderr, "gfx: MetalFX's denoiser for %ux%u -> %ux%u (pixel format %lu) could not be made\n", in_w,
                   in_h, out_w, out_h, (unsigned long)color);
      return nullptr;
    }
    MTLTextureUsage reactive_usage;
#if defined(__MAC_27_0)
    if (@available(macOS 27.0, iOS 27.0, tvOS 27.0, *))
      reactive_usage = sc.reactiveMaskTextureUsage;
    else
#endif
      reactive_usage = sc.reactiveTextureUsage;
    const MTLTextureUsage rw = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    auto p = std::make_unique<Prepared>();
    p->motion = PrivateTexture(dev, MTLPixelFormatRG16Float, w, h,
                               MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | sc.motionTextureUsage);
    p->depth = PrivateTexture(dev, MTLPixelFormatDepth32Float, w, h,
                              MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | sc.depthTextureUsage);
    p->albedo = PrivateTexture(dev, MTLPixelFormatRGBA16Float, w, h, rw | sc.diffuseAlbedoTextureUsage);
    p->prev_albedo = PrivateTexture(dev, MTLPixelFormatRGBA16Float, w, h, MTLTextureUsageShaderRead);
    p->normal = PrivateTexture(dev, MTLPixelFormatRGBA16Float, w, h, rw | sc.normalTextureUsage);
    p->roughness = PrivateTexture(dev, MTLPixelFormatR16Float, w, h, rw | sc.roughnessTextureUsage);
    p->specular = PrivateTexture(dev, MTLPixelFormatRGBA16Float, w, h, rw | sc.specularAlbedoTextureUsage);
    p->hit = PrivateTexture(dev, MTLPixelFormatR16Float, w, h, rw | sc.specularHitDistanceTextureUsage);
    p->reactive = PrivateTexture(dev, MTLPixelFormatR8Unorm, w, h, rw | reactive_usage);
    p->depth_lit = PrivateTexture(dev, MTLPixelFormatR32Float, w, h, rw);
    p->prev_depth = PrivateTexture(dev, MTLPixelFormatR32Float, w, h, MTLTextureUsageShaderRead);
    if (!p->motion || !p->depth || !p->albedo || !p->prev_albedo || !p->normal || !p->roughness || !p->specular ||
        !p->hit || !p->reactive || !p->depth_lit || !p->prev_depth)
      return nullptr;
    p->color_usage = sc.colorTextureUsage;
    p->output_usage = sc.outputTextureUsage;
    p->scaler = sc;
    p->color = color;
    p->set.scaler = p->scaler;
    p->set.motion = p->motion;
    p->set.depth = p->depth;
    p->set.albedo = p->albedo;
    p->set.prev_albedo = p->prev_albedo;
    p->set.normal = p->normal;
    p->set.roughness = p->roughness;
    p->set.specular = p->specular;
    p->set.hit = p->hit;
    p->set.reactive = p->reactive;
    p->set.depth_lit = p->depth_lit;
    p->set.prev_depth = p->prev_depth;
    p->set.w = w;
    p->set.h = h;
    p->set.out_w = out_w;
    p->set.out_h = out_h;
    p->set.hit_on = hit_distance;
    p->create_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return p;
  }
  return nullptr;
}

bool RtDenoiser::Adopt(std::unique_ptr<Prepared> p, std::vector<id>* retired) {
  if (!p || !p->scaler) return false;
  if (retired)
    for (id o : {scaler_, (id)motion_, (id)depth_, (id)albedo_, (id)prev_albedo_, (id)normal_, (id)roughness_,
                 (id)specular_, (id)hit_, (id)reactive_, (id)depth_lit_, (id)prev_depth_})
      if (o) retired->push_back(o);
  scaler_ = p->scaler;
  motion_ = p->motion;
  depth_ = p->depth;
  albedo_ = p->albedo;
  prev_albedo_ = p->prev_albedo;
  normal_ = p->normal;
  roughness_ = p->roughness;
  specular_ = p->specular;
  hit_ = p->hit;
  reactive_ = p->reactive;
  depth_lit_ = p->depth_lit;
  prev_depth_ = p->prev_depth;
  set_ = p->set;
  color_ = p->color;
  color_usage_ = p->color_usage;
  output_usage_ = p->output_usage;
  std::fprintf(stderr, "gfx: MetalFX's denoiser %ux%u -> %ux%u (pixel format %lu, %.1f ms)%s\n", set_.w, set_.h,
               set_.out_w, set_.out_h, (unsigned long)color_, p->create_ms,
               set_.hit_on ? ", with the reflections' hit distance" : "");
  return true;
}

bool RtDenoiser::Ensure(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h, MTLPixelFormat color,
                        bool hit_distance, std::vector<id>* retired) {
  if (scaler_ && in_w == set_.w && in_h == set_.h && out_w == set_.out_w && out_h == set_.out_h && color == color_ &&
      hit_distance == set_.hit_on)
    return true;
  auto prepared = Prepare(dev_, in_w, in_h, out_w, out_h, color, hit_distance);
  if (!prepared) {
    if (retired)
      for (id o : {scaler_, (id)motion_, (id)depth_, (id)albedo_, (id)prev_albedo_, (id)normal_, (id)roughness_,
                   (id)specular_, (id)hit_, (id)reactive_, (id)depth_lit_, (id)prev_depth_})
        if (o) retired->push_back(o);
    scaler_ = nil;
    motion_ = depth_ = albedo_ = prev_albedo_ = normal_ = roughness_ = specular_ = hit_ = reactive_ = depth_lit_ =
        prev_depth_ = nil;
    set_ = Set{};
    return false;
  }
  return Adopt(std::move(prepared), retired);
}

id<MTLTexture> RtDenoiser::NewOutput(MTLTextureUsage extra) const {
  if (!scaler_) return nil;
  return PrivateTexture(dev_, color_, set_.out_w, set_.out_h, extra | OutputUsage());
}

void RtDenoiser::EncodeGuides(id<MTLCommandBuffer> cmd, const Set& t, id<MTLTexture> albedo, id<MTLTexture> normal,
                              id<MTLTexture> surface, id<MTLTexture> depth, const RtDenoiseGuideParams& p) const {
  if (!t.scaler || !albedo || !normal || !surface || !depth) return;
  RtDenoiseGuideParams q = p;
  q.size[0] = t.w;
  q.size[1] = t.h;
  id<MTLComputeCommandEncoder> e = TimedCompute(cmd, "denoise guides");
  [e setComputePipelineState:guide_pipe_];
  [e setBytes:&q length:sizeof q atIndex:0];
  [e setTexture:albedo atIndex:0];
  [e setTexture:normal atIndex:1];
  [e setTexture:surface atIndex:2];
  [e setTexture:depth atIndex:3];
  [e setTexture:t.albedo atIndex:4];
  [e setTexture:t.normal atIndex:5];
  [e setTexture:t.roughness atIndex:6];
  [e setTexture:t.specular atIndex:7];
  [e setTexture:t.depth_lit atIndex:8];
  [e dispatchThreads:MTLSizeMake(t.w, t.h, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
  [e endEncoding];
}

void RtDenoiser::EncodeMasks(id<MTLCommandBuffer> cmd, const Set& t, id<MTLTexture> depth, id<MTLTexture> hit,
                             id<MTLBuffer> counts, size_t offset, bool has_prev,
                             const float prev_m[16], bool reversed) const {
  if (!t.scaler || !depth || !counts) return;
  const uint32_t hit_flag = (t.hit_on && hit) ? 1u : 0u;
  const uint32_t prev_flag = (has_prev && t.albedo && t.prev_albedo && t.motion) ? 2u : 0u;
  const uint32_t depth_flag = (has_prev && prev_m && t.depth_lit && t.prev_depth) ? 4u : 0u;
  const uint32_t rev_flag = reversed ? 8u : 0u;
  RtDenoiseMaskParams q{};
  if (prev_m) std::memcpy(q.m, prev_m, sizeof q.m);
  q.size[0] = t.w;
  q.size[1] = t.h;
  q.sky_distance = kRtReflectionSkyDistance;
  q.flags = hit_flag | prev_flag | depth_flag | rev_flag;
  id<MTLComputeCommandEncoder> e = TimedCompute(cmd, "denoise mask");
  const bool use_tiled = tiled_mask_ && mask_tiled_pipe_ != nil;
  [e setComputePipelineState:use_tiled ? mask_tiled_pipe_ : mask_pipe_];
  [e setBytes:&q length:sizeof q atIndex:0];
  [e setBuffer:counts offset:offset atIndex:1];
  [e setTexture:depth atIndex:0];
  [e setTexture:t.depth_lit atIndex:1];
  [e setTexture:hit_flag ? hit : t.roughness atIndex:2];  // (unread without one)
  [e setTexture:t.albedo atIndex:3];
  [e setTexture:t.prev_albedo ? t.prev_albedo : t.albedo atIndex:4];
  [e setTexture:t.motion atIndex:5];
  [e setTexture:t.reactive atIndex:6];
  [e setTexture:t.hit atIndex:7];
  [e setTexture:t.prev_depth ? t.prev_depth : t.depth_lit atIndex:8];
  if (use_tiled) {
    [e dispatchThreadgroups:MTLSizeMake((t.w + 15) / 16, (t.h + 7) / 8, 1)
      threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
  } else {
    [e dispatchThreads:MTLSizeMake(t.w, t.h, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
  }
  [e endEncoding];
  if ((t.albedo && t.prev_albedo) || (t.depth_lit && t.prev_depth)) {
    id<MTLBlitCommandEncoder> bl = TimedBlit(cmd, "denoise history copy");
    if (t.albedo && t.prev_albedo) [bl copyFromTexture:t.albedo toTexture:t.prev_albedo];
    if (t.depth_lit && t.prev_depth) [bl copyFromTexture:t.depth_lit toTexture:t.prev_depth];
    [bl endEncoding];
  }
}

void RtDenoiser::EncodeDenoise(id<MTLCommandBuffer> cmd, const Set& t, id<MTLTexture> color, id<MTLTexture> out,
                               const RtDenoiseFrame& f) {
  if (!t.scaler || !color || !out) return;
  if (@available(macOS 26.0, iOS 26.0, tvOS 26.0, *)) {
    id<MTLFXTemporalDenoisedScaler> sc = t.scaler;
    sc.colorTexture = color;
    sc.depthTexture = t.depth;
    sc.motionTexture = t.motion;
    sc.diffuseAlbedoTexture = t.albedo;
    sc.specularAlbedoTexture = t.specular;
    sc.normalTexture = t.normal;
    sc.roughnessTexture = t.roughness;
    sc.specularHitDistanceTexture = t.hit_on ? t.hit : nil;
    sc.reactiveMaskTexture = t.reactive;
    sc.outputTexture = out;
    sc.preExposure = 1.0f;
    sc.jitterOffsetX = f.jitter[0];
    sc.jitterOffsetY = f.jitter[1];
    sc.motionVectorScaleX = f.motion_scale[0];
    sc.motionVectorScaleY = f.motion_scale[1];
    sc.depthReversed = f.depth_reversed;
    sc.shouldResetHistory = f.reset;
    sc.worldToViewMatrix = Simd(f.view);
    sc.viewToClipMatrix = Simd(f.proj);
    [sc encodeToCommandBuffer:cmd];
  }
}

}  // namespace recomp::gfx
