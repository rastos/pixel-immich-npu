/*
 * Pillow's 8-bit resize (Resample.c) for RGB, the same integer arithmetic: horizontal pass, then vertical pass,
 * 32-bit coefficients with 22 fractional bits, start value 1 << 21, shift by 22, clip to 0..255.
 * Built for ctypes without libc: cc -O2 -shared -fPIC -nostdlib -ffreestanding fastresize.c -o libfastresize.so
 * The coefficients and bounds come from fastresize.py.  NEON on arm64, plain C elsewhere (same results).
 */
#include <stdint.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define BITS 22

static inline uint8_t clip8(int32_t v) {
    v >>= BITS;
    return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
}

/* rows [first, first + rows) of src, `cs` bytes per pixel (3 or 4), to `rows` packed RGB rows of ow pixels */
static void horizontal(const uint8_t *src, long stride, int cs, int first, int rows, uint8_t *out, int ow,
                       const int32_t *kk, const int32_t *bounds, int ksize) {
    for (int y = 0; y < rows; y++) {
        const uint8_t *row = src + (long)(first + y) * stride;
        uint8_t *o = out + (long)y * ow * 3;
        for (int x = 0; x < ow; x++, o += 3) {
            const int32_t *k = kk + (long)x * ksize;
            const uint8_t *p = row + (long)bounds[x * 2] * cs;
            int n = bounds[x * 2 + 1];
#if defined(__aarch64__)
            if (cs == 4) {
                int32x4_t a0 = vdupq_n_s32(1 << (BITS - 1)), a1 = vdupq_n_s32(0), a2 = a1, a3 = a1;
                int t = 0;
                for (; t + 3 < n; t += 4, p += 16) { /* four independent sums: the multiply-adds do not wait for each other */
                    uint16x8_t lo = vmovl_u8(vld1_u8(p)), hi = vmovl_u8(vld1_u8(p + 8));
                    a0 = vmlaq_n_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))), k[t]);
                    a1 = vmlaq_n_s32(a1, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo))), k[t + 1]);
                    a2 = vmlaq_n_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))), k[t + 2]);
                    a3 = vmlaq_n_s32(a3, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi))), k[t + 3]);
                }
                for (; t < n; t++, p += 4) {
                    uint16x8_t w = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(*(const uint32_t *)p)));
                    a0 = vmlaq_n_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w))), k[t]);
                }
                a0 = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
                uint8x8_t r = vqmovn_u16(vcombine_u16(vqmovun_s32(vshrq_n_s32(a0, BITS)), vdup_n_u16(0)));
                uint32_t v = vget_lane_u32(vreinterpret_u32_u8(r), 0);
                o[0] = (uint8_t)v;
                o[1] = (uint8_t)(v >> 8);
                o[2] = (uint8_t)(v >> 16);
                continue;
            }
#endif
            uint32_t s0 = 1u << (BITS - 1), s1 = s0, s2 = s0;
            for (int t = 0; t < n; t++, p += cs) {
                uint32_t c = (uint32_t)k[t];
                s0 += p[0] * c;
                s1 += p[1] * c;
                s2 += p[2] * c;
            }
            o[0] = clip8((int32_t)s0);
            o[1] = clip8((int32_t)s1);
            o[2] = clip8((int32_t)s2);
        }
    }
}

/* `rows` packed rows of `n` bytes (stride `stride`) to oh rows; bounds are relative to row 0 of src */
static void vertical(const uint8_t *src, long stride, long n, uint8_t *out, int oh, const int32_t *kk,
                     const int32_t *bounds, int ksize) {
    for (int y = 0; y < oh; y++) {
        const int32_t *k = kk + (long)y * ksize;
        const uint8_t *p = src + (long)bounds[y * 2] * stride;
        int m = bounds[y * 2 + 1];
        uint8_t *o = out + (long)y * n;
        long i = 0;
#if defined(__aarch64__)
        for (; i + 16 <= n; i += 16) {
            int32x4_t a0 = vdupq_n_s32(1 << (BITS - 1)), a1 = a0, a2 = a0, a3 = a0;
            for (int t = 0; t < m; t++) {
                uint8x16_t v = vld1q_u8(p + (long)t * stride + i);
                uint16x8_t lo = vmovl_u8(vget_low_u8(v)), hi = vmovl_u8(vget_high_u8(v));
                a0 = vmlaq_n_s32(a0, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo))), k[t]);
                a1 = vmlaq_n_s32(a1, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo))), k[t]);
                a2 = vmlaq_n_s32(a2, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi))), k[t]);
                a3 = vmlaq_n_s32(a3, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi))), k[t]);
            }
            uint16x8_t r0 = vcombine_u16(vqmovun_s32(vshrq_n_s32(a0, BITS)), vqmovun_s32(vshrq_n_s32(a1, BITS)));
            uint16x8_t r1 = vcombine_u16(vqmovun_s32(vshrq_n_s32(a2, BITS)), vqmovun_s32(vshrq_n_s32(a3, BITS)));
            vst1q_u8(o + i, vcombine_u8(vqmovn_u16(r0), vqmovn_u16(r1)));
        }
#endif
        for (; i < n; i++) {
            uint32_t s = 1u << (BITS - 1);
            for (int t = 0; t < m; t++) s += p[(long)t * stride + i] * (uint32_t)k[t];
            o[i] = clip8((int32_t)s);
        }
    }
}

/*
 * One resize.  src: sw pixels of cs bytes (3 or 4) per row, stride bytes per row.  dst: oh rows of ow packed RGB pixels.
 * tmp: room for what the first of two passes makes (needed when both run).  hk/hb/hn: horizontal coefficients,
 * bounds (start, count per output pixel) and taps per pixel; vk/vb/vn the same for the vertical pass.  Run the
 * vertical pass first when vfirst; otherwise the rows first..last are the ones it reads and its bounds count from
 * row `first`.  Like Pillow's ImagingResampleInner.
 */
int fastresize_rgb(const uint8_t *src, long stride, int cs, int sw, uint8_t *dst, int ow, int oh, uint8_t *tmp,
                   int first, int last, int need_h, const int32_t *hk, const int32_t *hb, int hn, int need_v,
                   const int32_t *vk, const int32_t *vb, int vn, int vfirst) {
    if (cs != 3 && cs != 4) return 1;
    if (need_h && need_v) {
        if (vfirst) {
            vertical(src, stride, (long)sw * cs, tmp, oh, vk, vb, vn);
            horizontal(tmp, (long)sw * cs, cs, 0, oh, dst, ow, hk, hb, hn);
        } else {
            horizontal(src, stride, cs, first, last - first, tmp, ow, hk, hb, hn);
            vertical(tmp, (long)ow * 3, (long)ow * 3, dst, oh, vk, vb, vn);
        }
    } else if (need_h) {
        horizontal(src, stride, cs, first, oh, dst, ow, hk, hb, hn);
    } else if (need_v && cs == 3) {
        vertical(src, stride, (long)ow * 3, dst, oh, vk, vb, vn);
    } else return 2; /* nothing to do, or a vertical pass alone on rows that are not packed */
    return 0;
}
