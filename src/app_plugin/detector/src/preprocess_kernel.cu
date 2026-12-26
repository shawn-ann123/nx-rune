#include <cuda_runtime.h>

#include <cstdint>

namespace
{
__global__ void letterbox_bgr_to_rgb_chw_kernel(
    const std::uint8_t *__restrict__ src,
    int src_w,
    int src_h,
    int src_step_bytes,
    float *__restrict__ dst,
    int dst_w,
    int dst_h,
    int pad_x,
    int pad_y,
    int resized_w,
    int resized_h,
    float inv_scale_x,
    float inv_scale_y,
    float pad_value)
{
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dst_w || dy >= dst_h)
        return;

    const std::size_t plane_size = static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h);
    const std::size_t out_idx = static_cast<std::size_t>(dy) * static_cast<std::size_t>(dst_w) +
                                static_cast<std::size_t>(dx);

    const int rx = dx - pad_x;
    const int ry = dy - pad_y;
    if (rx < 0 || ry < 0 || rx >= resized_w || ry >= resized_h)
    {
        dst[out_idx] = pad_value;
        dst[plane_size + out_idx] = pad_value;
        dst[2 * plane_size + out_idx] = pad_value;
        return;
    }

    // Match cv::resize INTER_LINEAR coordinate mapping: (d + 0.5) * (src / resized) - 0.5
    float fx = (static_cast<float>(rx) + 0.5F) * inv_scale_x - 0.5F;
    float fy = (static_cast<float>(ry) + 0.5F) * inv_scale_y - 0.5F;
    if (fx < 0.0F) fx = 0.0F;
    if (fy < 0.0F) fy = 0.0F;
    const float max_x = static_cast<float>(src_w - 1);
    const float max_y = static_cast<float>(src_h - 1);
    if (fx > max_x) fx = max_x;
    if (fy > max_y) fy = max_y;

    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;
    const int y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;
    const float wx = fx - static_cast<float>(x0);
    const float wy = fy - static_cast<float>(y0);
    const float w00 = (1.0F - wx) * (1.0F - wy);
    const float w01 = wx * (1.0F - wy);
    const float w10 = (1.0F - wx) * wy;
    const float w11 = wx * wy;

    const std::uint8_t *row0 = src + static_cast<std::size_t>(y0) * static_cast<std::size_t>(src_step_bytes);
    const std::uint8_t *row1 = src + static_cast<std::size_t>(y1) * static_cast<std::size_t>(src_step_bytes);
    const std::uint8_t *p00 = row0 + x0 * 3;
    const std::uint8_t *p01 = row0 + x1 * 3;
    const std::uint8_t *p10 = row1 + x0 * 3;
    const std::uint8_t *p11 = row1 + x1 * 3;

    constexpr float kInv255 = 1.0F / 255.0F;
    // Source is BGR NHWC, destination is RGB NCHW in [0, 1].
    const float b = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * kInv255;
    const float g = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * kInv255;
    const float r = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * kInv255;

    dst[out_idx] = r;
    dst[plane_size + out_idx] = g;
    dst[2 * plane_size + out_idx] = b;
}
} // namespace

extern "C" cudaError_t launch_letterbox_bgr_to_rgb_chw(
    const std::uint8_t *src_device,
    int src_w,
    int src_h,
    int src_step_bytes,
    float *dst_device,
    int dst_w,
    int dst_h,
    int pad_x,
    int pad_y,
    int resized_w,
    int resized_h,
    cudaStream_t stream)
{
    const float inv_scale_x = static_cast<float>(src_w) / static_cast<float>(resized_w);
    const float inv_scale_y = static_cast<float>(src_h) / static_cast<float>(resized_h);
    constexpr float kPadValue = 114.0F / 255.0F;

    const dim3 block(16, 16);
    const dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
    letterbox_bgr_to_rgb_chw_kernel<<<grid, block, 0, stream>>>(
        src_device,
        src_w,
        src_h,
        src_step_bytes,
        dst_device,
        dst_w,
        dst_h,
        pad_x,
        pad_y,
        resized_w,
        resized_h,
        inv_scale_x,
        inv_scale_y,
        kPadValue);
    return cudaGetLastError();
}
