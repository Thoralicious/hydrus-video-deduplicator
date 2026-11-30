#pragma once

#include <cstddef>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hvd_native {

class CudaDownscaler {
public:
    explicit CudaDownscaler(const std::string& ptx_path);
    ~CudaDownscaler();

    CudaDownscaler(const CudaDownscaler&) = delete;
    CudaDownscaler& operator=(const CudaDownscaler&) = delete;

    std::vector<float> downscale_frames(const unsigned char* packed_rgb, std::size_t frame_count);
    std::array<unsigned char, 36> hash_nv12(std::uint64_t y, std::uint64_t uv, int pitch_y, int pitch_uv,
                                          int width, int height, int matrix, bool full_range, int chroma_location);

private:
    class Impl;
    Impl* m_impl;
};

void cuda_hashing_warmup_async(const std::string& ptx_path) noexcept;
bool cuda_hashing_ready() noexcept;
bool cuda_hashing_available(const std::string& ptx_path) noexcept;
std::string cuda_hashing_error(const std::string& ptx_path) noexcept;
std::vector<float> cuda_downscale_frames(const unsigned char* packed_rgb, std::size_t frame_count, const std::string& ptx_path);
std::array<unsigned char, 36> cuda_hash_nv12(std::uint64_t y, std::uint64_t uv, int pitch_y, int pitch_uv,
    int width, int height, int matrix, bool full_range, int chroma_location, const std::string& ptx_path);

} // namespace hvd_native
