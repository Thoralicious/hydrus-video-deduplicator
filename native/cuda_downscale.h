#pragma once

#include <cstddef>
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

private:
    class Impl;
    Impl* m_impl;
};

void cuda_hashing_warmup_async(const std::string& ptx_path) noexcept;
bool cuda_hashing_ready() noexcept;
bool cuda_hashing_available(const std::string& ptx_path) noexcept;
std::string cuda_hashing_error(const std::string& ptx_path) noexcept;
std::vector<float> cuda_downscale_frames(const unsigned char* packed_rgb, std::size_t frame_count, const std::string& ptx_path);

} // namespace hvd_native
