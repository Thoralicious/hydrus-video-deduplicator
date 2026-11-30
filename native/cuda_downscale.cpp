#include "cuda_downscale.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <array>
#include <cstdint>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define HVD_CUDA_CALL __stdcall
#else
#include <dlfcn.h>
#define HVD_CUDA_CALL
#endif

namespace hvd_native {
namespace {

using CuResult = int;
using CuDevice = int;
using CuContext = void*;
using CuModule = void*;
using CuFunction = void*;
using CuDevicePtr = unsigned long long;
using CuStream = void*;

constexpr int kFrameWidth = 512;
constexpr int kFrameHeight = 512;
constexpr int kOutputDimension = 64;
constexpr int kPixelsPerFrame = kFrameWidth * kFrameHeight;
constexpr std::size_t kRgbBytesPerFrame = static_cast<std::size_t>(kPixelsPerFrame) * 3;
constexpr std::size_t kLumaBytesPerFrame = static_cast<std::size_t>(kPixelsPerFrame) * sizeof(float);
constexpr std::size_t kOutputBytesPerFrame = static_cast<std::size_t>(kOutputDimension) * kOutputDimension * sizeof(float);
constexpr int kMaximumBatchSize = 16;

class Driver {
public:
    Driver()
    {
#if defined(_WIN32)
        m_library = LoadLibraryW(L"nvcuda.dll");
#else
        m_library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
        if (m_library == nullptr) {
            throw std::runtime_error("NVIDIA CUDA driver library was not found");
        }

        try {
            load_functions();
            check(m_init(0), "cuInit");
        } catch (...) {
            close_library();
            throw;
        }
    }

    ~Driver()
    {
        close_library();
    }

    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;

    CuResult (HVD_CUDA_CALL *m_init)(unsigned int) = nullptr;
    CuResult (HVD_CUDA_CALL *m_device_get_count)(int*) = nullptr;
    CuResult (HVD_CUDA_CALL *m_device_get)(CuDevice*, int) = nullptr;
    CuResult (HVD_CUDA_CALL *m_primary_state)(CuDevice, unsigned int*, int*) = nullptr;
    CuResult (HVD_CUDA_CALL *m_primary_flags)(CuDevice, unsigned int) = nullptr;
    CuResult (HVD_CUDA_CALL *m_primary_retain)(CuContext*, CuDevice) = nullptr;
    CuResult (HVD_CUDA_CALL *m_primary_release)(CuDevice) = nullptr;
    CuResult (HVD_CUDA_CALL *m_pointer_attribute)(void*, int, CuDevicePtr) = nullptr;
    CuResult (HVD_CUDA_CALL *m_context_push)(CuContext) = nullptr;
    CuResult (HVD_CUDA_CALL *m_context_pop)(CuContext*) = nullptr;
    CuResult (HVD_CUDA_CALL *m_module_load_data)(CuModule*, const void*) = nullptr;
    CuResult (HVD_CUDA_CALL *m_module_unload)(CuModule) = nullptr;
    CuResult (HVD_CUDA_CALL *m_module_get_function)(CuFunction*, CuModule, const char*) = nullptr;
    CuResult (HVD_CUDA_CALL *m_memory_allocate)(CuDevicePtr*, std::size_t) = nullptr;
    CuResult (HVD_CUDA_CALL *m_memory_free)(CuDevicePtr) = nullptr;
    CuResult (HVD_CUDA_CALL *m_copy_host_to_device)(CuDevicePtr, const void*, std::size_t) = nullptr;
    CuResult (HVD_CUDA_CALL *m_copy_device_to_host)(void*, CuDevicePtr, std::size_t) = nullptr;
    CuResult (HVD_CUDA_CALL *m_launch_kernel)(CuFunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                unsigned int, CuStream, void**, void**) = nullptr;
    CuResult (HVD_CUDA_CALL *m_context_synchronize)() = nullptr;

    void check(CuResult result, const char* operation)
    {
        if (result != 0) {
            throw std::runtime_error(std::string(operation) + " failed with CUDA driver error " + std::to_string(result));
        }
    }

private:
    void* m_library = nullptr;

    template <typename Function>
    Function load_symbol(const char* name)
    {
#if defined(_WIN32)
        auto const symbol = GetProcAddress(static_cast<HMODULE>(m_library), name);
#else
        auto const symbol = dlsym(m_library, name);
#endif
        if (symbol == nullptr) {
            throw std::runtime_error(std::string("NVIDIA driver is missing ") + name);
        }
        return reinterpret_cast<Function>(symbol);
    }

    void load_functions()
    {
        m_init = load_symbol<decltype(m_init)>("cuInit");
        m_device_get_count = load_symbol<decltype(m_device_get_count)>("cuDeviceGetCount");
        m_device_get = load_symbol<decltype(m_device_get)>("cuDeviceGet");
        m_primary_state = load_symbol<decltype(m_primary_state)>("cuDevicePrimaryCtxGetState");
        m_primary_flags = load_symbol<decltype(m_primary_flags)>("cuDevicePrimaryCtxSetFlags_v2");
        m_primary_retain = load_symbol<decltype(m_primary_retain)>("cuDevicePrimaryCtxRetain");
        m_primary_release = load_symbol<decltype(m_primary_release)>("cuDevicePrimaryCtxRelease_v2");
        m_pointer_attribute = load_symbol<decltype(m_pointer_attribute)>("cuPointerGetAttribute");
        m_context_push = load_symbol<decltype(m_context_push)>("cuCtxPushCurrent_v2");
        m_context_pop = load_symbol<decltype(m_context_pop)>("cuCtxPopCurrent_v2");
        m_module_load_data = load_symbol<decltype(m_module_load_data)>("cuModuleLoadData");
        m_module_unload = load_symbol<decltype(m_module_unload)>("cuModuleUnload");
        m_module_get_function = load_symbol<decltype(m_module_get_function)>("cuModuleGetFunction");
        m_memory_allocate = load_symbol<decltype(m_memory_allocate)>("cuMemAlloc_v2");
        m_memory_free = load_symbol<decltype(m_memory_free)>("cuMemFree_v2");
        m_copy_host_to_device = load_symbol<decltype(m_copy_host_to_device)>("cuMemcpyHtoD_v2");
        m_copy_device_to_host = load_symbol<decltype(m_copy_device_to_host)>("cuMemcpyDtoH_v2");
        m_launch_kernel = load_symbol<decltype(m_launch_kernel)>("cuLaunchKernel");
        m_context_synchronize = load_symbol<decltype(m_context_synchronize)>("cuCtxSynchronize");
    }

    void close_library()
    {
        if (m_library == nullptr) {
            return;
        }
#if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(m_library));
#else
        dlclose(m_library);
#endif
        m_library = nullptr;
    }
};

} // namespace

class CudaDownscaler::Impl {
public:
    explicit Impl(const std::string& ptx_path) : m_driver()
    {
        try {
            std::ifstream ptx_file(ptx_path, std::ios::binary);
            if (!ptx_file) {
                throw std::runtime_error("CUDA kernel PTX file was not found: " + ptx_path);
            }
            std::string ptx{std::istreambuf_iterator<char>(ptx_file), std::istreambuf_iterator<char>()};
            ptx.push_back('\0');

            int device_count = 0;
            m_driver.check(m_driver.m_device_get_count(&device_count), "cuDeviceGetCount");
            if (device_count == 0) {
                throw std::runtime_error("No NVIDIA CUDA device is available");
            }
            CuDevice device{};
            m_driver.check(m_driver.m_device_get(&device, 0), "cuDeviceGet");
            unsigned int context_flags{};
            int context_active{};
            m_driver.check(m_driver.m_primary_state(device, &context_flags, &context_active), "cuDevicePrimaryCtxGetState");
            // FFmpeg's CUDA hardware device requests blocking synchronization.
            if (!context_active)
                m_driver.check(m_driver.m_primary_flags(device, 4), "cuDevicePrimaryCtxSetFlags");
            m_driver.check(m_driver.m_primary_retain(&m_context, device), "cuDevicePrimaryCtxRetain");
            {
                ContextGuard context_guard(m_driver, m_context);
                m_driver.check(m_driver.m_module_load_data(&m_module, ptx.data()), "cuModuleLoadData");
                m_driver.check(m_driver.m_module_get_function(&m_luma_rgb, m_module, "luma_rgb"), "cuModuleGetFunction(luma_rgb)");
                m_driver.check(m_driver.m_module_get_function(&m_box_rows, m_module, "box_rows"), "cuModuleGetFunction(box_rows)");
                m_driver.check(m_driver.m_module_get_function(&m_box_columns, m_module, "box_columns"), "cuModuleGetFunction(box_columns)");
                m_driver.check(m_driver.m_module_get_function(&m_decimate, m_module, "decimate_64"), "cuModuleGetFunction(decimate_64)");

                m_driver.check(m_driver.m_module_get_function(&m_nv12, m_module, "nv12_luma"), "nv12_luma");
                m_driver.check(m_driver.m_module_get_function(&m_dct_rows, m_module, "pdq_dct_rows"), "pdq_dct_rows");
                m_driver.check(m_driver.m_module_get_function(&m_finish, m_module, "pdq_finish"), "pdq_finish");
                m_driver.check(m_driver.m_memory_allocate(&m_weights, 1024 * sizeof(float)), "cuMemAlloc(weights)");
                m_driver.check(m_driver.m_memory_allocate(&m_dct, 1024 * sizeof(float)), "cuMemAlloc(dct)");
                m_driver.check(m_driver.m_memory_allocate(&m_hash, 36), "cuMemAlloc(hash)");
                std::array<float, 1024> weights{};
                const float scale = std::sqrt(2.0 / 64.0);
                for (int i = 0; i < 16; ++i)
                    for (int j = 0; j < 64; ++j)
                        weights[i * 64 + j] = scale * std::cos((3.14159265358979323846 / 128.0) * (i + 1) * (2 * j + 1));
                m_driver.check(m_driver.m_copy_host_to_device(m_weights, weights.data(), sizeof(weights)), "cuMemcpyHtoD(weights)");
                m_driver.check(m_driver.m_memory_allocate(&m_rgb, kMaximumBatchSize * kRgbBytesPerFrame), "cuMemAlloc(rgb)");
                m_driver.check(m_driver.m_memory_allocate(&m_luma_a, kMaximumBatchSize * kLumaBytesPerFrame), "cuMemAlloc(luma_a)");
                m_driver.check(m_driver.m_memory_allocate(&m_luma_b, kMaximumBatchSize * kLumaBytesPerFrame), "cuMemAlloc(luma_b)");
                m_driver.check(m_driver.m_memory_allocate(&m_output, kMaximumBatchSize * kOutputBytesPerFrame), "cuMemAlloc(output)");
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~Impl()
    {
        cleanup();
    }

    std::vector<float> downscale_frames(const unsigned char* packed_rgb, std::size_t frame_count)
    {
        if (packed_rgb == nullptr || frame_count == 0 || frame_count > kMaximumBatchSize) {
            throw std::invalid_argument("CUDA batch must contain between 1 and 16 valid frames");
        }

        ContextGuard current_context(m_driver, m_context);
        const auto input_bytes = frame_count * kRgbBytesPerFrame;
        m_driver.check(m_driver.m_copy_host_to_device(m_rgb, packed_rgb, input_bytes), "cuMemcpyHtoD(rgb)");
        int frame_count_int = static_cast<int>(frame_count);
        int pixel_count = frame_count_int * kPixelsPerFrame;
        auto rgb = m_rgb;
        auto luma_a = m_luma_a;
        auto luma_b = m_luma_b;
        void* luma_arguments[] = {&rgb, &luma_a, &pixel_count};
        launch(m_luma_rgb, (pixel_count + 255) / 256, 256, luma_arguments);

        const int line_count = frame_count_int * kFrameHeight;
        void* row_arguments[] = {&luma_a, &luma_b, &frame_count_int};
        launch(m_box_rows, (line_count + 127) / 128, 128, row_arguments);
        void* column_arguments[] = {&luma_b, &luma_a, &frame_count_int};
        launch(m_box_columns, (line_count + 127) / 128, 128, column_arguments);
        row_arguments[0] = &luma_a;
        row_arguments[1] = &luma_b;
        launch(m_box_rows, (line_count + 127) / 128, 128, row_arguments);
        column_arguments[0] = &luma_b;
        column_arguments[1] = &luma_a;
        launch(m_box_columns, (line_count + 127) / 128, 128, column_arguments);

        auto output = m_output;
        void* decimate_arguments[] = {&luma_a, &output, &frame_count_int};
        const int output_count = frame_count_int * kOutputDimension * kOutputDimension;
        launch(m_decimate, (output_count + 255) / 256, 256, decimate_arguments);
        m_driver.check(m_driver.m_context_synchronize(), "cuCtxSynchronize");

        std::vector<float> downscaled(frame_count * kOutputDimension * kOutputDimension);
        m_driver.check(m_driver.m_copy_device_to_host(downscaled.data(), m_output, downscaled.size() * sizeof(float)), "cuMemcpyDtoH(output)");
        return downscaled;
    }

    std::array<unsigned char, 36> hash_nv12(std::uint64_t y, std::uint64_t uv, int pitch_y, int pitch_uv,
                                          int width, int height, int matrix, bool full_range, int chroma_location)
    {
        if (chroma_location < 0 || chroma_location > 6)
            throw std::invalid_argument("Unsupported chroma location");
        if (!y || !uv || width < 2 || height < 2 || (width & 1) || (height & 1) ||
            pitch_y < width || pitch_uv < width || (matrix != 1 && matrix != 5 && matrix != 6 && matrix != 2))
            throw std::invalid_argument("Unsupported NV12 frame geometry or color matrix");
        ContextGuard guard(m_driver, m_context);
        CuContext owner{};
        m_driver.check(m_driver.m_pointer_attribute(&owner, 1, y), "cuPointerGetAttribute(Y)");
        if (owner != m_context) throw std::invalid_argument("NVDEC must use CUDA device 0 primary context");
        m_driver.check(m_driver.m_pointer_attribute(&owner, 1, uv), "cuPointerGetAttribute(UV)");
        if (owner != m_context) throw std::invalid_argument("NVDEC planes have different CUDA contexts");
        // PyAV's mapped decode output is ready before it yields the frame. The synchronous
        // result below keeps its surfaces alive until every consumer kernel has finished.
        int range = full_range ? 1 : 0;
        void* input[] = {&y, &uv, &pitch_y, &pitch_uv, &width, &height, &matrix, &range, &chroma_location, &m_luma_a};
        launch(m_nv12, 1024, 256, input);
        int count = 1;
        void* rows[] = {&m_luma_a, &m_luma_b, &count};
        void* columns[] = {&m_luma_b, &m_luma_a, &count};
        for (int pass = 0; pass < 2; ++pass) {
            launch(m_box_rows, 4, 128, rows);
            launch(m_box_columns, 4, 128, columns);
        }
        void* decimate[] = {&m_luma_a, &m_output, &count};
        launch(m_decimate, 16, 256, decimate);
        void* dct[] = {&m_output, &m_weights, &m_dct};
        launch(m_dct_rows, 4, 256, dct);
        void* finish[] = {&m_output, &m_weights, &m_dct, &m_hash};
        launch(m_finish, 1, 256, finish);
        std::array<unsigned char, 36> result{};
        m_driver.check(m_driver.m_copy_device_to_host(result.data(), m_hash, result.size()), "cuMemcpyDtoH(hash)");
        return result;
    }

private:
    class ContextGuard {
    public:
        ContextGuard(Driver& driver, CuContext context) : m_driver(driver)
        {
            m_driver.check(m_driver.m_context_push(context), "cuCtxPushCurrent");
        }
        ~ContextGuard()
        {
            CuContext context{};
            m_driver.m_context_pop(&context);
        }
        ContextGuard(const ContextGuard&) = delete;
        ContextGuard& operator=(const ContextGuard&) = delete;
    private:
        Driver& m_driver;
    };

    Driver m_driver;
    CuContext m_context = nullptr;
    CuModule m_module = nullptr;
    CuFunction m_nv12 = nullptr;
    CuFunction m_dct_rows = nullptr;
    CuFunction m_finish = nullptr;
    CuDevicePtr m_weights = 0, m_dct = 0, m_hash = 0;
    CuFunction m_luma_rgb = nullptr;
    CuFunction m_box_rows = nullptr;
    CuFunction m_box_columns = nullptr;
    CuFunction m_decimate = nullptr;
    CuDevicePtr m_rgb = 0;
    CuDevicePtr m_luma_a = 0;
    CuDevicePtr m_luma_b = 0;
    CuDevicePtr m_output = 0;

    void launch(CuFunction function, int grid_x, int block_x, void** arguments)
    {
        m_driver.check(m_driver.m_launch_kernel(function, static_cast<unsigned int>(grid_x), 1, 1,
                                                static_cast<unsigned int>(block_x), 1, 1, 0, nullptr, arguments, nullptr),
                       "cuLaunchKernel");
    }

    void cleanup() noexcept
    {
        if (m_context != nullptr) {
            if (m_driver.m_context_push != nullptr && m_driver.m_context_push(m_context) == 0) {
                if (m_hash != 0) m_driver.m_memory_free(m_hash);
                if (m_dct != 0) m_driver.m_memory_free(m_dct);
                if (m_weights != 0) m_driver.m_memory_free(m_weights);
                if (m_output != 0) m_driver.m_memory_free(m_output);
                if (m_luma_b != 0) m_driver.m_memory_free(m_luma_b);
                if (m_luma_a != 0) m_driver.m_memory_free(m_luma_a);
                if (m_rgb != 0) m_driver.m_memory_free(m_rgb);
                if (m_module != nullptr) m_driver.m_module_unload(m_module);
                CuContext current{};
                m_driver.m_context_pop(&current);
                m_driver.m_primary_release(0);
            }
            m_context = nullptr;
        }
        m_module = nullptr;
        m_rgb = 0;
        m_luma_a = 0;
        m_luma_b = 0;
        m_output = 0;
    }
};

CudaDownscaler::CudaDownscaler(const std::string& ptx_path) : m_impl(new Impl(ptx_path))
{
}

CudaDownscaler::~CudaDownscaler()
{
    delete m_impl;
}

std::vector<float> CudaDownscaler::downscale_frames(const unsigned char* packed_rgb, std::size_t frame_count)
{
    return m_impl->downscale_frames(packed_rgb, frame_count);
}

std::array<unsigned char, 36> CudaDownscaler::hash_nv12(std::uint64_t y, std::uint64_t uv,
    int pitch_y, int pitch_uv, int width, int height, int matrix, bool full_range, int chroma_location)
{
    return m_impl->hash_nv12(y, uv, pitch_y, pitch_uv, width, height, matrix, full_range, chroma_location);
}

namespace {
std::mutex g_cuda_mutex;
std::unique_ptr<CudaDownscaler> g_cuda_downscaler;
std::string g_cuda_error;
std::future<std::unique_ptr<CudaDownscaler>> g_cuda_initialization;
bool g_cuda_initialization_attempted = false;

bool finish_cuda_initialization(bool wait)
{
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    if (g_cuda_downscaler != nullptr) {
        return true;
    }
    if (!g_cuda_initialization.valid()) {
        return false;
    }
    if (wait) {
        g_cuda_initialization.wait();
    } else if (g_cuda_initialization.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return false;
    }

    try {
        g_cuda_downscaler = g_cuda_initialization.get();
    } catch (const std::exception& error) {
        g_cuda_error = error.what();
    } catch (...) {
        g_cuda_error = "Unknown failure while initializing NVIDIA GPU hashing";
    }
    return g_cuda_downscaler != nullptr;
}
} // namespace

void cuda_hashing_warmup_async(const std::string& ptx_path) noexcept
{
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    if (g_cuda_initialization_attempted) {
        return;
    }
    g_cuda_initialization_attempted = true;
    try {
        g_cuda_initialization = std::async(std::launch::async, [ptx_path] {
            return std::make_unique<CudaDownscaler>(ptx_path);
        });
    } catch (const std::exception& error) {
        g_cuda_error = error.what();
    } catch (...) {
        g_cuda_error = "Unknown failure while starting NVIDIA GPU hashing";
    }
}

bool cuda_hashing_ready() noexcept
{
    try {
        return finish_cuda_initialization(false);
    } catch (...) {
        return false;
    }
}

bool cuda_hashing_available(const std::string& ptx_path) noexcept
{
    cuda_hashing_warmup_async(ptx_path);
    try {
        return finish_cuda_initialization(true);
    } catch (...) {
        return false;
    }
}

std::string cuda_hashing_error(const std::string& ptx_path) noexcept
{
    cuda_hashing_available(ptx_path);
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    return g_cuda_error;
}

std::vector<float> cuda_downscale_frames(const unsigned char* packed_rgb, std::size_t frame_count, const std::string& ptx_path)
{
    if (!cuda_hashing_available(ptx_path)) {
        throw std::runtime_error("NVIDIA GPU hashing is unavailable: " + cuda_hashing_error(ptx_path));
    }
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    return g_cuda_downscaler->downscale_frames(packed_rgb, frame_count);
}

std::array<unsigned char, 36> cuda_hash_nv12(std::uint64_t y, std::uint64_t uv, int pitch_y, int pitch_uv,
    int width, int height, int matrix, bool full_range, int chroma_location, const std::string& ptx_path)
{
    if (!cuda_hashing_available(ptx_path))
        throw std::runtime_error("NVIDIA GPU hashing is unavailable: " + cuda_hashing_error(ptx_path));
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    return g_cuda_downscaler->hash_nv12(y, uv, pitch_y, pitch_uv, width, height, matrix, full_range, chroma_location);
}

} // namespace hvd_native


