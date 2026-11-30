#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "exact_frame_index.h"
#include "cuda_downscale.h"

#include <pdq/cpp/common/pdqhashtypes.h>
#include <pdq/cpp/hashing/bufferhasher.h>
#include <vpdq/cpp/hashing/hasher.h>
#include <vpdq/cpp/hashing/vpdqHashType.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

int hamming_distance(std::string const& a, std::string const& b)
{
    return facebook::pdq::hashing::hammingDistanceStrings(a, b);
}

static std::size_t checked_frame_bytes(std::size_t width, std::size_t height)
{
    constexpr std::size_t min_dimension = 5;
    const auto max_dimension = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (width < min_dimension || height < min_dimension) {
        throw py::value_error("frame width and height must be at least 5 pixels");
    }
    if (width > max_dimension || height > max_dimension || width > max_dimension / height) {
        throw py::value_error("frame dimensions exceed the native hasher limits");
    }
    const auto pixels = width * height;
    if (pixels > std::numeric_limits<std::size_t>::max() / 3U) {
        throw py::value_error("frame dimensions exceed the addressable RGB buffer size");
    }
    return pixels * 3U;
}

std::tuple<py::bytes, int> hash_frame(const py::bytes& img, std::size_t width, std::size_t height)
{
    const auto expected_bytes = checked_frame_bytes(width, height);
    if (static_cast<std::size_t>(py::len(img)) != expected_bytes) {
        throw py::value_error("RGB frame buffer length does not match width * height * 3");
    }

    auto hasher = facebook::vpdq::hashing::FrameBufferHasherFactory::createFrameHasher(
        static_cast<int>(height), static_cast<int>(width));
    facebook::pdq::hashing::Hash256 result{};
    std::string img_str{ img };
    int quality{};
    if (!hasher->hashFrame(reinterpret_cast<unsigned char*>(img_str.data()), result, quality)) {
        throw std::runtime_error("Failed to hash frame buffer");
    }
    return std::make_tuple(result.format(), quality);
}

using facebook::vpdq::hashing::GenericFrame;
using facebook::vpdq::hashing::VideoMetadata;
using facebook::vpdq::hashing::vpdqFeature;
using facebook::vpdq::hashing::VpdqHash;
using facebook::vpdq::hashing::VpdqHasher;

/** @brief String class for video frames. Stores pixels in its buffer which are
 *         used by PDQ for hashing.
 **/
class StringVideoFrame
{
public:
    /** @brief Constructor
     *
     *  @param buffer The pixel buffer used for PDQ hashing
     *  @param frameNumber The frame number in the video.
     **/
    StringVideoFrame(std::string buffer, std::uint64_t frameNumber) : m_buffer(std::move(buffer)), m_frameNumber(frameNumber) {};

    /** @brief Get the frame number.
     *
     *  @return The frame number.
     **/
    std::uint64_t get_frame_number() const
    {
        return m_frameNumber;
    }

    /** @brief Get the pointer to the frame data buffer to be used for hashing.
     *
     *  @return Pointer to the frame data buffer.
     **/
    unsigned char* get_buffer_ptr()
    {
        return reinterpret_cast<unsigned char*>(m_buffer.data());
    }

    std::string m_buffer;
    std::uint64_t m_frameNumber;
};

/// @brief Calculate the number of threads to pass to vpdq.
///
/// HVD allows the user to pass in a negative number for the job count, which means "all but n" cores available
/// on their PC. For example, if they have 8 cores, and they pass in -2 for the job count, then the hasher should
/// use 8 - 2 = 6 threads. This function does this calculation.
static unsigned int fix_negative_thread_count(int thread_count)
{
    // vpdq will determine the thread count if >=0, so just return.
    if (thread_count >= 0) {
        return thread_count;
    }

    auto const num_hardware_threads = std::thread::hardware_concurrency();

    // Some platforms may return 0 for hardware_concurrency(), per the cpp standard.
    // If that occurs, set it to single-threaded.
    if (num_hardware_threads == 0) {
        return 1;
    }

    // If we are subtracting too many, then set it to single-threaded.
    auto const abs_thread_count = std::abs(thread_count);
    if (abs_thread_count >= num_hardware_threads) {
        return 1;
    }

    // Otherwise, use all but n threads.
    return num_hardware_threads - abs_thread_count;
}

class VideoHasher
{
public:
    VideoHasher(float framerate, std::uint32_t width, std::uint32_t height) : VideoHasher{ framerate, width, height, 0 }
    {
    }

    VideoHasher(float framerate, std::uint32_t width, std::uint32_t height, int thread_count)
        : m_frame_bytes{ checked_frame_bytes(width, height) }
        , m_hasher{ fix_negative_thread_count(thread_count), VideoMetadata{ framerate, width, height } }
    {
    }

    void hash_frame(const py::bytes& img)
    {
        if (static_cast<std::size_t>(py::len(img)) != m_frame_bytes) {
            throw py::value_error("RGB frame buffer length does not match video width * height * 3");
        }
        if (m_frame_num > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("video has more frames than the native hash format can represent");
        }
        StringVideoFrame frame{ img, m_frame_num };
        m_hasher.push_back(std::move(frame));
        ++m_frame_num;
    }

    facebook::vpdq::hashing::VpdqHash finish()
    {
        return m_hasher.finish();
    }

    py::tuple finish_with_stats()
    {
        auto hash = m_hasher.finish();
        const auto quality_histogram = m_hasher.quality_histogram();
        const std::vector<std::uint64_t> quality_counts{ quality_histogram.begin(), quality_histogram.end() };
        return py::make_tuple(hash, quality_counts, VpdqHasher<StringVideoFrame>::minimum_quality);
    }

    VideoHasher() = delete;

private:
    std::size_t m_frame_bytes;
    VpdqHasher<StringVideoFrame> m_hasher;
    std::uint64_t m_frame_num{ 0U };
};

namespace hvd_native
{

/**
 * @brief Get the number of matches between two feature vectors
 *
 * @param features1 Features to match
 * @param features2 Features to match
 * @param distanceTolerance Distance tolerance of considering a match. Lower is
 * more similar.
 *
 * @return Number of matches
 */
static std::uint32_t findMatches(const std::string_view features1, const std::string_view features2, const int distanceTolerance)
{
    if (((features1.size() % VpdqHash::bytesPerPdqHash) != 0U) || ((features2.size() % VpdqHash::bytesPerPdqHash) != 0U)) {
        throw std::invalid_argument("packed hashes must be multiples of 32 bytes");
    }

    std::uint32_t matchCnt = 0;
    for (std::size_t i = 0; i < features1.size(); i += VpdqHash::bytesPerPdqHash) {
        const char* const pdqHash1 = features1.data() + i;
        for (std::size_t j = 0; j < features2.size(); j += VpdqHash::bytesPerPdqHash) {
            const char* const pdqHash2 = features2.data() + j;
            if (facebook::pdq::hashing::hammingDistanceSpan(pdqHash1, pdqHash2) < distanceTolerance) {
                ++matchCnt;
                break;
            }
        }
    }
    return matchCnt;
}

int matchHash(const std::string_view qHashes, const std::string_view tHashes, const int distanceTolerance)
{
    if ((qHashes.size() % VpdqHash::bytesPerPdqHash) != 0U || (tHashes.size() % VpdqHash::bytesPerPdqHash) != 0U) {
        throw std::invalid_argument("packed hashes must be multiples of 32 bytes");
    }

    // Avoid divide-by-zero. Also if a video had all hashes filtered out because there were too low quality
    // then the hashes may be empty.
    if (qHashes.empty() || tHashes.empty()) {
        return 0.0;
    }

    // Get count of query in target and target in query
    auto qMatchCnt = findMatches(qHashes, tHashes, distanceTolerance);

    return (qMatchCnt * 100.0) / (qHashes.size() / facebook::vpdq::hashing::VpdqHash::bytesPerPdqHash);
}

int matchHashBytes(const py::bytes& qHashes, const py::bytes& tHashes, const int distanceTolerance)
{
    return matchHash(std::string_view{ qHashes }, std::string_view{ tHashes }, distanceTolerance);
}

int matchHashVpdqHash(const facebook::vpdq::hashing::VpdqHash& qHashes, const facebook::vpdq::hashing::VpdqHash& tHashes,
                      const int distanceTolerance)
{
    return matchHash(std::string_view{ qHashes.pdqHashes }, std::string_view{ tHashes.pdqHashes }, distanceTolerance);
}

} // namespace hvd_native

PYBIND11_MODULE(_native, m)
{
    m.doc() = "Bundled native hashing and exact-search algorithms for Hydrus Video Deduplicator.";
    m.attr("__source_commit__") = "1851cfbf4a59926b9b5e7f4fe7793effc668db9e";

    // Expose the types here to improve pybind11 Python stub generation.
    // If this is removed there will be a warning about it.
    // See https://pybind11.readthedocs.io/en/latest/advanced/misc.html#avoiding-cpp-types-in-docstrings
    auto vpdqHash = py::class_<facebook::vpdq::hashing::VpdqHash>(m, "VpdqHash");
    auto pdqHash = py::class_<facebook::pdq::hashing::Hash256>(m, "PdqHash256");

    py::class_<VideoHasher>(m, "VideoHasher")
        .def(py::init<float, std::uint32_t, std::uint32_t>())
        .def(py::init<float, std::uint32_t, std::uint32_t, int>())
        .def("finish", &VideoHasher::finish)
        .def("finish_with_stats", &VideoHasher::finish_with_stats)
        .def("hash_frame", &VideoHasher::hash_frame);

    py::class_<facebook::vpdq::hashing::vpdqFeature>(m, "vpdqFeature")
        .def(py::init<>())
        .def_readonly("pdqHash", &vpdqFeature::pdqHash)
        .def("from_str", &vpdqFeature::from_str)
        .def("to_string", &vpdqFeature::to_string)
        .def("get_hash", &vpdqFeature::get_hash)
        .def("__str__", &vpdqFeature::to_string)
        .def("__repr__", &vpdqFeature::to_string);

    vpdqHash.def(py::init<>())
        .def_readonly("pdqHashes", &facebook::vpdq::hashing::VpdqHash::pdqHashes)
        .def("__str__", &facebook::vpdq::hashing::VpdqHash::to_string)
        .def("__repr__", &facebook::vpdq::hashing::VpdqHash::to_string)
        .def("__len__", &facebook::vpdq::hashing::VpdqHash::getHashCount)
        .def("__eq__", &facebook::vpdq::hashing::VpdqHash::operator==)
        .def("__ne__", &facebook::vpdq::hashing::VpdqHash::operator!=)
        .def("from_bytes", &facebook::vpdq::hashing::VpdqHash::from_bytes)
        .def_property(
            "bytes", [](const facebook::vpdq::hashing::VpdqHash& s) -> py::bytes { return py::bytes(s.pdqHashes); },
            [](facebook::vpdq::hashing::VpdqHash& s, py::bytes b) { s.set_bytes(b.cast<std::string>()); })
        .def("from_string", &facebook::vpdq::hashing::VpdqHash::from_string)
        .def("empty", &facebook::vpdq::hashing::VpdqHash::empty)
        .def_readonly_static("bytesPerPdqHash", &facebook::vpdq::hashing::VpdqHash::bytesPerPdqHash);

    pdqHash
        .def(py::init<>())
        .def("fromHexString", &facebook::pdq::hashing::Hash256::fromHexString)
        .def("toHexString", &facebook::pdq::hashing::Hash256::toHexString)
        .def("hammingDistanceLE", &facebook::pdq::hashing::Hash256::hammingDistanceLE)
        .def("__str__", &facebook::pdq::hashing::Hash256::toHexString)
        .def("__repr__", &facebook::pdq::hashing::Hash256::toHexString)
        .def_readonly_static("HASH256_HEX_NUM_NYBBLES", &facebook::pdq::hashing::Hash256::HASH256_HEX_NUM_NYBBLES);

    py::class_<hvd_native::ExactFrameIndex>(m, "ExactFrameIndex")
        .def(py::init<>())
        .def("add", [](hvd_native::ExactFrameIndex& index, std::uint64_t id, const py::bytes& packed) {
            std::string_view view{packed};py::gil_scoped_release release;index.add(id,view);
        }, py::arg("collection_id"), py::arg("packed_hashes"))
        .def("seal", &hvd_native::ExactFrameIndex::seal, py::call_guard<py::gil_scoped_release>())
        .def("search", [](hvd_native::ExactFrameIndex& index, const py::bytes& query, int threshold, int workers) {
            std::string_view view{query};py::gil_scoped_release release;return index.search(view,threshold,workers);
        }, py::arg("query_hashes"), py::arg("threshold")=50, py::arg("workers")=1)
        .def("parallel_stats", &hvd_native::ExactFrameIndex::parallel_stats)
        .def("release_search_scratch", &hvd_native::ExactFrameIndex::release_search_scratch, py::call_guard<py::gil_scoped_release>())
        .def("progress", &hvd_native::ExactFrameIndex::progress)
        .def("cancel", &hvd_native::ExactFrameIndex::cancel)
        .def("storage_stats", &hvd_native::ExactFrameIndex::storage_stats)
        .def("stats", &hvd_native::ExactFrameIndex::stats);

    m.def("matchHashBytes", &hvd_native::matchHashBytes, "Calculate the similarity between two VPDQ hashes (raw bytes).");
    m.def("matchHash", &hvd_native::matchHashVpdqHash, "Calculate the similarity between two VPDQ hashes.");
    m.def("hamming_distance", &hamming_distance, "Calculate the hamming distance between two PDQ hashes.");
    m.def("hammingDistanceStrings", &facebook::pdq::hashing::hammingDistanceStrings,
          "Calculate the hamming distance between two PDQ hashes.");
    m.def("hash_frame", &hash_frame, "hash a frame");
    m.def("cuda_hashing_available", [](const std::string& ptx_path) {
        bool available{};
        {
            py::gil_scoped_release release;
            available = hvd_native::cuda_hashing_available(ptx_path);
        }
        return available;
    });
    m.def("cuda_hashing_warmup_async", &hvd_native::cuda_hashing_warmup_async);
    m.def("cuda_hashing_ready", &hvd_native::cuda_hashing_ready);
    m.def("cuda_hashing_error", [](const std::string& ptx_path) {
        std::string error;
        {
            py::gil_scoped_release release;
            error = hvd_native::cuda_hashing_error(ptx_path);
        }
        return error;
    });
    m.def("hash_nv12_cuda", [](std::uint64_t y, std::uint64_t uv, int pitch_y, int pitch_uv,
        int width, int height, int matrix, bool full_range, int chroma_location, const std::string& ptx_path) {
        std::array<unsigned char, 36> result{};
        {
            py::gil_scoped_release release;
            result = hvd_native::cuda_hash_nv12(y, uv, pitch_y, pitch_uv, width, height, matrix, full_range, chroma_location, ptx_path);
        }
        unsigned int quality{};
        std::memcpy(&quality, result.data() + 32, sizeof(quality));
        return py::make_tuple(py::bytes(reinterpret_cast<const char*>(result.data()), 32), quality);
    });
    m.def("hash_frames_cuda", [](const std::vector<py::bytes>& images, const std::string& ptx_path) {
        constexpr std::size_t rgb_bytes_per_frame = 512U * 512U * 3U;
        std::string packed_rgb;
        packed_rgb.reserve(images.size() * rgb_bytes_per_frame);
        for (const auto& image : images) {
            char* image_data = nullptr;
            Py_ssize_t image_size = 0;
            if (PyBytes_AsStringAndSize(image.ptr(), &image_data, &image_size) < 0) {
                throw py::error_already_set();
            }
            if (static_cast<std::size_t>(image_size) != rgb_bytes_per_frame) {
                throw py::value_error("CUDA frame buffer length does not match 512 * 512 * 3");
            }
            packed_rgb.append(image_data, static_cast<std::size_t>(image_size));
        }

        std::vector<std::pair<std::string, int>> hashes;
        {
            py::gil_scoped_release release;
            auto downscaled = hvd_native::cuda_downscale_frames(
                reinterpret_cast<const unsigned char*>(packed_rgb.data()), images.size(), ptx_path);
            constexpr std::size_t pixels_per_frame = 64U * 64U;
            hashes.reserve(images.size());
            for (std::size_t i = 0; i < images.size(); ++i) {
                std::array<float, pixels_per_frame> scratch{};
                std::array<float, pixels_per_frame> image64{};
                std::array<float, 16U * 64U> image16x64{};
                std::array<float, 16U * 16U> image16{};
                facebook::pdq::hashing::Hash256 hash{};
                int quality{};
                facebook::pdq::hashing::pdqHash256FromFloatLuma(
                    const_cast<float*>(downscaled.data() + i * pixels_per_frame),
                    scratch.data(), 64, 64,
                    reinterpret_cast<float (*)[64]>(image64.data()),
                    reinterpret_cast<float (*)[64]>(image16x64.data()),
                    reinterpret_cast<float (*)[16]>(image16.data()),
                    hash, quality);
                hashes.emplace_back(
                    std::string(reinterpret_cast<const char*>(hash.w), sizeof(hash.w)), quality);
            }
        }

        py::list results;
        for (const auto& [hash, quality] : hashes) {
            results.append(py::make_tuple(py::bytes(hash), quality));
        }
        return results;
    }, py::arg("images"), py::arg("ptx_path"));
}
