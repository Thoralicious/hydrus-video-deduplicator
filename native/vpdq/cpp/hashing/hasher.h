// ================================================================
// Copyright (c) Meta Platforms, Inc. and affiliates.
// ================================================================

#ifndef HASHER_H
#define HASHER_H

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include <vpdq/cpp/hashing/bufferhasher.h>
#include <vpdq/cpp/hashing/vpdqHashType.h>

namespace facebook {
namespace vpdq {
namespace hashing {

/** @brief Generic class for video frames. Stores pixels in its buffer which are
 *         used by PDQ for hashing.
 **/
class GenericFrame {
 public:
  /** @brief Constructor
   *
   *  @param buffer The pixel buffer used for PDQ hashing
   *  @param frameNumber The frame number in the video.
   **/
  GenericFrame(std::vector<unsigned char> buffer, uint64_t frameNumber)
      : m_buffer(std::move(buffer)), m_frameNumber(frameNumber) {}

  /** @brief Get the frame number.
   *
   *  @return The frame number.
   **/
  uint64_t get_frame_number() const { return m_frameNumber; }

  /** @brief Get the pointer to the frame data buffer to be used for hashing.
   *
   *  @return Pointer to the frame data buffer.
   **/
  unsigned char* get_buffer_ptr() { return m_buffer.data(); }

  std::vector<unsigned char> m_buffer;
  uint64_t m_frameNumber;
};

struct VideoMetadata {
  float framerate{};
  uint32_t width{};
  uint32_t height{};
};

template <typename TFrame>
class VpdqHasher {
 public:
  static constexpr int minimum_quality = 50;
  static constexpr std::size_t quality_score_count = 101;
  using QualityHistogram = std::array<uint64_t, quality_score_count>;

  /** @brief Construct hasher to hash frames and return a full Vpdq hash.
   *
   *  @param thread_count Number of threads to be used for hashing. 0 is use
   *                      auto.
   *  @param video_metadata Video characteristics for hashing.
   *
   *  @note Spawns hashing threads and begins hashing. Frames are hashed as they
   *        are added to the queue.
   **/
  VpdqHasher(unsigned int thread_count, VideoMetadata video_metadata);

  /** @brief Add a frame to the hashing queue.
   *
   * @param frame Frame to be hashed.
   **/
  void push_back(TFrame&& frame);

  /** @brief Stop and join all hashing threads.
   *
   * @note Not thread safe.
   **/
  void stop_hashing();

  /** @brief Block until all frames are finished hashing and get the final
   *         result.
   *
   * @return The vpdq hash for the whole video.
   *
   * @note Not thread safe.
   **/
  VpdqHash finish();

  /** @brief Return counts of hashed frames by PDQ quality score (0..100).
   *
   * @note Call after finish() so all hashing workers have stopped.
   **/
  QualityHistogram quality_histogram() {
    std::lock_guard<std::mutex> lock(m_result_mutex);
    return m_quality_histogram;
  }

  VpdqHasher() = delete;
  VpdqHasher(VpdqHasher const&) = delete;
  VpdqHasher& operator=(VpdqHasher const&) = delete;
  VpdqHasher(VpdqHasher&&) = delete;
  VpdqHasher& operator=(VpdqHasher&&) = delete;

  ~VpdqHasher() { stop_hashing(); }

 private:
  /** @brief State of video hashing.
   **/
  bool m_done_hashing;

  /** @brief First failure raised by a consumer thread, protected by the queue mutex. */
  std::exception_ptr m_worker_error;

  /** @brief Video metadata.
   **/
  VideoMetadata m_video_metadata;

  /** @brief True if hashing is multithreaded, false if singlethreaded.
   **/
  bool m_multithreaded;

  /** @brief Collection of hashing threads.
   **/
  std::vector<std::thread> consumer_threads;

  /** @brief Condition variable to signal queue processing.
   **/
  std::condition_variable m_queue_condition;

  /** @brief Condition variable to signal that the queue is not full.
   **/
  std::condition_variable m_queue_not_full_condition;

  /** @brief Mutex for the hash queue. Must be taken before touching the queue.
   **/
  std::mutex m_queue_mutex;

  /** @brief Queue of frames to be hashed.
   **/
  std::queue<TFrame> m_queue;

  /** @brief Mutex for the hash result. Must be taken before touching the
   *         result.
   **/
  std::mutex m_result_mutex;

  /** @brief PDQ hashes from the frame queue.
   **/
  std::vector<vpdqFeature> m_result;

  /** @brief Number of hashed frames at each quality score (0..100). */
  QualityHistogram m_quality_histogram{};

  /** @brief Hashes frames from the queue and inserts the PDQ hash into the
   *         result.
   **/
  void hasher(TFrame& frame);

  /** @brief Runs the hasher in a loop. Hashes frames as they are added to the
   *         queue.
   **/
  void consumer();

  /** @brief Check if the queue is full.
   *
   * @return If the queue is full or not.
   *
   * @note Not thread safe.
   *
   * @note Only applicable for multithreaded. DO NOT CALL if singlethreaded.
   **/
  bool is_queue_full();
};

/** @brief Hash a frame using PDQ.
 *
 *  @param frame The frame to be hashed.
 *  @param frameNumber The metadata from the video the frame is from.
 *
 *  @return The vdpdq hash of the frame.
 **/
template <typename TFrame>
vpdqFeature hashFrame(TFrame& frame, const VideoMetadata& video_metadata) {
  auto phasher = FrameBufferHasherFactory::createFrameHasher(
      video_metadata.height, video_metadata.width);

  int quality;
  pdq::hashing::Hash256 pdqHash;
  auto const is_hashing_successful =
      phasher->hashFrame(frame.get_buffer_ptr(), pdqHash, quality);
  if (!is_hashing_successful) {
    throw std::runtime_error(
        std::string{"Failed to hash frame buffer. Frame: "} +
        std::to_string(frame.get_frame_number()) +
        " Frame width or height smaller than the minimum hashable dimension");
  }
  return vpdqFeature{
      pdqHash, static_cast<int>(frame.get_frame_number()), quality};
}

template <typename TFrame>
VpdqHasher<TFrame>::VpdqHasher(
    unsigned int thread_count, VideoMetadata video_metadata)
    : m_done_hashing(false), m_video_metadata(std::move(video_metadata)) {
  // Set thread count, if specified.
  if (thread_count == 0) {
    thread_count = std::thread::hardware_concurrency();
    // Some platforms may return 0 for hardware_concurrency(), per the standard.
    // If that occurs, set it to single-threaded.
    if (thread_count == 0) {
      thread_count = 1;
    }
  }

  m_multithreaded = (thread_count > 1);

  // Create consumer hasher threads (multithreaded only)
  if (m_multithreaded) {
    consumer_threads.reserve(thread_count);
    try {
      for (unsigned int thread_idx{0}; thread_idx < thread_count; ++thread_idx) {
        consumer_threads.emplace_back(&VpdqHasher::consumer, this);
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(m_queue_mutex);
        m_done_hashing = true;
      }
      m_queue_condition.notify_all();
      m_queue_not_full_condition.notify_all();
      for (auto& thread : consumer_threads) {
        if (thread.joinable()) {
          thread.join();
        }
      }
      throw;
    }
  }
}

template <typename TFrame>
void VpdqHasher<TFrame>::push_back(TFrame&& frame) {
  if (m_multithreaded) {
    {
      std::unique_lock<std::mutex> lock(m_queue_mutex);
      m_queue_not_full_condition.wait(
          lock, [this] { return is_queue_full() || m_done_hashing; });
      if (m_done_hashing) {
        if (m_worker_error) {
          std::rethrow_exception(m_worker_error);
        }
        return;
      }
      m_queue.push(std::move(frame));
      m_queue_condition.notify_one();
    }
  } else {
    hasher(frame);
  }
}

template <typename TFrame>
void VpdqHasher<TFrame>::stop_hashing() {
  if (m_multithreaded) {
    {
      std::lock_guard<std::mutex> lock(m_queue_mutex);
      m_done_hashing = true;
    }

    m_queue_condition.notify_all();
    m_queue_not_full_condition.notify_all();
    for (auto& thread : consumer_threads) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  } else {
    // This variable isn't currently used for single-threaded hashing, but
    // update it anyway for good measure.
    m_done_hashing = true;
  }
}

template <typename TFrame>
VpdqHash VpdqHasher<TFrame>::finish() {
  this->stop_hashing();
  if (m_worker_error) {
    std::rethrow_exception(m_worker_error);
  }

  // Keep the earliest frame for each hash, independent of worker completion order.
  std::sort(
      std::begin(m_result), std::end(m_result),
      [](const vpdqFeature& a, const vpdqFeature& b) {
        if (a.pdqHash == b.pdqHash) {
          return a.frameNumber < b.frameNumber;
        }
        return a.pdqHash < b.pdqHash;
      });
  m_result.erase(
      std::unique(
          std::begin(m_result), std::end(m_result),
          [](const vpdqFeature& a, const vpdqFeature& b) {
            return a.pdqHash == b.pdqHash;
          }),
      std::end(m_result));

  // Sort out of order frames by frame number
  std::sort(
      std::begin(m_result),
      std::end(m_result),
      [](const vpdqFeature& a, const vpdqFeature& b) {
        return a.frameNumber < b.frameNumber;
      });

  // Store the raw bytes of the PDQ hashes into the vpdqHash.
  VpdqHash vpdqHash{};

  vpdqHash.pdqHashes.reserve(VpdqHash::bytesPerPdqHash * m_result.size());
  for (auto const& feature : m_result) {
    // Note: Unlike the reference VPDQ implementation (I think), these hashes
    // are host-machine endian dependent because the PDQ hash buffer is an array
    // of uint16, not an array of bytes. But most CPUs are little-endian
    // nowadays so this isn't really of concern.
    vpdqHash.pdqHashes.append(
        reinterpret_cast<const char*>(feature.pdqHash.w),
        sizeof(feature.pdqHash.w));
  }
  return vpdqHash;
}

template <typename TFrame>
void VpdqHasher<TFrame>::hasher(TFrame& frame) {
  auto hashedFrame = hashFrame(frame, m_video_metadata);
  std::lock_guard<std::mutex> lock(m_result_mutex);
  if (hashedFrame.quality >= 0 && hashedFrame.quality <= 100) {
    ++m_quality_histogram[static_cast<std::size_t>(hashedFrame.quality)];
  }
  if (hashedFrame.quality >= minimum_quality) {
    m_result.push_back(std::move(hashedFrame));
  }
}

template <typename TFrame>
void VpdqHasher<TFrame>::consumer() {
  while (true) {
    std::unique_lock<std::mutex> lock(m_queue_mutex);
    m_queue_condition.wait(
        lock, [this] { return !m_queue.empty() || m_done_hashing; });
    if (m_worker_error) {
      break;
    }
    if (m_queue.empty() && m_done_hashing) {
      break;
    }
    auto frame = std::move(m_queue.front());
    m_queue.pop();
    m_queue_not_full_condition.notify_one();
    lock.unlock();
    try {
      hasher(frame);
    } catch (...) {
      {
        std::lock_guard<std::mutex> error_lock(m_queue_mutex);
        if (!m_worker_error) {
          m_worker_error = std::current_exception();
        }
        m_done_hashing = true;
      }
      m_queue_condition.notify_all();
      m_queue_not_full_condition.notify_all();
      return;
    }
  }
}

template <typename TFrame>
bool VpdqHasher<TFrame>::is_queue_full() {
  // This doesn't have to be an exact number. We just want the
  // threads to always be working, plus a little extra in the queue
  // to avoid waiting on decoding.
  // The only reason we have a limited size queue is to avoid huge memory
  // usage for large videos where the consumers (hashers) can't keep up with the
  // producer (video decoder). You can assume each queue entry is about 1 Mb and
  // adjust from there.
  return m_queue.size() < (consumer_threads.size() * 2 /*a little extra*/);
}

} // namespace hashing
} // namespace vpdq
} // namespace facebook

#endif // HASHER_H
