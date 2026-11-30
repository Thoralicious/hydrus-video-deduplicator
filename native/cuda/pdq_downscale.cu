extern "C" __global__ void luma_rgb(const unsigned char* rgb, float* luma, int pixel_count)
{
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= pixel_count) return;
    const float red = static_cast<float>(rgb[pixel * 3]);
    const float green = static_cast<float>(rgb[pixel * 3 + 1]);
    const float blue = static_cast<float>(rgb[pixel * 3 + 2]);
    float value = 0.299f * red;
    value += 0.587f * green;
    value += 0.114f * blue;
    luma[pixel] = value;
}

__device__ void box_line(const float* input, float* output, int start, int stride)
{
    constexpr int vector_length = 512;
    constexpr int full_window_size = 4;
    constexpr int half_window_size = (full_window_size + 2) / 2;
    constexpr int phase_1_repetitions = half_window_size - 1;
    constexpr int phase_2_repetitions = full_window_size - half_window_size + 1;
    constexpr int phase_3_repetitions = vector_length - full_window_size;
    constexpr int phase_4_repetitions = half_window_size - 1;
    int left_index = 0;
    int right_index = 0;
    int output_index = 0;
    float sum = 0.0f;
    int current_window_size = 0;
    for (int i = 0; i < phase_1_repetitions; ++i) {
        sum += input[start + right_index * stride];
        ++current_window_size;
        ++right_index;
    }
    for (int i = 0; i < phase_2_repetitions; ++i) {
        sum += input[start + right_index * stride];
        ++current_window_size;
        output[start + output_index * stride] = sum / current_window_size;
        ++right_index;
        ++output_index;
    }
    for (int i = 0; i < phase_3_repetitions; ++i) {
        sum += input[start + right_index * stride];
        sum -= input[start + left_index * stride];
        output[start + output_index * stride] = sum / current_window_size;
        ++left_index;
        ++right_index;
        ++output_index;
    }
    for (int i = 0; i < phase_4_repetitions; ++i) {
        sum -= input[start + left_index * stride];
        --current_window_size;
        output[start + output_index * stride] = sum / current_window_size;
        ++left_index;
        ++output_index;
    }
}

extern "C" __global__ void box_rows(const float* input, float* output, int frame_count)
{
    const int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line < frame_count * 512) box_line(input, output, line * 512, 1);
}

extern "C" __global__ void box_columns(const float* input, float* output, int frame_count)
{
    const int line = blockIdx.x * blockDim.x + threadIdx.x;
    if (line < frame_count * 512) {
        const int frame = line / 512;
        const int column = line % 512;
        box_line(input, output, frame * 512 * 512 + column, 512);
    }
}

extern "C" __global__ void decimate_64(const float* input, float* output, int frame_count)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= frame_count * 64 * 64) return;
    const int frame = index / (64 * 64);
    const int y = (index / 64) % 64;
    const int x = index % 64;
    const int source_y = y * 8 + 4;
    const int source_x = x * 8 + 4;
    output[index] = input[frame * 512 * 512 + source_y * 512 + source_x];
}


// Match libswscale's 8-bit RGB lookup arithmetic, including its intermediate
// integer truncation. A direct floating-point YUV matrix changes PDQ inputs.
__device__ int chroma_shift(int value, int coefficient)
{
    return ((value * coefficient) >> 16) - (coefficient >> 9);
}

__device__ float rgb_table_value(int index, int scale, int offset)
{
    int value = (index * scale - (384 << 16) - offset + 32768) >> 16;
    return static_cast<float>(max(0, min(255, value)));
}

extern "C" __global__ void nv12_luma(const unsigned char* y, const unsigned char* uv,
    int pitch_y, int pitch_uv, int width, int height, int matrix, int full_range,
    int chroma_location, float* output)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 512 * 512) return;
    int x = index % 512, row = index / 512;
    int sx = min(width - 1, ((2 * x + 1) * width) / 1024);
    int sy = min(height - 1, ((2 * row + 1) * height) / 1024);
    // FFmpeg locations: unspecified, left, center, top-left, top, bottom-left, bottom.
    int horizontal_offset = (chroma_location == 1 || chroma_location == 3 || chroma_location == 5) ? 16384 : 0;
    int vertical_offset = (chroma_location == 3 || chroma_location == 4) ? 16384 :
                          (chroma_location == 5 || chroma_location == 6) ? -16384 : 0;
    int cx = max(0, min(width / 2 - 1,
        (((2 * (x / 2) + 1) * (width / 2) * 128) + horizontal_offset) >> 16));
    int cy = max(0, min(height / 2 - 1,
        (((2 * row + 1) * (height / 2) * 64) + vertical_offset) >> 16));
    int luma = y[sy * pitch_y + sx];
    int u = uv[cy * pitch_uv + 2 * cx];
    int v = uv[cy * pitch_uv + 2 * cx + 1];
    int rv = matrix == 1 ? 117489 : 104597;
    int bu = matrix == 1 ? 138438 : 132201;
    int gu = matrix == 1 ? -13975 : -25675;
    int gv = matrix == 1 ? -34925 : -53279;
    int scale = full_range ? 65536 : (65536 * 255 / 219);
    if (full_range) {
        rv = rv * 224 / 255;
        bu = bu * 224 / 255;
        gu = gu * 224 / 255;
        gv = gv * 224 / 255;
    }
    rv = static_cast<int>((static_cast<long long>(rv) * 65536 + 32768) / scale);
    bu = static_cast<int>((static_cast<long long>(bu) * 65536 + 32768) / scale);
    gu = static_cast<int>((static_cast<long long>(gu) * 65536 + 32768) / scale);
    gv = static_cast<int>((static_cast<long long>(gv) * 65536 + 32768) / scale);
    int base = luma + (full_range ? 384 : 326);
    int offset = full_range ? 0 : (16 << 16);
    float red = rgb_table_value(base + chroma_shift(v, rv), scale, offset);
    float green = rgb_table_value(base + chroma_shift(u, gu) + chroma_shift(v, gv), scale, offset);
    float blue = rgb_table_value(base + chroma_shift(u, bu), scale, offset);
    float value = 0.299f * red;
    value += 0.587f * green;
    value += 0.114f * blue;
    output[index] = value;
}

extern "C" __global__ void pdq_dct_rows(const float* image, const float* weights, float* intermediate)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 1024) return;
    int row = index / 64, column = index % 64;
    float sum = 0.0f;
    for (int k = 0; k < 64; ++k) sum += weights[row * 64 + k] * image[k * 64 + column];
    intermediate[index] = sum;
}

extern "C" __global__ void pdq_finish(const float* image, const float* weights,
    const float* intermediate, unsigned int* result)
{
    __shared__ float sorted[256];
    __shared__ float coefficients[256];
    __shared__ int gradients[256];
    int t = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < 64; ++k)
        sum += intermediate[(t / 16) * 64 + k] * weights[(t % 16) * 64 + k];
    coefficients[t] = sorted[t] = sum;
    int gradient = 0;
    for (int i = t; i < 4096; i += 256) {
        if (i < 4032) gradient += abs(static_cast<int>(((image[i] - image[i + 64]) * 100.0f) / 255.0f));
        if (i % 64 < 63) gradient += abs(static_cast<int>(((image[i] - image[i + 1]) * 100.0f) / 255.0f));
    }
    gradients[t] = gradient;
    __syncthreads();
    for (int size = 2; size <= 256; size *= 2) {
        for (int stride = size / 2; stride; stride /= 2) {
            int other = t ^ stride;
            if (other > t && ((sorted[t] > sorted[other]) == ((t & size) == 0))) {
                float tmp = sorted[t]; sorted[t] = sorted[other]; sorted[other] = tmp;
            }
            __syncthreads();
        }
    }
    if (t < 8) {
        unsigned int bits = 0;
        for (int i = 0; i < 32; ++i)
            if (coefficients[t * 32 + i] > sorted[127]) bits |= 1u << i;
        result[t] = bits;
    }
    for (int stride = 128; stride; stride /= 2) {
        if (t < stride) gradients[t] += gradients[t + stride];
        __syncthreads();
    }
    if (t == 0) result[8] = min(100, gradients[0] / 90);
}
