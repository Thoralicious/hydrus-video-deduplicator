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
