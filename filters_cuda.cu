#include "filters.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>

__device__ inline unsigned char clampGPU(int v) {
    return (v < 0) ? 0 : ((v > 255) ? 255 : static_cast<unsigned char>(v));
}

__device__ inline int getGrayGPU(const unsigned char* img, int rows, int cols, int y, int x) {
    y = max(0, min(rows - 1, y));
    x = max(0, min(cols - 1, x));
    int idx = (y * cols + x) * 3;
    return static_cast<int>(0.114f * img[idx] + 0.587f * img[idx + 1] + 0.299f * img[idx + 2]);
}

__device__ inline unsigned char median25(unsigned char* arr) {
    for (int i = 0; i <= 12; ++i) {
        int minIdx = i;
        for (int j = i + 1; j < 25; ++j) {
            if (arr[j] < arr[minIdx]) minIdx = j;
        }
        unsigned char tmp = arr[i];
        arr[i] = arr[minIdx];
        arr[minIdx] = tmp;
    }
    return arr[12];
}

__global__ void filterKernel(const unsigned char* in, unsigned char* out, int rows, int cols, int filterType) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= cols || y >= rows) return;

    int idx = (y * cols + x) * 3;
    const float PI = 3.14159265f;

    if (filterType == static_cast<int>(FilterType::GRAYSCALE)) {
        unsigned char gray = static_cast<unsigned char>(0.114f * in[idx] + 0.587f * in[idx + 1] + 0.299f * in[idx + 2]);
        out[idx] = out[idx + 1] = out[idx + 2] = gray;
    }
    else if (filterType == static_cast<int>(FilterType::INVERT)) {
        out[idx]     = 255 - in[idx];
        out[idx + 1] = 255 - in[idx + 1];
        out[idx + 2] = 255 - in[idx + 2];
    }
    else if (filterType == static_cast<int>(FilterType::SEPIA)) {
        int b = in[idx], g = in[idx + 1], r = in[idx + 2];
        out[idx]     = clampGPU(static_cast<int>(0.272f * r + 0.534f * g + 0.131f * b));
        out[idx + 1] = clampGPU(static_cast<int>(0.349f * r + 0.686f * g + 0.168f * b));
        out[idx + 2] = clampGPU(static_cast<int>(0.393f * r + 0.769f * g + 0.189f * b));
    }
    else if (filterType == static_cast<int>(FilterType::SHARPEN)) {
        const int k[3][3] = { { 0, -1, 0 }, { -1, 5, -1 }, { 0, -1, 0 } };
        int sumB = 0, sumG = 0, sumR = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = max(0, min(rows - 1, y + dy));
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = max(0, min(cols - 1, x + dx));
                int nIdx = (ny * cols + nx) * 3;
                int w = k[dy + 1][dx + 1];
                sumB += in[nIdx] * w;
                sumG += in[nIdx + 1] * w;
                sumR += in[nIdx + 2] * w;
            }
        }
        out[idx] = clampGPU(sumB);
        out[idx + 1] = clampGPU(sumG);
        out[idx + 2] = clampGPU(sumR);
    }
    else if (filterType == static_cast<int>(FilterType::LAPLACIAN)) {
        int val = -getGrayGPU(in, rows, cols, y - 1, x - 1) - getGrayGPU(in, rows, cols, y - 1, x) - getGrayGPU(in, rows, cols, y - 1, x + 1)
                  -getGrayGPU(in, rows, cols, y,     x - 1) + 8 * getGrayGPU(in, rows, cols, y, x) - getGrayGPU(in, rows, cols, y,     x + 1)
                  -getGrayGPU(in, rows, cols, y + 1, x - 1) - getGrayGPU(in, rows, cols, y + 1, x) - getGrayGPU(in, rows, cols, y + 1, x + 1);
        unsigned char edge = clampGPU(abs(val));
        out[idx] = out[idx + 1] = out[idx + 2] = edge;
    }
    else if (filterType == static_cast<int>(FilterType::BLUR_5X5)) {
        int sumB = 0, sumG = 0, sumR = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            int ny = max(0, min(rows - 1, y + dy));
            for (int dx = -2; dx <= 2; ++dx) {
                int nx = max(0, min(cols - 1, x + dx));
                int nIdx = (ny * cols + nx) * 3;
                sumB += in[nIdx];
                sumG += in[nIdx + 1];
                sumR += in[nIdx + 2];
            }
        }
        out[idx] = static_cast<unsigned char>(sumB / 25);
        out[idx + 1] = static_cast<unsigned char>(sumG / 25);
        out[idx + 2] = static_cast<unsigned char>(sumR / 25);
    }
    else if (filterType == static_cast<int>(FilterType::GAUSSIAN_9X9)) {
        float sumB = 0.0f, sumG = 0.0f, sumR = 0.0f, sumW = 0.0f;
        const float twoSigmaSq = 12.5f;
        for (int dy = -4; dy <= 4; ++dy) {
            int ny = max(0, min(rows - 1, y + dy));
            for (int dx = -4; dx <= 4; ++dx) {
                int nx = max(0, min(cols - 1, x + dx));
                int nIdx = (ny * cols + nx) * 3;
                float w = expf(-(dx * dx + dy * dy) / twoSigmaSq);
                sumB += in[nIdx] * w;
                sumG += in[nIdx + 1] * w;
                sumR += in[nIdx + 2] * w;
                sumW += w;
            }
        }
        out[idx] = clampGPU(static_cast<int>(sumB / sumW));
        out[idx + 1] = clampGPU(static_cast<int>(sumG / sumW));
        out[idx + 2] = clampGPU(static_cast<int>(sumR / sumW));
    }
    else if (filterType == static_cast<int>(FilterType::MEDIAN_5X5)) {
        unsigned char winB[25], winG[25], winR[25];
        int k = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            int ny = max(0, min(rows - 1, y + dy));
            for (int dx = -2; dx <= 2; ++dx) {
                int nx = max(0, min(cols - 1, x + dx));
                int nIdx = (ny * cols + nx) * 3;
                winB[k] = in[nIdx];
                winG[k] = in[nIdx + 1];
                winR[k] = in[nIdx + 2];
                ++k;
            }
        }
        out[idx] = median25(winB);
        out[idx + 1] = median25(winG);
        out[idx + 2] = median25(winR);
    }
    else if (filterType == static_cast<int>(FilterType::SOBEL)) {
        int gx = -getGrayGPU(in, rows, cols, y - 1, x - 1) + getGrayGPU(in, rows, cols, y - 1, x + 1)
                 - 2 * getGrayGPU(in, rows, cols, y, x - 1) + 2 * getGrayGPU(in, rows, cols, y, x + 1)
                 - getGrayGPU(in, rows, cols, y + 1, x - 1) + getGrayGPU(in, rows, cols, y + 1, x + 1);
        int gy = -getGrayGPU(in, rows, cols, y - 1, x - 1) - 2 * getGrayGPU(in, rows, cols, y - 1, x) - getGrayGPU(in, rows, cols, y - 1, x + 1)
                 + getGrayGPU(in, rows, cols, y + 1, x - 1) + 2 * getGrayGPU(in, rows, cols, y + 1, x) + getGrayGPU(in, rows, cols, y + 1, x + 1);
        unsigned char mag = clampGPU(static_cast<int>(sqrtf(static_cast<float>(gx * gx + gy * gy))));
        out[idx] = out[idx + 1] = out[idx + 2] = mag;
    }
    else if (filterType == static_cast<int>(FilterType::OIL_PAINT)) {
        const int r = 3;
        const int dy0[4] = { -r, -r,  0,  0 };
        const int dy1[4] = {  0,  0,  r,  r };
        const int dx0[4] = { -r,  0, -r,  0 };
        const int dx1[4] = {  0,  r,  0,  r };
        float minVar = 1e18f;
        int bestB = 0, bestG = 0, bestR = 0;

        for (int q = 0; q < 4; ++q) {
            int sB = 0, sG = 0, sR = 0;
            float sLuma = 0.0f, sLumaSq = 0.0f;
            int cnt = 0;
            for (int dy = dy0[q]; dy <= dy1[q]; ++dy) {
                int ny = max(0, min(rows - 1, y + dy));
                for (int dx = dx0[q]; dx <= dx1[q]; ++dx) {
                    int nx = max(0, min(cols - 1, x + dx));
                    int nIdx = (ny * cols + nx) * 3;
                    int b = in[nIdx], g = in[nIdx + 1], red = in[nIdx + 2];
                    float luma = 0.114f * b + 0.587f * g + 0.299f * red;
                    sB += b; sG += g; sR += red;
                    sLuma += luma; sLumaSq += luma * luma;
                    ++cnt;
                }
            }
            float meanL = sLuma / cnt;
            float var = (sLumaSq / cnt) - (meanL * meanL);
            if (var < minVar) {
                minVar = var;
                bestB = sB / cnt; bestG = sG / cnt; bestR = sR / cnt;
            }
        }
        out[idx] = static_cast<unsigned char>(bestB);
        out[idx + 1] = static_cast<unsigned char>(bestG);
        out[idx + 2] = static_cast<unsigned char>(bestR);
    }
    else if (filterType == static_cast<int>(FilterType::CARTOON)) {
        int gx = -getGrayGPU(in, rows, cols, y - 1, x - 1) + getGrayGPU(in, rows, cols, y - 1, x + 1)
                 - 2 * getGrayGPU(in, rows, cols, y, x - 1) + 2 * getGrayGPU(in, rows, cols, y, x + 1)
                 - getGrayGPU(in, rows, cols, y + 1, x - 1) + getGrayGPU(in, rows, cols, y + 1, x + 1);
        int gy = -getGrayGPU(in, rows, cols, y - 1, x - 1) - 2 * getGrayGPU(in, rows, cols, y - 1, x) - getGrayGPU(in, rows, cols, y - 1, x + 1)
                 + getGrayGPU(in, rows, cols, y + 1, x - 1) + 2 * getGrayGPU(in, rows, cols, y + 1, x) + getGrayGPU(in, rows, cols, y + 1, x + 1);
        float edge = sqrtf(static_cast<float>(gx * gx + gy * gy));

        if (edge > 110.0f) {
            out[idx] = out[idx + 1] = out[idx + 2] = 15;
        } else {
            int sB = 0, sG = 0, sR = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = max(0, min(rows - 1, y + dy));
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = max(0, min(cols - 1, x + dx));
                    int nIdx = (ny * cols + nx) * 3;
                    sB += in[nIdx]; sG += in[nIdx + 1]; sR += in[nIdx + 2];
                }
            }
            out[idx]     = static_cast<unsigned char>(((sB / 9) / 48) * 48 + 24);
            out[idx + 1] = static_cast<unsigned char>(((sG / 9) / 48) * 48 + 24);
            out[idx + 2] = static_cast<unsigned char>(((sR / 9) / 48) * 48 + 24);
        }
    }
    else if (filterType == static_cast<int>(FilterType::SWIRL)) {
        float cx = cols * 0.5f, cy = rows * 0.5f;
        float maxR = fminf(cx, cy) * 0.95f;
        float dx = x - cx, dy = y - cy;
        float dist = sqrtf(dx * dx + dy * dy);
        int sx = x, sy = y;
        if (dist < maxR) {
            float factor = 1.0f - (dist / maxR);
            float angle = 3.2f * factor * factor;
            float s = sinf(angle), c = cosf(angle);
            sx = max(0, min(cols - 1, static_cast<int>(cx + (dx * c - dy * s))));
            sy = max(0, min(rows - 1, static_cast<int>(cy + (dx * s + dy * c))));
        }
        int sIdx = (sy * cols + sx) * 3;
        out[idx] = in[sIdx]; out[idx + 1] = in[sIdx + 1]; out[idx + 2] = in[sIdx + 2];
    }
    else if (filterType == static_cast<int>(FilterType::GLITCH_RGB)) {
        int shift = max(8, cols / 45);
        int wave = static_cast<int>(6.0f * sinf(y * 0.08f));
        int xB = max(0, min(cols - 1, x - shift + wave));
        int xG = max(0, min(cols - 1, x + wave / 2));
        int xR = max(0, min(cols - 1, x + shift + wave));
        float scanline = (y % 4 == 0) ? 0.65f : 1.0f;
        int rowOffset = y * cols * 3;
        out[idx]     = static_cast<unsigned char>(in[rowOffset + xB * 3] * scanline);
        out[idx + 1] = static_cast<unsigned char>(in[rowOffset + xG * 3 + 1] * scanline);
        out[idx + 2] = static_cast<unsigned char>(in[rowOffset + xR * 3 + 2] * scanline);
    }
    else if (filterType == static_cast<int>(FilterType::THERMAL)) {
        float t = (0.114f * in[idx] + 0.587f * in[idx + 1] + 0.299f * in[idx + 2]) / 255.0f;
        unsigned char r = 0, g = 0, b = 0;
        if (t < 0.25f) { b = static_cast<unsigned char>(120 + 135 * (t / 0.25f)); }
        else if (t < 0.5f) { float k = (t - 0.25f) / 0.25f; g = static_cast<unsigned char>(255 * k); b = static_cast<unsigned char>(255 * (1.0f - k)); }
        else if (t < 0.75f) { float k = (t - 0.5f) / 0.25f; r = static_cast<unsigned char>(255 * k); g = 255; }
        else { float k = (t - 0.75f) / 0.25f; r = 255; g = static_cast<unsigned char>(255 * (1.0f - 0.6f * k)); b = static_cast<unsigned char>(220 * k); }
        out[idx] = b; out[idx + 1] = g; out[idx + 2] = r;
    }
    else if (filterType == static_cast<int>(FilterType::PIXELATE)) {
        const int block = 12;
        int bx = min(cols - 1, (x / block) * block + block / 2);
        int by = min(rows - 1, (y / block) * block + block / 2);
        int bIdx = (by * cols + bx) * 3;
        out[idx] = in[bIdx]; out[idx + 1] = in[bIdx + 1]; out[idx + 2] = in[bIdx + 2];
    }
    else if (filterType == static_cast<int>(FilterType::KALEIDOSCOPE)) {
        float cx = cols * 0.5f, cy = rows * 0.5f;
        float dx = x - cx, dy = y - cy;
        float r = sqrtf(dx * dx + dy * dy);
        float theta = atan2f(dy, dx);
        if (theta < 0.0f) theta += 2.0f * PI;
        float sector = PI / 4.0f;
        theta = fmodf(theta, sector);
        if (theta > sector * 0.5f) theta = sector - theta;
        int sx = max(0, min(cols - 1, static_cast<int>(cx + r * cosf(theta))));
        int sy = max(0, min(rows - 1, static_cast<int>(cy + r * sinf(theta))));
        int sIdx = (sy * cols + sx) * 3;
        out[idx] = in[sIdx]; out[idx + 1] = in[sIdx + 1]; out[idx + 2] = in[sIdx + 2];
    }
    else if (filterType == static_cast<int>(FilterType::FISHEYE)) {
        float cx = cols * 0.5f, cy = rows * 0.5f;
        float maxR = fminf(cx, cy);
        float nx = (x - cx) / maxR;
        float ny = (y - cy) / maxR;
        float r = sqrtf(nx * nx + ny * ny);
        if (r <= 1.0f) {
            float nr = powf(r, 1.65f);
            float theta = atan2f(ny, nx);
            int sx = max(0, min(cols - 1, static_cast<int>(cx + nr * maxR * cosf(theta))));
            int sy = max(0, min(rows - 1, static_cast<int>(cy + nr * maxR * sinf(theta))));
            int sIdx = (sy * cols + sx) * 3;
            out[idx] = in[sIdx]; out[idx + 1] = in[sIdx + 1]; out[idx + 2] = in[sIdx + 2];
        } else {
            out[idx] = out[idx + 1] = out[idx + 2] = 10;
        }
    }
    else if (filterType == static_cast<int>(FilterType::PENCIL_SKETCH)) {
        int baseGray = getGrayGPU(in, rows, cols, y, x);
        int sumInv = 0;
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dx = -3; dx <= 3; ++dx) {
                sumInv += (255 - getGrayGPU(in, rows, cols, y + dy, x + dx));
            }
        }
        int blurInv = sumInv / 49;
        int denom = max(1, 255 - blurInv);
        int sketch = min(255, (baseGray * 255) / denom);
        sketch = clampGPU(static_cast<int>((sketch - 128) * 1.25f + 128));
        out[idx] = out[idx + 1] = out[idx + 2] = static_cast<unsigned char>(sketch);
    }
    else if (filterType == static_cast<int>(FilterType::HALFTONE)) {
        const int cell = 7;
        int cx = min(cols - 1, (x / cell) * cell + cell / 2);
        int cy = min(rows - 1, (y / cell) * cell + cell / 2);
        int luma = getGrayGPU(in, rows, cols, cy, cx);
        float darkness = 1.0f - (luma / 255.0f);
        float maxRadius = (cell * 0.5f) * 1.15f;
        float dotRadius = darkness * maxRadius;
        float dist = sqrtf(static_cast<float>((x - cx) * (x - cx) + (y - cy) * (y - cy)));
        unsigned char ink = (dist <= dotRadius) ? 20 : 242;
        out[idx] = out[idx + 1] = out[idx + 2] = ink;
    }
    else if (filterType == static_cast<int>(FilterType::EMBOSS)) {
        int val = -2 * getGrayGPU(in, rows, cols, y - 1, x - 1) - getGrayGPU(in, rows, cols, y - 1, x)
                  -getGrayGPU(in, rows, cols, y,     x - 1) + getGrayGPU(in, rows, cols, y, x) + getGrayGPU(in, rows, cols, y, x + 1)
                  +getGrayGPU(in, rows, cols, y + 1, x) + 2 * getGrayGPU(in, rows, cols, y + 1, x + 1) + 128;
        unsigned char relief = clampGPU(val);
        out[idx] = out[idx + 1] = out[idx + 2] = relief;
    }
    else if (filterType == static_cast<int>(FilterType::RIPPLE)) {
        int sx = max(0, min(cols - 1, x + static_cast<int>(10.0f * sinf(y * 0.05f))));
        int sy = max(0, min(rows - 1, y + static_cast<int>(10.0f * cosf(x * 0.05f))));
        int sIdx = (sy * cols + sx) * 3;
        out[idx] = in[sIdx]; out[idx + 1] = in[sIdx + 1]; out[idx + 2] = in[sIdx + 2];
    }
    else if (filterType == static_cast<int>(FilterType::NIGHT_VISION)) {
        float luma = 0.114f * in[idx] + 0.587f * in[idx + 1] + 0.299f * in[idx + 2];
        unsigned int hash = (x * 73856093u) ^ (y * 19349663u);
        float noise = ((hash % 31) - 15) * 1.2f;
        float nx = (x - cols * 0.5f) / (cols * 0.5f);
        float ny = (y - rows * 0.5f) / (rows * 0.5f);
        float vig = fmaxf(0.0f, 1.0f - 0.55f * (nx * nx + ny * ny));
        float amp = (luma * 1.45f + noise) * vig;
        out[idx]     = clampGPU(static_cast<int>(amp * 0.22f));
        out[idx + 1] = clampGPU(static_cast<int>(amp));
        out[idx + 2] = clampGPU(static_cast<int>(amp * 0.18f));
    }
    else if (filterType == static_cast<int>(FilterType::TUNNEL)) {
        float cx = cols * 0.5f, cy = rows * 0.5f;
        float dx = x - cx, dy = y - cy;
        float r = sqrtf(dx * dx + dy * dy);
        float theta = atan2f(dy, dx);
        float u = (theta + PI) / (2.0f * PI);
        float v = fmodf(220.0f / (r + 25.0f), 1.0f);
        int sx = max(0, min(cols - 1, static_cast<int>(u * (cols - 1))));
        int sy = max(0, min(rows - 1, static_cast<int>(v * (rows - 1))));
        int sIdx = (sy * cols + sx) * 3;
        out[idx] = in[sIdx]; out[idx + 1] = in[sIdx + 1]; out[idx + 2] = in[sIdx + 2];
    }
}

ExecMetrics applyFilterCUDA(const cv::Mat& input, cv::Mat& output, FilterType filter) {
    ExecMetrics metrics;
    if (input.empty()) return metrics;

    if (filter == FilterType::NONE) {
        input.copyTo(output);
        return metrics;
    }

    cv::Mat src = input.isContinuous() ? input : input.clone();
    output.create(src.size(), src.type());

    size_t imgBytes = src.total() * src.elemSize();
    unsigned char *d_in = nullptr, *d_out = nullptr;

    auto t0 = std::chrono::high_resolution_clock::now();

    cudaMalloc(&d_in, imgBytes);
    cudaMalloc(&d_out, imgBytes);
    cudaMemcpy(d_in, src.data, imgBytes, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((src.cols + block.x - 1) / block.x, (src.rows + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    filterKernel<<<grid, block>>>(d_in, d_out, src.rows, src.cols, static_cast<int>(filter));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float kernelMs = 0.0f;
    cudaEventElapsedTime(&kernelMs, start, stop);

    cudaMemcpy(output.data, d_out, imgBytes, cudaMemcpyDeviceToHost);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);

    auto t1 = std::chrono::high_resolution_clock::now();
    metrics.totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    metrics.computeMs = static_cast<double>(kernelMs);
    return metrics;
}
