#include "filters.h"
#include <chrono>
#include <cmath>
#include <thread>
#include <vector>
#include <algorithm>
#include <omp.h>

static inline uchar clampUchar(int v) {
    return static_cast<uchar>(std::max(0, std::min(255, v)));
}

static void processRange(const cv::Mat& in, cv::Mat& out, FilterType filter, int yStart, int yEnd) {
    int rows = in.rows;
    int cols = in.cols;
    const float PI = 3.14159265f;

    auto getGray = [&](int py, int px) -> int {
        py = std::max(0, std::min(rows - 1, py));
        px = std::max(0, std::min(cols - 1, px));
        const uchar* p = in.ptr<uchar>(py) + px * 3;
        return static_cast<int>(0.114f * p[0] + 0.587f * p[1] + 0.299f * p[2]);
    };

    for (int y = yStart; y < yEnd; ++y) {
        const uchar* srcRow = in.ptr<uchar>(y);
        uchar* dstRow = out.ptr<uchar>(y);

        for (int x = 0; x < cols; ++x) {
            int idx = x * 3;

            if (filter == FilterType::GRAYSCALE) {
                uchar gray = static_cast<uchar>(0.114f * srcRow[idx] + 0.587f * srcRow[idx + 1] + 0.299f * srcRow[idx + 2]);
                dstRow[idx] = dstRow[idx + 1] = dstRow[idx + 2] = gray;
            }
            else if (filter == FilterType::INVERT) {
                dstRow[idx]     = 255 - srcRow[idx];
                dstRow[idx + 1] = 255 - srcRow[idx + 1];
                dstRow[idx + 2] = 255 - srcRow[idx + 2];
            }
            else if (filter == FilterType::SEPIA) {
                int b = srcRow[idx], g = srcRow[idx + 1], r = srcRow[idx + 2];
                dstRow[idx]     = clampUchar(static_cast<int>(0.272f * r + 0.534f * g + 0.131f * b));
                dstRow[idx + 1] = clampUchar(static_cast<int>(0.349f * r + 0.686f * g + 0.168f * b));
                dstRow[idx + 2] = clampUchar(static_cast<int>(0.393f * r + 0.769f * g + 0.189f * b));
            }
            else if (filter == FilterType::SHARPEN) {
                const int k[3][3] = { { 0, -1, 0 }, { -1, 5, -1 }, { 0, -1, 0 } };
                int sumB = 0, sumG = 0, sumR = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    const uchar* nRow = in.ptr<uchar>(std::max(0, std::min(rows - 1, y + dy)));
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nIdx = std::max(0, std::min(cols - 1, x + dx)) * 3;
                        int w = k[dy + 1][dx + 1];
                        sumB += nRow[nIdx] * w;
                        sumG += nRow[nIdx + 1] * w;
                        sumR += nRow[nIdx + 2] * w;
                    }
                }
                dstRow[idx] = clampUchar(sumB);
                dstRow[idx + 1] = clampUchar(sumG);
                dstRow[idx + 2] = clampUchar(sumR);
            }
            else if (filter == FilterType::LAPLACIAN) {
                int val = -getGray(y - 1, x - 1) - getGray(y - 1, x) - getGray(y - 1, x + 1)
                          -getGray(y,     x - 1) + 8 * getGray(y, x) - getGray(y,     x + 1)
                          -getGray(y + 1, x - 1) - getGray(y + 1, x) - getGray(y + 1, x + 1);
                uchar edge = clampUchar(std::abs(val));
                dstRow[idx] = dstRow[idx + 1] = dstRow[idx + 2] = edge;
            }
            else if (filter == FilterType::BLUR_5X5) {
                int sumB = 0, sumG = 0, sumR = 0;
                for (int dy = -2; dy <= 2; ++dy) {
                    const uchar* nRow = in.ptr<uchar>(std::max(0, std::min(rows - 1, y + dy)));
                    for (int dx = -2; dx <= 2; ++dx) {
                        int nIdx = std::max(0, std::min(cols - 1, x + dx)) * 3;
                        sumB += nRow[nIdx];
                        sumG += nRow[nIdx + 1];
                        sumR += nRow[nIdx + 2];
                    }
                }
                dstRow[idx] = static_cast<uchar>(sumB / 25);
                dstRow[idx + 1] = static_cast<uchar>(sumG / 25);
                dstRow[idx + 2] = static_cast<uchar>(sumR / 25);
            }
            else if (filter == FilterType::GAUSSIAN_9X9) {
                float sumB = 0.0f, sumG = 0.0f, sumR = 0.0f, sumW = 0.0f;
                const float twoSigmaSq = 12.5f;
                for (int dy = -4; dy <= 4; ++dy) {
                    const uchar* nRow = in.ptr<uchar>(std::max(0, std::min(rows - 1, y + dy)));
                    for (int dx = -4; dx <= 4; ++dx) {
                        int nIdx = std::max(0, std::min(cols - 1, x + dx)) * 3;
                        float w = std::exp(-(dx * dx + dy * dy) / twoSigmaSq);
                        sumB += nRow[nIdx] * w;
                        sumG += nRow[nIdx + 1] * w;
                        sumR += nRow[nIdx + 2] * w;
                        sumW += w;
                    }
                }
                dstRow[idx] = clampUchar(static_cast<int>(sumB / sumW));
                dstRow[idx + 1] = clampUchar(static_cast<int>(sumG / sumW));
                dstRow[idx + 2] = clampUchar(static_cast<int>(sumR / sumW));
            }
            else if (filter == FilterType::MEDIAN_5X5) {
                uchar winB[25], winG[25], winR[25];
                int k = 0;
                for (int dy = -2; dy <= 2; ++dy) {
                    const uchar* nRow = in.ptr<uchar>(std::max(0, std::min(rows - 1, y + dy)));
                    for (int dx = -2; dx <= 2; ++dx) {
                        int nIdx = std::max(0, std::min(cols - 1, x + dx)) * 3;
                        winB[k] = nRow[nIdx];
                        winG[k] = nRow[nIdx + 1];
                        winR[k] = nRow[nIdx + 2];
                        ++k;
                    }
                }
                std::nth_element(winB, winB + 12, winB + 25);
                std::nth_element(winG, winG + 12, winG + 25);
                std::nth_element(winR, winR + 12, winR + 25);
                dstRow[idx] = winB[12];
                dstRow[idx + 1] = winG[12];
                dstRow[idx + 2] = winR[12];
            }
            else if (filter == FilterType::SOBEL) {
                int gx = -getGray(y - 1, x - 1) + getGray(y - 1, x + 1)
                         - 2 * getGray(y, x - 1) + 2 * getGray(y, x + 1)
                         - getGray(y + 1, x - 1) + getGray(y + 1, x + 1);
                int gy = -getGray(y - 1, x - 1) - 2 * getGray(y - 1, x) - getGray(y - 1, x + 1)
                         + getGray(y + 1, x - 1) + 2 * getGray(y + 1, x) + getGray(y + 1, x + 1);
                uchar mag = clampUchar(static_cast<int>(std::sqrt(gx * gx + gy * gy)));
                dstRow[idx] = dstRow[idx + 1] = dstRow[idx + 2] = mag;
            }
            else if (filter == FilterType::OIL_PAINT) {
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
                        const uchar* nRow = in.ptr<uchar>(std::max(0, std::min(rows - 1, y + dy)));
                        for (int dx = dx0[q]; dx <= dx1[q]; ++dx) {
                            int nIdx = std::max(0, std::min(cols - 1, x + dx)) * 3;
                            int b = nRow[nIdx], g = nRow[nIdx + 1], red = nRow[nIdx + 2];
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
                dstRow[idx] = static_cast<uchar>(bestB);
                dstRow[idx + 1] = static_cast<uchar>(bestG);
                dstRow[idx + 2] = static_cast<uchar>(bestR);
            }
            else if (filter == FilterType::CARTOON) {
                int gx = -getGray(y - 1, x - 1) + getGray(y - 1, x + 1)
                         - 2 * getGray(y, x - 1) + 2 * getGray(y, x + 1)
                         - getGray(y + 1, x - 1) + getGray(y + 1, x + 1);
                int gy = -getGray(y - 1, x - 1) - 2 * getGray(y - 1, x) - getGray(y - 1, x + 1)
                         + getGray(y + 1, x - 1) + 2 * getGray(y + 1, x) + getGray(y + 1, x + 1);
                float edge = std::sqrt(static_cast<float>(gx * gx + gy * gy));

                if (edge > 110.0f) {
                    dstRow[idx] = dstRow[idx + 1] = dstRow[idx + 2] = 15;
                } else {
                    int sB = 0, sG = 0, sR = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const uchar* nRow = in.ptr<uchar>(std::max(0, std::min(rows - 1, y + dy)));
                        for (int dx = -1; dx <= 1; ++dx) {
                            int nIdx = std::max(0, std::min(cols - 1, x + dx)) * 3;
                            sB += nRow[nIdx]; sG += nRow[nIdx + 1]; sR += nRow[nIdx + 2];
                        }
                    }
                    dstRow[idx]     = static_cast<uchar>(((sB / 9) / 48) * 48 + 24);
                    dstRow[idx + 1] = static_cast<uchar>(((sG / 9) / 48) * 48 + 24);
                    dstRow[idx + 2] = static_cast<uchar>(((sR / 9) / 48) * 48 + 24);
                }
            }
            else if (filter == FilterType::SWIRL) {
                float cx = cols * 0.5f, cy = rows * 0.5f;
                float maxR = std::min(cx, cy) * 0.95f;
                float dx = x - cx, dy = y - cy;
                float dist = std::sqrt(dx * dx + dy * dy);
                int sx = x, sy = y;
                if (dist < maxR) {
                    float factor = 1.0f - (dist / maxR);
                    float angle = 3.2f * factor * factor;
                    float s = std::sin(angle), c = std::cos(angle);
                    sx = std::max(0, std::min(cols - 1, static_cast<int>(cx + (dx * c - dy * s))));
                    sy = std::max(0, std::min(rows - 1, static_cast<int>(cy + (dx * s + dy * c))));
                }
                const uchar* p = in.ptr<uchar>(sy) + sx * 3;
                dstRow[idx] = p[0]; dstRow[idx + 1] = p[1]; dstRow[idx + 2] = p[2];
            }
            else if (filter == FilterType::GLITCH_RGB) {
                int shift = std::max(8, cols / 45);
                int wave = static_cast<int>(6.0f * std::sin(y * 0.08f));
                int xB = std::max(0, std::min(cols - 1, x - shift + wave));
                int xG = std::max(0, std::min(cols - 1, x + wave / 2));
                int xR = std::max(0, std::min(cols - 1, x + shift + wave));
                float scanline = (y % 4 == 0) ? 0.65f : 1.0f;
                dstRow[idx]     = static_cast<uchar>(srcRow[xB * 3] * scanline);
                dstRow[idx + 1] = static_cast<uchar>(srcRow[xG * 3 + 1] * scanline);
                dstRow[idx + 2] = static_cast<uchar>(srcRow[xR * 3 + 2] * scanline);
            }
            else if (filter == FilterType::THERMAL) {
                float t = (0.114f * srcRow[idx] + 0.587f * srcRow[idx + 1] + 0.299f * srcRow[idx + 2]) / 255.0f;
                uchar r = 0, g = 0, b = 0;
                if (t < 0.25f) { b = static_cast<uchar>(120 + 135 * (t / 0.25f)); }
                else if (t < 0.5f) { float k = (t - 0.25f) / 0.25f; g = static_cast<uchar>(255 * k); b = static_cast<uchar>(255 * (1.0f - k)); }
                else if (t < 0.75f) { float k = (t - 0.5f) / 0.25f; r = static_cast<uchar>(255 * k); g = 255; }
                else { float k = (t - 0.75f) / 0.25f; r = 255; g = static_cast<uchar>(255 * (1.0f - 0.6f * k)); b = static_cast<uchar>(220 * k); }
                dstRow[idx] = b; dstRow[idx + 1] = g; dstRow[idx + 2] = r;
            }
            else if (filter == FilterType::PIXELATE) {
                const int block = 12;
                int bx = std::min(cols - 1, (x / block) * block + block / 2);
                int by = std::min(rows - 1, (y / block) * block + block / 2);
                const uchar* p = in.ptr<uchar>(by) + bx * 3;
                dstRow[idx] = p[0]; dstRow[idx + 1] = p[1]; dstRow[idx + 2] = p[2];
            }
            else if (filter == FilterType::KALEIDOSCOPE) {
                float cx = cols * 0.5f, cy = rows * 0.5f;
                float dx = x - cx, dy = y - cy;
                float r = std::sqrt(dx * dx + dy * dy);
                float theta = std::atan2(dy, dx);
                if (theta < 0) theta += 2.0f * PI;
                float sector = PI / 4.0f; // 8 fatias
                theta = std::fmod(theta, sector);
                if (theta > sector * 0.5f) theta = sector - theta;
                int sx = std::max(0, std::min(cols - 1, static_cast<int>(cx + r * std::cos(theta))));
                int sy = std::max(0, std::min(rows - 1, static_cast<int>(cy + r * std::sin(theta))));
                const uchar* p = in.ptr<uchar>(sy) + sx * 3;
                dstRow[idx] = p[0]; dstRow[idx + 1] = p[1]; dstRow[idx + 2] = p[2];
            }
            else if (filter == FilterType::FISHEYE) {
                float cx = cols * 0.5f, cy = rows * 0.5f;
                float maxR = std::min(cx, cy);
                float nx = (x - cx) / maxR;
                float ny = (y - cy) / maxR;
                float r = std::sqrt(nx * nx + ny * ny);
                if (r <= 1.0f) {
                    float nr = std::pow(r, 1.65f);
                    float theta = std::atan2(ny, nx);
                    int sx = std::max(0, std::min(cols - 1, static_cast<int>(cx + nr * maxR * std::cos(theta))));
                    int sy = std::max(0, std::min(rows - 1, static_cast<int>(cy + nr * maxR * std::sin(theta))));
                    const uchar* p = in.ptr<uchar>(sy) + sx * 3;
                    dstRow[idx] = p[0]; dstRow[idx + 1] = p[1]; dstRow[idx + 2] = p[2];
                } else {
                    dstRow[idx] = dstRow[idx + 1] = dstRow[idx + 2] = 10;
                }
            }
            else if (filter == FilterType::PENCIL_SKETCH) {
                int baseGray = getGray(y, x);
                int sumInv = 0;
                for (int dy = -3; dy <= 3; ++dy) {
                    for (int dx = -3; dx <= 3; ++dx) {
                        sumInv += (255 - getGray(y + dy, x + dx));
                    }
                }
                int blurInv = sumInv / 49;
                int denom = std::max(1, 255 - blurInv);
                int sketch = std::min(255, (baseGray * 255) / denom);
                // Leve contraste de grafite
                sketch = clampUchar(static_cast<int>((sketch - 128) * 1.25f + 128));
                dstRow[idx] = dstRow[idx + 1] = dstRow[idx + 2] = static_cast<uchar>(sketch);
            }
            else if (filter == FilterType::HALFTONE) {
                const int cell = 7;
                int cx = std::min(cols - 1, (x / cell) * cell + cell / 2);
                int cy = std::min(rows - 1, (y / cell) * cell + cell / 2);
                int luma = getGray(cy, cx);
                float darkness = 1.0f - (luma / 255.0f);
                float maxRadius = (cell * 0.5f) * 1.15f;
                float dotRadius = darkness * maxRadius;
                float dist = std::sqrt(static_cast<float>((x - cx) * (x - cx) + (y - cy) * (y - cy)));
                uchar ink = (dist <= dotRadius) ? 20 : 242;
                dstRow[idx] = dstRow[idx + 1] = dstRow[idx + 2] = ink;
            }
            else if (filter == FilterType::EMBOSS) {
                int val = -2 * getGray(y - 1, x - 1) - getGray(y - 1, x)
                          -getGray(y,     x - 1) + getGray(y, x) + getGray(y, x + 1)
                          +getGray(y + 1, x) + 2 * getGray(y + 1, x + 1) + 128;
                uchar relief = clampUchar(val);
                dstRow[idx] = dstRow[idx + 1] = dstRow[idx + 2] = relief;
            }
            else if (filter == FilterType::RIPPLE) {
                int sx = x + static_cast<int>(10.0f * std::sin(y * 0.05f));
                int sy = y + static_cast<int>(10.0f * std::cos(x * 0.05f));
                sx = std::max(0, std::min(cols - 1, sx));
                sy = std::max(0, std::min(rows - 1, sy));
                const uchar* p = in.ptr<uchar>(sy) + sx * 3;
                dstRow[idx] = p[0]; dstRow[idx + 1] = p[1]; dstRow[idx + 2] = p[2];
            }
            else if (filter == FilterType::NIGHT_VISION) {
                float luma = 0.114f * srcRow[idx] + 0.587f * srcRow[idx + 1] + 0.299f * srcRow[idx + 2];
                // Ruído determinístico leve
                unsigned int hash = (x * 73856093u) ^ (y * 19349663u);
                float noise = ((hash % 31) - 15) * 1.2f;
                // Vinheta circular
                float nx = (x - cols * 0.5f) / (cols * 0.5f);
                float ny = (y - rows * 0.5f) / (rows * 0.5f);
                float vig = std::max(0.0f, 1.0f - 0.55f * (nx * nx + ny * ny));
                float amp = (luma * 1.45f + noise) * vig;
                dstRow[idx]     = clampUchar(static_cast<int>(amp * 0.22f));
                dstRow[idx + 1] = clampUchar(static_cast<int>(amp));
                dstRow[idx + 2] = clampUchar(static_cast<int>(amp * 0.18f));
            }
            else if (filter == FilterType::TUNNEL) {
                float cx = cols * 0.5f, cy = rows * 0.5f;
                float dx = x - cx, dy = y - cy;
                float r = std::sqrt(dx * dx + dy * dy);
                float theta = std::atan2(dy, dx);
                float u = (theta + PI) / (2.0f * PI);
                float v = std::fmod(220.0f / (r + 25.0f), 1.0f);
                int sx = std::max(0, std::min(cols - 1, static_cast<int>(u * (cols - 1))));
                int sy = std::max(0, std::min(rows - 1, static_cast<int>(v * (rows - 1))));
                const uchar* p = in.ptr<uchar>(sy) + sx * 3;
                dstRow[idx] = p[0]; dstRow[idx + 1] = p[1]; dstRow[idx + 2] = p[2];
            }
        }
    }
}

ExecMetrics applyFilterCPU(const cv::Mat& input, cv::Mat& output, FilterType filter, ProcessMode mode) {
    ExecMetrics metrics;
    if (input.empty()) return metrics;

    if (filter == FilterType::NONE) {
        input.copyTo(output);
        return metrics;
    }

    output.create(input.size(), input.type());
    int rows = input.rows;

    auto t0 = std::chrono::high_resolution_clock::now();

    if (mode == ProcessMode::CPU_SEQUENTIAL) {
        processRange(input, output, filter, 0, rows);
    }
    else if (mode == ProcessMode::CPU_OPENMP) {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < rows; ++y) {
            processRange(input, output, filter, y, y + 1);
        }
    }
    else if (mode == ProcessMode::CPU_MULTITHREAD) {
        unsigned int numThreads = std::thread::hardware_concurrency();
        if (numThreads == 0) numThreads = 4;

        std::vector<std::thread> threads;
        int chunk = rows / numThreads;

        for (unsigned int i = 0; i < numThreads; ++i) {
            int yStart = i * chunk;
            int yEnd = (i == numThreads - 1) ? rows : (i + 1) * chunk;
            threads.emplace_back(processRange, std::cref(input), std::ref(output), filter, yStart, yEnd);
        }
        for (auto& t : threads) {
            t.join();
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    metrics.totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    metrics.computeMs = metrics.totalMs;
    return metrics;
}
