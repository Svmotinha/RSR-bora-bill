#pragma once
#include <opencv2/opencv.hpp>

enum class FilterType {
    NONE = 0,
    GRAYSCALE,
    INVERT,
    SEPIA,
    SHARPEN,
    LAPLACIAN,
    BLUR_5X5,
    GAUSSIAN_9X9,
    MEDIAN_5X5,
    SOBEL,
    OIL_PAINT,
    CARTOON,
    SWIRL,
    GLITCH_RGB,
    THERMAL,
    PIXELATE,
    KALEIDOSCOPE,
    FISHEYE,
    PENCIL_SKETCH,
    HALFTONE,
    EMBOSS,
    RIPPLE,
    NIGHT_VISION,
    TUNNEL
};

enum class ProcessMode {
    CPU_SEQUENTIAL = 0,
    CPU_OPENMP,
    CPU_MULTITHREAD,
    GPU_CUDA
};

struct ExecMetrics {
    double totalMs = 0.0;
    double computeMs = 0.0;
};

ExecMetrics applyFilterCPU(const cv::Mat& input, cv::Mat& output, FilterType filter, ProcessMode mode);
ExecMetrics applyFilterCUDA(const cv::Mat& input, cv::Mat& output, FilterType filter);
