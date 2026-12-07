#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <cstring>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

const int CHANNELS = 3;

void apply_green_filter_range(unsigned char* img, int width, int start_row, int end_row) {
    for (int y = start_row; y < end_row; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = (y * width + x) * CHANNELS;
            img[idx] = 0;
            img[idx + 2] = 0;
        }
    }
}

void apply_invert_filter_range(unsigned char* img, int width, int start_row, int end_row) {
    for (int y = start_row; y < end_row; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = (y * width + x) * CHANNELS;
            img[idx] = 255 - img[idx];
            img[idx + 1] = 255 - img[idx + 1];
            img[idx + 2] = 255 - img[idx + 2];
        }
    }
}

void process_sequential(unsigned char* img, int width, int height, bool invert) {
    if (invert) apply_invert_filter_range(img, width, 0, height);
    else apply_green_filter_range(img, width, 0, height);
}

void process_multithread(unsigned char* img, int width, int height, int num_threads, bool invert) {
    num_threads = std::max(1, std::min(num_threads, height));
    std::vector<std::thread> threads;
    int rows_per_thread = height / num_threads;

    for (int t = 0; t < num_threads; ++t) {
        int start_row = t * rows_per_thread;
        int end_row = (t == num_threads - 1) ? height : start_row + rows_per_thread;
        if (invert) threads.emplace_back(apply_invert_filter_range, img, width, start_row, end_row);
        else threads.emplace_back(apply_green_filter_range, img, width, start_row, end_row);
    }
    for (auto& th : threads) if (th.joinable()) th.join();
}

int main() {
    const char* input_filename = "imagem.jpg";
    int width = 0, height = 0, bpp = 0;

    unsigned char* original_img = stbi_load(input_filename, &width, &height, &bpp, STBI_rgb);
    if (!original_img) {
        std::cerr << "Erro ao carregar '" << input_filename
                  << "'. Verifique se o arquivo existe na pasta do projeto.\\n";
        return 1;
    }

    size_t img_size = static_cast<size_t>(width) * height * CHANNELS;
    std::cout << "Imagem carregada: " << width << "x" << height
              << " | Canais originais: " << bpp << "\\n";

    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4;
    std::cout << "Threads utilizadas no modo paralelo: " << num_threads << "\\n\\n";

    std::vector<unsigned char> buffer(img_size);

    std::memcpy(buffer.data(), original_img, img_size);
    auto start_seq_green = std::chrono::high_resolution_clock::now();
    process_sequential(buffer.data(), width, height, false);
    auto end_seq_green = std::chrono::high_resolution_clock::now();
    stbi_write_jpg("saida_verde_seq.jpg", width, height, CHANNELS, buffer.data(), 100);

    std::memcpy(buffer.data(), original_img, img_size);
    auto start_mt_green = std::chrono::high_resolution_clock::now();
    process_multithread(buffer.data(), width, height, num_threads, false);
    auto end_mt_green = std::chrono::high_resolution_clock::now();
    stbi_write_png("saida_verde_mt.png", width, height, CHANNELS, buffer.data(), width * CHANNELS);

    std::memcpy(buffer.data(), original_img, img_size);
    auto start_seq_inv = std::chrono::high_resolution_clock::now();
    process_sequential(buffer.data(), width, height, true);
    auto end_seq_inv = std::chrono::high_resolution_clock::now();
    stbi_write_jpg("saida_invertida_seq.jpg", width, height, CHANNELS, buffer.data(), 100);

    std::memcpy(buffer.data(), original_img, img_size);
    auto start_mt_inv = std::chrono::high_resolution_clock::now();
    process_multithread(buffer.data(), width, height, num_threads, true);
    auto end_mt_inv = std::chrono::high_resolution_clock::now();
    stbi_write_png("saida_invertida_mt.png", width, height, CHANNELS, buffer.data(), width * CHANNELS);

    using ms = std::chrono::duration<double, std::milli>;
    double seq_green = ms(end_seq_green - start_seq_green).count();
    double mt_green = ms(end_mt_green - start_mt_green).count();
    double seq_inv = ms(end_seq_inv - start_seq_inv).count();
    double mt_inv = ms(end_mt_inv - start_mt_inv).count();

    std::cout << "=== RESULTADOS DE DESEMPENHO ===\\n";
    std::cout << "[Filtro Verde]     Sequencial: " << seq_green << " ms | Multithread: "
              << mt_green << " ms | Speedup: " << (mt_green > 0 ? seq_green / mt_green : 0) << "x\\n";
    std::cout << "[Filtro Invertido] Sequencial: " << seq_inv << " ms | Multithread: "
              << mt_inv << " ms | Speedup: " << (mt_inv > 0 ? seq_inv / mt_inv : 0) << "x\\n";

    stbi_image_free(original_img);
    return 0;
}
