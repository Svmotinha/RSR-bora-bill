$conteudo = @'
# 🖼️ ImageFilterBench — Comparador de Filtros CPU vs. GPU (CUDA)

![Demonstração do ImageFilterBench](assets/preview.png)

Aplicativo desktop desenvolvido em **C++17**, **Qt 6**, **OpenCV** e **NVIDIA CUDA** para processamento de imagens e vídeo em tempo real (webcam), permitindo comparar o desempenho entre diferentes estratégias de paralelismo em **CPU** e **GPU**.

---

## 🚀 Modos de Execução e Benchmark

O sistema mede com precisão o tempo de execução (em milissegundos) e calcula o *speedup* relativo em relação à execução sequencial:

1. **CPU — Sequencial (`CPU_SEQUENTIAL`)**: Execução *single-thread* tradicional linha a linha.
2. **CPU — Paralelo OpenMP (`CPU_OPENMP`)**: Paralelização automática de laços utilizando diretivas `#pragma omp parallel for`.
3. **CPU — Multithread (`CPU_MULTITHREAD`)**: Divisão manual da imagem em blocos horizontais distribuídos entre os núcleos lógicos via `std::thread`.
4. **GPU — CUDA (`GPU_CUDA`)**: Execução massivamente paralela em kernel CUDA (blocos 2D de `16x16` threads), medindo separadamente:
   - **Tempo Total**: Alocação + transferência Host $\leftrightarrow$ Device + execução do kernel.
   - **Tempo Puro de Kernel**: Medido via `cudaEventElapsedTime`.

---

## 🎨 Filtros Disponíveis (24 Modos)

### Básicos e Ajustes de Cor
- **Original (`NONE`)**: Exibe a imagem sem alterações.
- **Escala de Cinza (`GRAYSCALE`)**: Conversão por luminância ponderada ($0.299R + 0.587G + 0.114B$).
- **Negativo (`INVERT`)**: Inversão linear dos canais RGB.
- **Sépia (`SEPIA`)**: Transformação matricial para tonalidade fotográfica envelhecida.
- **Visão Térmica (`THERMAL`)**: Mapeamento de luminância em gradiente infravermelho.
- **Visão Noturna (`NIGHT_VISION`)**: Amplificação fosforescente verde com ruído de sensor e vinheta circular.

### Convoluções e Detecção de Bordas
- **Nitidez (`SHARPEN`)**: Convolução $3 \times 3$ para realce de detalhes.
- **Bordas Laplaciano (`LAPLACIAN`)**: Operador de derivada segunda isotrópica $3 \times 3$.
- **Bordas Sobel (`SOBEL`)**: Magnitude do gradiente direcional horizontal e vertical ($G_x, G_y$).
- **Desfoque Box (`BLUR_5X5`)**: Média simples em janela $5 \times 5$.
- **Desfoque Gaussiano (`GAUSSIAN_9X9`)**: Convolução ponderada $9 \times 9$ (81 amostras por pixel).
- **Mediana (`MEDIAN_5X5`)**: Filtro não-linear de ordenação ($5 \times 5$) para remoção de ruído impulsivo (*sal e pimenta*).
- **Relevo Metálico (`EMBOSS`)**: Convolução direcional $3 \times 3$ com iluminação lateral.

### Artísticos, Ópticos e Distorções Espaciais
- **Pintura a Óleo (`OIL_PAINT`)**: Filtro de Kuwahara $7 \times 7$ baseado na variância de 4 quadrantes.
- **Efeito Cartoon (`CARTOON`)**: Posterização de cores combinada com contornos de Sobel.
- **Desenho a Lápis (`PENCIL_SKETCH`)**: Simulação de grafite via mistura *Color Dodge*.
- **Meio-Tom / HQ (`HALFTONE`)**: Retícula de pontos proporcionais à densidade local.
- **Pixel Art (`PIXELATE`)**: Amostragem em blocos de mosaico $12 \times 12$.
- **Glitch RGB (`GLITCH_RGB`)**: Aberração cromática com deslocamento senoidal dos canais e *scanlines* CRT.
- **Redemoinho (`SWIRL`)**: Distorção polar em espiral a partir do centro.
- **Ondas de Água (`RIPPLE`)**: Distorção senoidal bidimensional.
- **Caleidoscópio (`KALEIDOSCOPE`)**: Espelhamento simétrico em 8 setores angulares.
- **Olho de Peixe (`FISHEYE`)**: Distorção radial de lente grande-angular.
- **Túnel Infinito (`TUNNEL`)**: Mapeamento logarítmico-polar contínuo.

---

## 🛠️ Estrutura do Projeto

```text
ProjetoFiltros/
├── assets/
│   └── preview.png     # Captura de tela da interface
├── CMakeLists.txt      # Configuração de build (CMake, CUDA, OpenCV, Qt6, OpenMP)
├── filters.h           # Definições de enums (FilterType, ProcessMode) e métricas
├── filters_cpu.cpp     # Implementações Sequencial, OpenMP e std::thread
├── filters_cuda.cu     # Kernels CUDA (__global__) e gerenciamento de memória GPU
├── main.cpp            # Interface gráfica Qt6, captura de webcam e benchmark
└── .gitignore          # Exclusão de binários e diretório build/
