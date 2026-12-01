@'
# ðŸ–¼ï¸ ImageFilterBench â€” Comparador de Filtros CPU vs. GPU (CUDA)

![Demonstração do ImageFilterBench](assets/preview.png)

Aplicativo desktop desenvolvido em **C++17**, **Qt 6**, **OpenCV** e **NVIDIA CUDA** para processamento de imagens e vÃ­deo em tempo real (webcam), permitindo comparar o desempenho entre diferentes estratÃ©gias de paralelismo em **CPU** e **GPU**.

---

## ðŸš€ Modos de ExecuÃ§Ã£o e Benchmark

![Demonstração do ImageFilterBench](assets/preview.png)

O sistema mede com precisÃ£o o tempo de execuÃ§Ã£o (em milissegundos) e calcula o *speedup* relativo em relaÃ§Ã£o Ã  execuÃ§Ã£o sequencial:

1. **CPU â€” Sequencial (`CPU_SEQUENTIAL`)**: ExecuÃ§Ã£o *single-thread* tradicional linha a linha.
2. **CPU â€” Paralelo OpenMP (`CPU_OPENMP`)**: ParalelizaÃ§Ã£o automÃ¡tica de laÃ§os utilizando diretivas `#pragma omp parallel for`.
3. **CPU â€” Multithread (`CPU_MULTITHREAD`)**: DivisÃ£o manual da imagem em blocos horizontais distribuÃ­dos entre os nÃºcleos lÃ³gicos via `std::thread`.
4. **GPU â€” CUDA (`GPU_CUDA`)**: ExecuÃ§Ã£o massivamente paralela em kernel CUDA (blocos 2D de `16x16` threads), medindo separadamente:
   - **Tempo Total**: AlocaÃ§Ã£o + transferÃªncia Host $\leftrightarrow$ Device + execuÃ§Ã£o do kernel.
   - **Tempo Puro de Kernel**: Medido via `cudaEventElapsedTime`.

---

## ðŸŽ¨ Filtros DisponÃ­veis (24 Modos)

![Demonstração do ImageFilterBench](assets/preview.png)

### BÃ¡sicos e Ajustes de Cor

![Demonstração do ImageFilterBench](assets/preview.png)
- **Original (`NONE`)**: Exibe a imagem sem alteraÃ§Ãµes.
- **Escala de Cinza (`GRAYSCALE`)**: ConversÃ£o por luminÃ¢ncia ponderada ($0.299R + 0.587G + 0.114B$).
- **Negativo (`INVERT`)**: InversÃ£o linear dos canais RGB.
- **SÃ©pia (`SEPIA`)**: TransformaÃ§Ã£o matricial para tonalidade fotogrÃ¡fica envelhecida.
- **VisÃ£o TÃ©rmica (`THERMAL`)**: Mapeamento de luminÃ¢ncia em gradiente infravermelho.
- **VisÃ£o Noturna (`NIGHT_VISION`)**: AmplificaÃ§Ã£o fosforescente verde com ruÃ­do de sensor e vinheta circular.

### ConvoluÃ§Ãµes e DetecÃ§Ã£o de Bordas

![Demonstração do ImageFilterBench](assets/preview.png)
- **Nitidez (`SHARPEN`)**: ConvoluÃ§Ã£o $3 \times 3$ para realce de detalhes.
- **Bordas Laplaciano (`LAPLACIAN`)**: Operador de derivada segunda isotrÃ³pica $3 \times 3$.
- **Bordas Sobel (`SOBEL`)**: Magnitude do gradiente direcional horizontal e vertical ($G_x, G_y$).
- **Desfoque Box (`BLUR_5X5`)**: MÃ©dia simples em janela $5 \times 5$.
- **Desfoque Gaussiano (`GAUSSIAN_9X9`)**: ConvoluÃ§Ã£o ponderada $9 \times 9$ (81 amostras por pixel).
- **Mediana (`MEDIAN_5X5`)**: Filtro nÃ£o-linear de ordenaÃ§Ã£o ($5 \times 5$) para remoÃ§Ã£o de ruÃ­do impulsivo (*sal e pimenta*).
- **Relevo MetÃ¡lico (`EMBOSS`)**: ConvoluÃ§Ã£o direcional $3 \times 3$ com iluminaÃ§Ã£o lateral.

### ArtÃ­sticos, Ã“pticos e DistorÃ§Ãµes Espaciais

![Demonstração do ImageFilterBench](assets/preview.png)
- **Pintura a Ã“leo (`OIL_PAINT`)**: Filtro de Kuwahara $7 \times 7$ baseado na variÃ¢ncia de 4 quadrantes.
- **Efeito Cartoon (`CARTOON`)**: PosterizaÃ§Ã£o de cores combinada com contornos de Sobel.
- **Desenho a LÃ¡pis (`PENCIL_SKETCH`)**: SimulaÃ§Ã£o de grafite via mistura *Color Dodge*.
- **Meio-Tom / HQ (`HALFTONE`)**: RetÃ­cula de pontos proporcionais Ã  densidade local.
- **Pixel Art (`PIXELATE`)**: Amostragem em blocos de mosaico $12 \times 12$.
- **Glitch RGB (`GLITCH_RGB`)**: AberraÃ§Ã£o cromÃ¡tica com deslocamento senoidal dos canais e *scanlines* CRT.
- **Redemoinho (`SWIRL`)**: DistorÃ§Ã£o polar em espiral a partir do centro.
- **Ondas de Ãgua (`RIPPLE`)**: DistorÃ§Ã£o senoidal bidimensional.
- **CaleidoscÃ³pio (`KALEIDOSCOPE`)**: Espelhamento simÃ©trico em 8 setores angulares.
- **Olho de Peixe (`FISHEYE`)**: DistorÃ§Ã£o radial de lente grande-angular.
- **TÃºnel Infinito (`TUNNEL`)**: Mapeamento logarÃ­tmico-polar contÃ­nuo.

---

## ðŸ› ï¸ Estrutura do Projeto

![Demonstração do ImageFilterBench](assets/preview.png)

```text
ProjetoFiltros/
â”œâ”€â”€ CMakeLists.txt      # ConfiguraÃ§Ã£o de build (CMake, CUDA, OpenCV, Qt6, OpenMP)

![Demonstração do ImageFilterBench](assets/preview.png)
â”œâ”€â”€ filters.h           # DefiniÃ§Ãµes de enums (FilterType, ProcessMode) e mÃ©tricas

![Demonstração do ImageFilterBench](assets/preview.png)
â”œâ”€â”€ filters_cpu.cpp     # ImplementaÃ§Ãµes Sequencial, OpenMP e std::thread

![Demonstração do ImageFilterBench](assets/preview.png)
â”œâ”€â”€ filters_cuda.cu     # Kernels CUDA (__global__) e gerenciamento de memÃ³ria GPU

![Demonstração do ImageFilterBench](assets/preview.png)
â”œâ”€â”€ main.cpp            # Interface grÃ¡fica Qt6, captura de webcam e benchmark

![Demonstração do ImageFilterBench](assets/preview.png)
â””â”€â”€ .gitignore          # ExclusÃ£o de binÃ¡rios e diretÃ³rio build/

![Demonstração do ImageFilterBench](assets/preview.png)

