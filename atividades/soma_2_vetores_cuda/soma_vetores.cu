/**
 * Atividade: Soma de Dois Vetores em CUDA C (Distribuicao por Blocos)
 *
 * Objetivo:
 * Realizar a soma de dois vetores de inteiros C[i] = A[i] + B[i] na GPU
 * utilizando N blocos com apenas 1 thread por bloco (<<<N, 1>>>),
 * identificando o elemento de cada bloco por meio de blockIdx.x.
 */

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// Quantidade de elementos dos vetores
#define N 10

// Macro auxiliar para verificacao de erros da API CUDA
#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "Erro CUDA em %s:%d -> %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

/**
 * Kernel CUDA executado na GPU (Device).
 * Cada bloco possui apenas 1 thread e processa um unico elemento do vetor,
 * indexado diretamente por blockIdx.x.
 */
__global__ void somaVetores(const int *A, const int *B, int *C, int n) {
    int i = blockIdx.x;

    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main(void) {
    size_t tamanhoBytes = N * sizeof(int);

    // 1. Alocacao de memoria no Host (CPU)
    int *h_A = (int *)malloc(tamanhoBytes);
    int *h_B = (int *)malloc(tamanhoBytes);
    int *h_C = (int *)malloc(tamanhoBytes);

    if (h_A == NULL || h_B == NULL || h_C == NULL) {
        fprintf(stderr, "Erro ao alocar memoria no Host (CPU).\n");
        return EXIT_FAILURE;
    }

    // 2. Inicializacao dos vetores de entrada A e B no Host
    for (int i = 0; i < N; i++) {
        h_A[i] = i + 1;        // Ex.: 1, 2, 3, ..., 10
        h_B[i] = (i + 1) * 10; // Ex.: 10, 20, 30, ..., 100
        h_C[i] = 0;
    }

    // 3. Alocacao de memoria no Device (GPU)
    int *d_A = NULL;
    int *d_B = NULL;
    int *d_C = NULL;

    CHECK_CUDA(cudaMalloc((void **)&d_A, tamanhoBytes));
    CHECK_CUDA(cudaMalloc((void **)&d_B, tamanhoBytes));
    CHECK_CUDA(cudaMalloc((void **)&d_C, tamanhoBytes));

    // 4. Copia dos vetores A e B do Host (CPU) para o Device (GPU)
    CHECK_CUDA(cudaMemcpy(d_A, h_A, tamanhoBytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, tamanhoBytes, cudaMemcpyHostToDevice));

    // 5. Lancamento do kernel na GPU:
    //    - N blocos na grade (gridDim.x = N)
    //    - 1 unica thread por bloco (blockDim.x = 1)
    int numBlocos = N;
    int threadsPorBloco = 1;

    printf("Executando kernel CUDA com <<<%d blocos, %d thread por bloco>>>...\n\n",
           numBlocos, threadsPorBloco);

    somaVetores<<<numBlocos, threadsPorBloco>>>(d_A, d_B, d_C, N);

    // Verifica erros no lancamento e aguarda o termino da execucao na GPU
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // 6. Copia do vetor resultado C do Device (GPU) de volta para o Host (CPU)
    CHECK_CUDA(cudaMemcpy(h_C, d_C, tamanhoBytes, cudaMemcpyDeviceToHost));

    // 7. Exibicao e validacao dos resultados
    int sucesso = 1;
    printf("Indice (blockIdx.x) |   A[i] +   B[i] =   C[i]\n");
    printf("-----------------------------------------------\n");
    for (int i = 0; i < N; i++) {
        printf("Bloco %2d            | %6d + %6d = %6d\n",
               i, h_A[i], h_B[i], h_C[i]);

        if (h_C[i] != h_A[i] + h_B[i]) {
            fprintf(stderr, "Erro de validacao no indice %d: esperado %d, obtido %d\n",
                    i, h_A[i] + h_B[i], h_C[i]);
            sucesso = 0;
        }
    }
    printf("-----------------------------------------------\n");

    if (sucesso) {
        printf("Resultado validado com sucesso! Todos os %d elementos estao corretos.\n", N);
    }

    // 8. Liberacao da memoria alocada no Device (GPU) e no Host (CPU)
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));

    free(h_A);
    free(h_B);
    free(h_C);

    return sucesso ? EXIT_SUCCESS : EXIT_FAILURE;
}
