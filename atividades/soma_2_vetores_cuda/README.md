# Soma de Dois Vetores em CUDA C (`blockIdx.x`)

## Objetivo

Implementar em **CUDA C** a soma de dois vetores de números inteiros (`C[i] = A[i] + B[i]`) utilizando apenas a distribuição de trabalho entre **blocos**, com **uma única thread por bloco** (`<<<N, 1>>>`).

## Como Funciona

1. **Alocação e inicialização no Host (CPU)**: Os vetores `h_A`, `h_B` e `h_C` são alocados na memória RAM e preenchidos com valores inteiros.
2. **Alocação e transferência para o Device (GPU)**: Os vetores `d_A`, `d_B` e `d_C` são alocados na memória global da GPU com `cudaMalloc`, e os dados de entrada são copiados via `cudaMemcpy(..., cudaMemcpyHostToDevice)`.
3. **Execução paralela por blocos**:
   - O kernel `somaVetores<<<N, 1>>>(d_A, d_B, d_C, N)` é lançado com `N` blocos e `1` thread por bloco.
   - Dentro do kernel, cada bloco obtém seu índice usando `int i = blockIdx.x;` e calcula `C[i] = A[i] + B[i]`.
4. **Cópia do resultado e limpeza**: O vetor `d_C` é copiado de volta para `h_C` (`cudaMemcpyDeviceToHost`), validado na CPU e toda a memória alocada (`cudaFree` e `free`) é liberada.

## Compilação e Execução

### Localmente (com NVIDIA CUDA Toolkit instalado)

No Linux / WSL:
```bash
nvcc soma_vetores.cu -o soma_vetores
./soma_vetores
```

No Windows (Prompt de Comando / PowerShell com MSVC + CUDA):
```powershell
nvcc soma_vetores.cu -o soma_vetores.exe
.\soma_vetores.exe
```