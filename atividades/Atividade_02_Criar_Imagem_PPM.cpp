// ============================================================================
// PAVIC LAB 2026 - Programacao Paralela
// Atividade 02: Criar Imagem PPM em C++
// ============================================================================

#include <iostream>
#include <fstream>
#include <chrono>

using namespace std;
using namespace std::chrono;

void exibirCabecalho() {
    cout << "----------------------------------------------------------------------" << endl;
    cout << "------------------------     PAVIC LAB 2026     ----------------------" << endl;
    cout << "------------------------  Programacao Paralela  ----------------------" << endl;
    cout << "----------------------------------------------------------------------" << endl;
    cout << "                 Atividade 02: Criar Imagem PPM (C++)                 " << endl;
    cout << "----------------------------------------------------------------------" << endl;
    cout << endl;
}

int main() {
    exibirCabecalho();

    // Definicao das dimensoes e valor maximo de cor (0 a 255)
    const int width = 256;
    const int height = 256;
    const int max_color = 255;
    const string nome_arquivo = "imagem_atividade_02.ppm";

    // ofstream: fluxo de saida para escrita da imagem em arquivo
    ofstream image(nome_arquivo);

    if (!image.is_open()) {
        cerr << "Erro: Nao foi possivel criar o arquivo " << nome_arquivo << endl;
        return 1;
    }

    auto inicio = high_resolution_clock::now();

    // ------------------------------------------------------------------------
    // TASK 1: Criar Cabecalho (Header) da Imagem PPM
    // Formato P3 (ASCII), Largura x Altura, Valor Maximo RGB
    // ------------------------------------------------------------------------
    cout << "[1/2] Escrevendo cabecalho PPM (P3, " << width << "x" << height << ", " << max_color << ")..." << endl;
    image << "P3\n";
    image << width << " " << height << "\n";
    image << max_color << "\n";

    // ------------------------------------------------------------------------
    // TASK 2: Criar Corpo (Body) da Imagem PPM
    // Percorre linhas (y: altura) e colunas (x: largura) gerando pixels RGB
    // ------------------------------------------------------------------------
    cout << "[2/2] Gerando pixels RGB da imagem..." << endl;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int r = (x * max_color) / (width - 1);          // Gradiente horizontal no canal Vermelho
            int g = (y * max_color) / (height - 1);         // Gradiente vertical no canal Verde
            int b = ((x + y) * max_color) / (width + height - 2); // Gradiente diagonal no canal Azul

            image << r << " " << g << " " << b << " ";
        }
        image << "\n";
    }

    image.close();

    auto fim = high_resolution_clock::now();
    auto duracao = duration_cast<milliseconds>(fim - inicio);

    cout << endl;
    cout << "Imagem '" << nome_arquivo << "' criada com sucesso!" << endl;
    cout << "Total de pixels gerados: " << (width * height) << endl;
    cout << "Tempo de execucao: " << duracao.count() << " ms" << endl;
    cout << "----------------------------------------------------------------------" << endl;

    return 0;
}
