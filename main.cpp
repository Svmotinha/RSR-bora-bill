#include <QApplication>
#include <QMainWindow>
#include <QWidget>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QGridLayout>
#include <QPushButton>
#include <QComboBox>
#include <QLabel>
#include <QFileDialog>
#include <QMessageBox>
#include <QTimer>
#include <QGroupBox>
#include <QString>

#include <opencv2/opencv.hpp>
#include "filters.h"

class FilterApp : public QMainWindow {
public:
    FilterApp() {
        setWindowTitle("Comparador de Filtros - CPU (Seq/OpenMP/Threads) vs GPU (CUDA)");
        resize(1320, 800);

        auto* central = new QWidget(this);
        auto* mainLayout = new QVBoxLayout(central);

        // --- Barra Superior ---
        auto* topLayout = new QHBoxLayout();
        auto* btnLoad = new QPushButton("Carregar Imagem");
        btnWebcam = new QPushButton("Iniciar Webcam");
        auto* btnBenchmark = new QPushButton("Rodar Benchmark (Comparar Todos)");

        modeCombo = new QComboBox();
        modeCombo->addItem("CPU - Sequencial", static_cast<int>(ProcessMode::CPU_SEQUENTIAL));
        modeCombo->addItem("CPU - Paralelo (OpenMP)", static_cast<int>(ProcessMode::CPU_OPENMP));
        modeCombo->addItem("CPU - Multithread (std::thread)", static_cast<int>(ProcessMode::CPU_MULTITHREAD));
        modeCombo->addItem("GPU - CUDA", static_cast<int>(ProcessMode::GPU_CUDA));

        topLayout->addWidget(btnLoad);
        topLayout->addWidget(btnWebcam);
        topLayout->addWidget(new QLabel("Processamento:"));
        topLayout->addWidget(modeCombo);
        topLayout->addWidget(btnBenchmark);
        mainLayout->addLayout(topLayout);

        // --- Grade de Botões de Filtros (3 linhas x 8 colunas = 24 botões) ---
        auto* filterBox = new QGroupBox("Filtros Disponíveis");
        auto* filterLayout = new QGridLayout(filterBox);

        int btnIndex = 0;
        auto addFilterBtn = [&](const QString& name, FilterType type, bool highlight = false) {
            auto* btn = new QPushButton(name);
            if (highlight) {
                btn->setStyleSheet("QPushButton { font-weight: bold; }");
            }
            connect(btn, &QPushButton::clicked, this, [this, type]() {
                currentFilter = type;
                processCurrentFrame();
            });
            filterLayout->addWidget(btn, btnIndex / 8, btnIndex % 8);
            ++btnIndex;
        };

        // Linha 1: Básicos e Convoluções
        addFilterBtn("Original", FilterType::NONE);
        addFilterBtn("Escala de Cinza", FilterType::GRAYSCALE);
        addFilterBtn("Negativo", FilterType::INVERT);
        addFilterBtn("Sépia", FilterType::SEPIA);
        addFilterBtn("Nitidez", FilterType::SHARPEN);
        addFilterBtn("Laplaciano", FilterType::LAPLACIAN);
        addFilterBtn("Sobel", FilterType::SOBEL);
        addFilterBtn("Blur 5x5", FilterType::BLUR_5X5);

        // Linha 2: Pesados e Artísticos I
        addFilterBtn("Gaussiano 9x9", FilterType::GAUSSIAN_9X9);
        addFilterBtn("Mediana 5x5", FilterType::MEDIAN_5X5);
        addFilterBtn("Pintura a Óleo", FilterType::OIL_PAINT);
        addFilterBtn("Cartoon", FilterType::CARTOON);
        addFilterBtn("Redemoinho", FilterType::SWIRL);
        addFilterBtn("Glitch RGB", FilterType::GLITCH_RGB);
        addFilterBtn("Visão Térmica", FilterType::THERMAL);
        addFilterBtn("Pixel Art", FilterType::PIXELATE);

        // Linha 3: Criativos e Ópticos
        addFilterBtn("Caleidoscópio", FilterType::KALEIDOSCOPE, true);
        addFilterBtn("Olho de Peixe", FilterType::FISHEYE, true);
        addFilterBtn("Desenho a Lápis", FilterType::PENCIL_SKETCH, true);
        addFilterBtn("Meio-Tom (HQ)", FilterType::HALFTONE, true);
        addFilterBtn("Relevo Metálico", FilterType::EMBOSS, true);
        addFilterBtn("Ondas de Água", FilterType::RIPPLE, true);
        addFilterBtn("Visão Noturna", FilterType::NIGHT_VISION, true);
        addFilterBtn("Túnel Infinito", FilterType::TUNNEL, true);

        mainLayout->addWidget(filterBox);

        // --- Área de Exibição ---
        auto* imgLayout = new QHBoxLayout();
        lblOriginal = new QLabel("Imagem Original");
        lblFiltered = new QLabel("Imagem Filtrada");

        for (auto* lbl : {lblOriginal, lblFiltered}) {
            lbl->setAlignment(Qt::AlignCenter);
            lbl->setMinimumSize(540, 440);
            lbl->setStyleSheet("QLabel { background-color: #1e1e1e; color: #aaa; border: 1px solid #444; }");
        }

        imgLayout->addWidget(lblOriginal);
        imgLayout->addWidget(lblFiltered);
        mainLayout->addLayout(imgLayout, 1);

        // --- Rodapé ---
        lblMetrics = new QLabel("Tempo de execução: -- ms");
        lblMetrics->setStyleSheet("font-size: 14px; font-weight: bold; padding: 6px;");
        mainLayout->addWidget(lblMetrics);

        setCentralWidget(central);

        connect(btnLoad, &QPushButton::clicked, this, &FilterApp::loadImage);
        connect(btnWebcam, &QPushButton::clicked, this, &FilterApp::toggleWebcam);
        connect(btnBenchmark, &QPushButton::clicked, this, &FilterApp::runBenchmark);
        connect(modeCombo, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this](int) {
            processCurrentFrame();
        });

        webcamTimer = new QTimer(this);
        connect(webcamTimer, &QTimer::timeout, this, &FilterApp::updateWebcamFrame);
    }

    ~FilterApp() override {
        if (cap.isOpened()) cap.release();
    }

private:
    cv::Mat currentImage;
    cv::Mat filteredImage;
    cv::VideoCapture cap;
    QTimer* webcamTimer;

    FilterType currentFilter = FilterType::NONE;
    QComboBox* modeCombo;
    QPushButton* btnWebcam;
    QLabel* lblOriginal;
    QLabel* lblFiltered;
    QLabel* lblMetrics;

    QPixmap matToPixmap(const cv::Mat& mat, const QSize& targetSize) {
        cv::Mat rgb;
        cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
        QImage qimg(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888);
        return QPixmap::fromImage(qimg.copy()).scaled(targetSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    }

    void loadImage() {
        stopWebcam();
        QString file = QFileDialog::getOpenFileName(this, "Abrir Imagem", "", "Imagens (*.png *.jpg *.jpeg *.bmp)");
        if (file.isEmpty()) return;

        cv::Mat img = cv::imread(file.toStdString(), cv::IMREAD_COLOR);
        if (img.empty()) {
            QMessageBox::warning(this, "Erro", "Não foi possível carregar a imagem.");
            return;
        }
        currentImage = img;
        processCurrentFrame();
    }

    void toggleWebcam() {
        if (webcamTimer->isActive()) {
            stopWebcam();
        } else {
            if (!cap.open(0)) {
                QMessageBox::warning(this, "Erro", "Não foi possível abrir a webcam.");
                return;
            }
            btnWebcam->setText("Parar Webcam");
            webcamTimer->start(33);
        }
    }

    void stopWebcam() {
        if (webcamTimer->isActive()) {
            webcamTimer->stop();
            cap.release();
            btnWebcam->setText("Iniciar Webcam");
        }
    }

    void updateWebcamFrame() {
        cv::Mat frame;
        if (cap.read(frame) && !frame.empty()) {
            currentImage = frame;
            processCurrentFrame();
        }
    }

    void processCurrentFrame() {
        if (currentImage.empty()) return;

        ProcessMode mode = static_cast<ProcessMode>(modeCombo->currentData().toInt());
        ExecMetrics m;

        if (mode == ProcessMode::GPU_CUDA) {
            m = applyFilterCUDA(currentImage, filteredImage, currentFilter);
            lblMetrics->setText(QString("Modo: GPU (CUDA) | Tempo Total (c/ cópia): %1 ms | Kernel GPU: %2 ms | Resolução: %3x%4")
                                    .arg(m.totalMs, 0, 'f', 3)
                                    .arg(m.computeMs, 0, 'f', 3)
                                    .arg(currentImage.cols)
                                    .arg(currentImage.rows));
        } else {
            m = applyFilterCPU(currentImage, filteredImage, currentFilter, mode);
            lblMetrics->setText(QString("Modo: %1 | Tempo de Execução: %2 ms | Resolução: %3x%4")
                                    .arg(modeCombo->currentText())
                                    .arg(m.totalMs, 0, 'f', 3)
                                    .arg(currentImage.cols)
                                    .arg(currentImage.rows));
        }

        lblOriginal->setPixmap(matToPixmap(currentImage, lblOriginal->size()));
        lblFiltered->setPixmap(matToPixmap(filteredImage, lblFiltered->size()));
    }

    void runBenchmark() {
        if (currentImage.empty()) {
            QMessageBox::information(this, "Aviso", "Carregue uma imagem ou ligue a webcam primeiro.");
            return;
        }
        if (currentFilter == FilterType::NONE) {
            QMessageBox::information(this, "Aviso", "Selecione um filtro (ex: Caleidoscópio ou Pintura a Óleo) para comparar.");
            return;
        }

        cv::Mat tmp;
        applyFilterCUDA(currentImage, tmp, currentFilter);

        auto mSeq  = applyFilterCPU(currentImage, tmp, currentFilter, ProcessMode::CPU_SEQUENTIAL);
        auto mOmp  = applyFilterCPU(currentImage, tmp, currentFilter, ProcessMode::CPU_OPENMP);
        auto mThr  = applyFilterCPU(currentImage, tmp, currentFilter, ProcessMode::CPU_MULTITHREAD);
        auto mCuda = applyFilterCUDA(currentImage, tmp, currentFilter);

        QString report = QString(
            "Benchmark na resolução %1x%2:\n\n"
            "• CPU Sequencial:           %3 ms (1.00x)\n"
            "• CPU Paralelo (OpenMP):    %4 ms (%5x)\n"
            "• CPU Multithread:          %6 ms (%7x)\n"
            "• GPU CUDA (Total):         %8 ms (%9x)\n"
            "• GPU CUDA (Apenas Kernel): %10 ms (%11x)\n"
        )
        .arg(currentImage.cols).arg(currentImage.rows)
        .arg(mSeq.totalMs, 0, 'f', 3)
        .arg(mOmp.totalMs, 0, 'f', 3).arg(mSeq.totalMs / std::max(0.001, mOmp.totalMs), 0, 'f', 2)
        .arg(mThr.totalMs, 0, 'f', 3).arg(mSeq.totalMs / std::max(0.001, mThr.totalMs), 0, 'f', 2)
        .arg(mCuda.totalMs, 0, 'f', 3).arg(mSeq.totalMs / std::max(0.001, mCuda.totalMs), 0, 'f', 2)
        .arg(mCuda.computeMs, 0, 'f', 3).arg(mSeq.totalMs / std::max(0.001, mCuda.computeMs), 0, 'f', 2);

        QMessageBox::information(this, "Resultados do Benchmark", report);
    }
};

int main(int argc, char* argv[]) {
    QApplication app(argc, argv);
    FilterApp window;
    window.show();
    return app.exec();
}
