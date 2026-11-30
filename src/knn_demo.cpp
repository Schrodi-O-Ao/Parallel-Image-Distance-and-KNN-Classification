#include "common.hpp"
#include "knn_classifier.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

using namespace cis6007;

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " <cifar_data_directory> [--num-images N] [--threads T] [--quiet]\n"
              << "  N defaults to 150. Set to 0 to classify all 10,000 test images.\n"
              << "Example: " << prog << " data/cifar-10-batches-bin --num-images 0 --quiet\n\n";
}

int main(int argc, char* argv[]) {
    std::cout << "========================================\n";
    std::cout << "CIS6007 - KNN Classification on CIFAR-10\n";
    std::cout << "Student ID: ST20290339\n";
    std::cout << "========================================\n\n";

    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string data_path = argv[1];
    int requested_n = 150;
    unsigned int hw_threads = std::thread::hardware_concurrency();
    int requested_threads = hw_threads > 0 ? static_cast<int>(hw_threads) : 4;
    bool quiet = false;

    // Parse optional CLI flags for sample size, worker threads, and concise output.
    for (int a = 2; a < argc; ++a) {
        if (std::strcmp(argv[a], "--num-images") == 0 && a + 1 < argc) {
            requested_n = std::atoi(argv[++a]);
            if (requested_n < 0) requested_n = 0;
        } else if (std::strcmp(argv[a], "--threads") == 0 && a + 1 < argc) {
            requested_threads = std::max(1, std::atoi(argv[++a]));
        } else if (std::strcmp(argv[a], "--quiet") == 0) {
            quiet = true;
        }
    }

    try {
        // Use outer-loop parallelism across test images so inner comparisons stay sequential.
        knn::KNNClassifier classifier(5, 1);

        std::cout << "Loading CIFAR-10 dataset from:\n";
        std::cout << "  " << data_path << "\n\n";

        classifier.load_training_data(data_path);
        std::cout << "Training images loaded: " << classifier.get_training_images().size() << "\n\n";

        classifier.load_test_data(data_path);
        std::cout << "Test images loaded: " << classifier.get_test_images().size() << "\n\n";

        const auto& test_images = classifier.get_test_images();
        int num_to_classify = (requested_n == 0)
            ? static_cast<int>(test_images.size())
            : std::min(requested_n, static_cast<int>(test_images.size()));

        if (num_to_classify < 500) {
            std::cout << "WARNING: n=" << num_to_classify
                      << " is a small sample; the accuracy estimate will have wide error bars.\n\n";
        }

        std::cout << "========================================\n";
        std::cout << "Classifying first " << num_to_classify << " test images (k=5, threads=" << requested_threads << ")\n";
        std::cout << "========================================\n\n";

        std::vector<DistanceResult> results(num_to_classify);
        std::atomic<int> next_idx(0);
        std::atomic<int> completed(0);
        const int workers = std::min(requested_threads, std::max(1, num_to_classify));
        std::vector<std::thread> pool;
        pool.reserve(workers);

        const auto classification_start = std::chrono::steady_clock::now();
        for (int w = 0; w < workers; ++w) {
            pool.emplace_back([&]() {
                while (true) {
                    int i = next_idx.fetch_add(1);
                    if (i >= num_to_classify) break;
                    results[i] = classifier.classify(test_images[i]);
                    int done = completed.fetch_add(1) + 1;
                    if (quiet && (done % 1000 == 0 || done == num_to_classify)) {
                        std::cout << "Progress: " << done << "/" << num_to_classify << " images\n";
                    }
                }
            });
        }
        for (auto& t : pool) {
            t.join();
        }
        const auto classification_end = std::chrono::steady_clock::now();
        const auto elapsed_ms = std::chrono::duration<double, std::milli>(
            classification_end - classification_start
        ).count();

        int correct = 0;
        std::array<int, CIFAR_CLASSES> class_total{};
        std::array<int, CIFAR_CLASSES> class_correct{};

        for (int i = 0; i < num_to_classify; ++i) {
            const auto& test_img = test_images[i];
            const auto& result = results[i];
            if (test_img.label >= 0 && test_img.label < CIFAR_CLASSES) {
                class_total[test_img.label]++;
                if (result.label == test_img.label) {
                    class_correct[test_img.label]++;
                }
            }
            if (result.label == test_img.label) {
                correct++;
            }
            if (!quiet) {
                std::string true_name = (test_img.label >= 0 && static_cast<size_t>(test_img.label) < CIFAR_CLASS_NAMES.size())
                    ? CIFAR_CLASS_NAMES[test_img.label] : "unknown";
                std::cout << "Image " << (i + 1) << ":\n";
                std::cout << "  True label: " << test_img.label << " (" << true_name << ")\n";
                std::cout << "  Predicted: " << result.label << " (" << result.label_name << ")\n";
                std::cout << "  RMS pixel difference: " << std::fixed << std::setprecision(4)
                          << result.distance << "% of the 8-bit channel range\n";
                std::cout << "  Vote confidence: " << std::fixed << std::setprecision(1)
                          << result.vote_confidence << "%\n";
                std::cout << "  Status: " << (result.label == test_img.label ? "CORRECT" : "INCORRECT") << "\n\n";
            }
        }

        double accuracy = static_cast<double>(correct) / num_to_classify;
        double se = std::sqrt(accuracy * (1.0 - accuracy) / num_to_classify);

        std::cout << "========================================\n";
        std::cout << "Demo Results\n";
        std::cout << "========================================\n";
        std::cout << "Classified: " << num_to_classify << " images\n";
        std::cout << "Correct:    " << correct << "\n";
        std::cout << "Accuracy:   " << std::fixed << std::setprecision(2)
                  << (accuracy * 100.0) << "% +/- "
                  << std::setprecision(2) << (se * 100.0)
                  << "% (n=" << num_to_classify << ")\n\n";
        std::cout << "Per-class accuracy:\n";
        for (int c = 0; c < CIFAR_CLASSES; ++c) {
            double pct = class_total[c] > 0 ? (100.0 * class_correct[c] / class_total[c]) : 0.0;
            std::cout << "  " << std::left << std::setw(12) << CIFAR_CLASS_NAMES[c]
                      << std::right << std::setw(4) << class_correct[c] << "/" << std::setw(4) << class_total[c]
                      << " (" << std::fixed << std::setprecision(2) << pct << "%)\n";
        }
        std::cout << "\nClassification runtime: " << std::fixed << std::setprecision(2)
                  << elapsed_ms << " ms (" << std::setprecision(1)
                  << (elapsed_ms / 1000.0) << " s) for "
                  << num_to_classify << " test images\n";
        std::cout << "Average per image:      " << std::setprecision(2)
                  << (elapsed_ms / num_to_classify) << " ms\n\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
