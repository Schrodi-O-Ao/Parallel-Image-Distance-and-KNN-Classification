#include "common.hpp"
#include "knn_classifier.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <cstring>

using namespace cis6007;

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " <cifar_data_directory> [--num-images N]\n"
              << "  N defaults to 150.  Set to 0 to classify all 10,000 test images.\n"
              << "Example: " << prog << " data/cifar-10-batches-bin --num-images 500\n\n";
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
    int requested_n = 150; // default

    // Parse optional --num-images N
    for (int a = 2; a < argc; ++a) {
        if (std::strcmp(argv[a], "--num-images") == 0 && a + 1 < argc) {
            requested_n = std::atoi(argv[++a]);
            if (requested_n < 0) requested_n = 0;
        }
    }

    try {
        // Create KNN classifier (k=5, 4 worker threads for distance computation)
        knn::KNNClassifier classifier(5, 4);

        std::cout << "Loading CIFAR-10 dataset from:\n";
        std::cout << "  " << data_path << "\n\n";

        // Load training data
        std::cout << "Loading training data...\n";
        classifier.load_training_data(data_path);
        std::cout << "Training images loaded: " << classifier.get_training_images().size() << "\n\n";

        // Load test data
        std::cout << "Loading test data...\n";
        classifier.load_test_data(data_path);
        std::cout << "Test images loaded: " << classifier.get_test_images().size() << "\n\n";

        const auto& test_images = classifier.get_test_images();
        int num_to_classify = (requested_n == 0)
            ? static_cast<int>(test_images.size())
            : std::min(requested_n, static_cast<int>(test_images.size()));

        // Runtime warnings about sample size
        if (num_to_classify < 500) {
            std::cout << "WARNING: n=" << num_to_classify
                      << " is a small sample; the accuracy estimate will have"
                      << " wide error bars.\n\n";
        }
        if (num_to_classify > 1000) {
            // Rough estimate: ~100 ms per image on a mid-range CPU
            double est_minutes = num_to_classify * 0.1 / 60.0;
            std::cout << "NOTE: Classifying " << num_to_classify
                      << " images may take ~" << std::fixed << std::setprecision(0)
                      << est_minutes << " minutes on a typical desktop.\n\n";
        }

        std::cout << "========================================\n";
        std::cout << "Classifying first " << num_to_classify << " test images\n";
        std::cout << "========================================\n\n";

        int correct = 0;
        const auto classification_start = std::chrono::steady_clock::now();

        for (int i = 0; i < num_to_classify; ++i) {
            const auto& test_img = test_images[i];

            try {
                DistanceResult result = classifier.classify(test_img);

                std::string true_name = (test_img.label >= 0 && static_cast<size_t>(test_img.label) < CIFAR_CLASS_NAMES.size())
                    ? CIFAR_CLASS_NAMES[test_img.label] : "unknown";
                std::cout << "Image " << (i + 1) << ":\n";
                std::cout << "  True label: " << test_img.label << " (" << true_name << ")\n";
                std::cout << "  Predicted: " << result.label << " (" << result.label_name << ")\n";
                std::cout << "  RMS pixel difference: " << std::fixed << std::setprecision(4)
                          << result.distance << "% of the 8-bit channel range\n";

                if (result.label == test_img.label) {
                    std::cout << "  Status: CORRECT\n";
                    correct++;
                } else {
                    std::cout << "  Status: INCORRECT\n";
                }
                std::cout << "\n";

            } catch (const std::exception& e) {
                std::cerr << "Error classifying image " << i << ": " << e.what() << "\n\n";
            }
        }
        const auto classification_end = std::chrono::steady_clock::now();
        const auto elapsed_ms = std::chrono::duration<double, std::milli>(
            classification_end - classification_start
        ).count();

        // Compute accuracy and standard error
        double accuracy = static_cast<double>(correct) / num_to_classify;
        double se = std::sqrt(accuracy * (1.0 - accuracy) / num_to_classify);

        std::cout << "========================================\n";
        std::cout << "Demo Results\n";
        std::cout << "========================================\n";
        std::cout << "Classified: " << num_to_classify << " images\n";
        std::cout << "Correct:    " << correct << "\n";
        std::cout << "Accuracy:   " << std::fixed << std::setprecision(2)
                  << (accuracy * 100.0) << "% +/- "
                  << std::setprecision(1) << (se * 100.0)
                  << "% (n=" << num_to_classify << ")\n\n";
        std::cout << "Classification runtime: " << std::fixed << std::setprecision(2)
                  << elapsed_ms << " ms (" << std::setprecision(1)
                  << (elapsed_ms / 1000.0) << " s) for "
                  << num_to_classify << " test images\n";
        std::cout << "Average per image:      " << std::setprecision(1)
                  << (elapsed_ms / num_to_classify) << " ms\n\n";

        if (num_to_classify < 500) {
            std::cout << "NOTE: With n=" << num_to_classify
                      << ", standard error is " << std::setprecision(1)
                      << (se * 100.0) << " percentage points. "
                      << "Use --num-images 500 or higher for a\n"
                      << "      more meaningful accuracy estimate.\n\n";
        }

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
