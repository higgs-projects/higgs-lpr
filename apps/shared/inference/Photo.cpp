// Desktop photo adapter. stdin carries native-endian width, height and packed ARGB pixels.
#include "Runtime.hpp"
#include <iostream>
#include <iomanip>

// Compare raw detections and annotated-quadrilateral OCR, retaining the actual ONNX input.
static void evaluate(plate::Engine &engine, plate::Image image, bool detect) {
    int32_t count;
    if (!std::cin.read(reinterpret_cast<char *>(&count), sizeof(count)) || count < 0 || count > 65536)
        throw std::runtime_error("Invalid evaluation request");
    std::vector<plate::Box> targets(count);
    for (auto &target : targets) {
        uint8_t dual;
        if (!std::cin.read(reinterpret_cast<char *>(target.q.data()), sizeof(target.q)) ||
            !std::cin.read(reinterpret_cast<char *>(&dual), sizeof(dual)))
            throw std::runtime_error("Incomplete plate geometry");
        target.twoRows = dual != 0;
        target.score = 1;
    }
    const auto boxes = detect ? engine.detectOnly(image) : std::vector<plate::Box>{};
    std::cout << boxes.size() << '\n' << std::setprecision(9);
    for (const auto &box : boxes) {
        for (auto coordinate : box.q) std::cout << coordinate << ' ';
        std::cout << box.score << ' ' << box.twoRows << '\n';
    }
    for (const auto &target : targets) {
        plate::Floats input;
        const auto result = engine.recognize(image, target, &input);
        for (auto symbol : result.number) std::cout << uint32_t(symbol) << ' ';
        std::cout << '\t' << input.size() << '\n';
        std::cout.write(reinterpret_cast<const char *>(input.data()), input.size() * sizeof(float));
    }
    std::cout.flush();
}

int main(int argc, char **argv) {
    const bool ocrOnly = argc == 4 && std::string_view(argv[3]) == "--ocr-only";
    const bool single = ocrOnly || (argc == 4 && std::string_view(argv[3]) == "--single-model");
    if (argc != 3 && !single) return 2;
    try {
        plate::Engine engine(argv[1], argv[2], {}, single ? 1 : 2);
        if (single) {
            plate::Rules rules;
            rules.correctZero = false;
            engine.configure(rules);
        }
        int32_t size[2];
        while (std::cin.read(reinterpret_cast<char *>(size), sizeof(size))) {
            const auto w = size[0], h = size[1];
            if (w < 2 || h < 2 || int64_t(w) * h > INT32_MAX / 4) return 2;
            std::vector<uint32_t> pixels(size_t(w) * h);
            if (!std::cin.read(reinterpret_cast<char *>(pixels.data()), 4 * pixels.size())) return 2;
            if (single) {
                evaluate(engine, {pixels.data(), w, h}, !ocrOnly);
                continue;
            }
            const auto results = engine.scan({pixels.data(), w, h}, false);
            std::cout << results.size() << '\n';
            for (const auto &r : results) {
                for (char32_t ch : r.number) std::cout << uint32_t(ch) << ' ';
                std::cout << '\t' << uint32_t(r.color)
                          << '\t' << r.box.twoRows << '\t' << r.box.score << '\t' << r.mean
                          << '\t' << r.plausible() << '\t' << r.correctedZero << '\n';
            }
            std::cout.flush();
        }
        return std::cin.eof() && !std::cin.gcount() ? 0 : 2;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
