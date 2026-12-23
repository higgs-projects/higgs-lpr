#include "Runtime.hpp"
#include <iostream>

// Private little-endian BGRA stream from training.checks.mobile_parity. Keep predictions in the pipe.
int main(int argc, char **argv) {
    if (argc<3) return 1;
    std::string base=argv[1];
    plate::Engine engine((base+"/pose26.onnx").c_str(),(base+"/"+argv[2]).c_str());
    int32_t size[2];
    while (std::cin.read(reinterpret_cast<char *>(size),sizeof(size))) {
        int w=size[0], h=size[1];
        if (!w) {
            if (!h) return 0;
            if (h<1 || h>=argc-1) return 2;
            engine.selectRecognitionModel((base+"/"+argv[h+1]).c_str());
            continue;
        }
        if (w<2 || w>4096 || h<2 || h>4096) return 2;
        std::vector<uint32_t> pixels(w*h);
        if (!std::cin.read(reinterpret_cast<char *>(pixels.data()),4*w*h)) return 3;
        auto results=engine.scan({pixels.data(),w,h},false);
        std::cout << results.size();
        if (!results.empty()) {
            auto &r=results.front();
            std::cout << " " << int(r.color) << " " << int(r.box.twoRows);
            for (auto ch:r.number) std::cout << " " << int(ch);
        }
        std::cout << std::endl;
    }
    return 4;
}
