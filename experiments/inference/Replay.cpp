// CPU replay of the Apple app's photo pipeline. Only the raw OCR arm receives GT geometry.
#include "Runtime.hpp"
#include <chrono>
#include <codecvt>
#include <iostream>
#include <locale>

using namespace plate;
using Clock = std::chrono::steady_clock;
struct Arm { std::string label; Rules rules; };
struct Switch { const char *name; bool RuleUsage::*used; };
constexpr Switch switches[] = {
    {"glareScan", &RuleUsage::glareScan}, {"dimBoost", &RuleUsage::dimBoost},
    {"expand", &RuleUsage::expand}, {"glareCTC", &RuleUsage::glareCTC},
    {"singleRow", &RuleUsage::singleRow}, {"policeRetry", &RuleUsage::policeRetry},
    {"formatRetry", &RuleUsage::formatRetry}, {"correctZero", &RuleUsage::correctZero}
};

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const bool live=std::string_view(argv[3])=="static";
    Engine engine(argv[1], argv[2], {}, 1);
    std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> utf8;
    std::vector<Arm> arms{{"full", {}}};
    Rules base;
    for (auto item : switches) {
        Rules off;
        off.set(item.name, 0);
        base.set(item.name, 0);
        arms.push_back({item.name, off});
    }
    arms.push_back({"base", base});
    arms.push_back({"ocr", base});
    if (live) {
        arms={{"full", {}}};
        for (auto key : {"hdScan", "policeLive"}) {
            Rules disabled;
            disabled.set(key, 0);
            arms.push_back({key, disabled});
        }
        for (int frames : {2,4}) {
            Rules changed;
            changed.set("frames", frames);
            arms.push_back({"frames"+std::to_string(frames), changed});
        }
    }
    int header[3];
    std::ios::sync_with_stdio(false);
    while (std::cin.read(reinterpret_cast<char *>(header), sizeof(header))) {
        int w=header[0], h=header[1];
        if (w<2 || h<2 || int64_t(w)*h>32000000) return 3;
        Box gt{{},1.f,header[2]!=0};
        std::vector<uint32_t> pixels(size_t(w)*h);
        if (!std::cin.read(reinterpret_cast<char *>(gt.q.data()), sizeof(gt.q)) ||
            !std::cin.read(reinterpret_cast<char *>(pixels.data()), 4*w*h)) return 4;
        Image frame{pixels.data(),w,h};
        for (const auto &arm : arms) {
            engine.configure(arm.rules);
            bool ocr=arm.label=="ocr";
            auto start=Clock::now();
            std::vector<Result> results;
            if (ocr) results.push_back(engine.recognize(frame,gt));
            else if (live) {
                // A fixed input repeated until confirmation, at most four observations.
                for (int ms=300;ms<=1200 && results.empty();ms+=300)
                    results=engine.process(frame,true,ms,true,false);
            } else results=engine.process(frame,false,0);
            // Diagnostic crops are visible in the apps but are not OCR successes.
            if (!ocr) results.erase(std::remove_if(results.begin(),results.end(),
                [](const Result &r){return !r.plausible();}),results.end());
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            std::cout << arm.label << '\t' << ms << '\t' << results.size();
            for (const auto &r : results) {
                std::cout << '\t' << utf8.to_bytes(r.number);
                for (auto f : r.box.q) std::cout << '\t' << f;
            }
            if (arm.label=="full") {
                std::cout << '\t';
                for (auto item : switches)
                    if (engine.lastUsage().*(item.used)) std::cout << item.name << ',';
            }
            std::cout << '\n';
        }
        // Rotate to balance cache and thermal order effects across paired scenes.
        std::rotate(arms.begin(),arms.begin()+1,arms.end());
        std::cout << std::endl;
    }
}
