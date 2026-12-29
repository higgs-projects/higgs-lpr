// Private CPU worker. Frame headers contain width, height and presentation time in milliseconds.
#define HIGGS_LPR_EVENT_REPLAY
#include "Runtime.hpp"
#include <codecvt>
#include <iostream>
#include <locale>

static void emit(char kind,size_t pass,const plate::Result &r,bool raw) {
    auto number=r.number;
    if (raw && r.correctedZero) number[1]=U'0';
    std::wstring_convert<std::codecvt_utf8<char32_t>,char32_t> utf8;
    std::cout<<kind<<' '<<pass<<' '<<(number.empty()?"-":utf8.to_bytes(number));
    for (auto n:r.box.q) std::cout<<' '<<n;
    std::cout<<'\n';
}
int main(int argc,char **argv) {
    if (argc!=3) return 2;
    plate::Engine engine(argv[1],argv[2],{},1);
    std::ios::sync_with_stdio(false);
    int64_t header[3];
    while (std::cin.read(reinterpret_cast<char*>(header),sizeof(header))) {
        auto [w,h,ms]=header;
        if(w<2 || h<2 || w>8192 || h>8192 || w*h>24000000) return 3;
        std::vector<uint32_t> pixels(w*h);
        if(!std::cin.read(reinterpret_cast<char*>(pixels.data()),4*w*h)) return 4;
        engine.eventReads.clear();
        auto confirmed=engine.process({pixels.data(),int(w),int(h)},true,ms);
        for(size_t i=0;i<engine.eventReads.size();++i)
            for(const auto &r:engine.eventReads[i]) emit('R',i,r,true);
        if(!confirmed.empty()) emit('C',0,confirmed.front());
        std::cout<<".\n"<<std::flush;
    }
    return std::cin.eof()?0:5;
}
