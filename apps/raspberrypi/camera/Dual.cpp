#include "Source.hpp"
#include <cstdio>
#include <vector>
#include <stdexcept>

namespace camera {
// The switch process owns camera lifetimes. This process alone owns the model,
// recent plate cache and SSD recorder. A stream change happens between JPEGs.
void dual(const std::function<void(char,const AVPacket *)> &receive) {
    AVPacket packet{};
    std::vector<uint8_t> storage;
    unsigned char header[5];
    for (;;) {
        auto n=std::fread(header,1,sizeof(header),stdin);
        if (!n && std::feof(stdin)) return;
        if (n!=sizeof(header) || (header[0]!='d' && header[0]!='n'))
            throw std::runtime_error("Invalid dual camera header");
        uint32_t size=0;
        for (int i=1;i<5;++i) size=(size<<8)|header[i];
        if (!size || size>16*1024*1024) throw std::runtime_error("Invalid dual camera frame");
        storage.resize(size);
        if (std::fread(storage.data(),1,size,stdin)!=size)
            throw std::runtime_error("Interrupted dual camera frame");
        packet.size=static_cast<int>(size);
        packet.data=storage.data();
        receive(header[0],&packet);
    }
}

void v4l2Feed(double fps) {
    capture("--v4l2",fps,[](const AVPacket *p){
        if (std::fwrite(p->data,1,p->size,stdout)!=static_cast<size_t>(p->size) || std::fflush(stdout))
            throw std::runtime_error("Camera output closed");
    },[]{});
}
}
