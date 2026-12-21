#include "Runtime.hpp"
#include <cassert>
#include <iostream>

using namespace plate;

int main(int argc,char **argv) {
    assert(argc==2);
    const Quad quad={35,45,65,45,65,55,35,55};
    assert(convex(quad) && !convex({}) && !convex({0,0,10,10,0,10,10,0}));
    const Box box{quad,.9f,false};
    float tones[]={0,1,0,0,0};
    auto read=[&](std::u32string_view number){
        Floats logits(8*83);
        for (size_t i=0;i<number.size();++i) logits.at(i*83+alphabet.find(number[i]))=16;
        return decode(logits.data(),tones,box);
    };
    for (auto s : {U"粤A88888",U"沪AF71017",U"苏W22J99",U"浙A12345",U"川A12345D"}) {
        auto result=read(s);
        assert(result.number==s && result.plausible() && result.stable() && result.color==U'蓝');
    }
    assert(!read(U"").plausible() && !read(U"粤A1234I").plausible());
    assert(read(U"琼A6716学").plausible() && !read(U"琼A6716学").stable());
    auto doubleRow=read(U"粤1234567");
    assert(!doubleRow.plausible());
    doubleRow.box.twoRows=true;
    assert(doubleRow.plausible() && !doubleRow.stable());
    for (int steps : {21,42}) {
        Floats chars(steps*ctcAlphabet.size());
        std::u32string path=U"粤粤#AA1#1#2#33#4#应";
        for (size_t i=0;i<path.size();++i) chars.at(i*ctcAlphabet.size()+ctcAlphabet.find(path[i]))=16;
        auto r=decode(chars.data(),tones,box,steps,true);
        assert(r.number==U"粤A11234应" && r.color==U'蓝');
    }
    Stability stability;
    auto a=read(U"苏A12345"), b=read(U"苏A12346");
    assert(stability.update({a},100,100,100)==-1);
    assert(stability.update({a},100,100,500)==-1);
    assert(stability.update({b},100,100,900)==-1);
    assert(stability.update({b},100,100,1300)==-1);
    assert(stability.update({b},100,100,1700)==0);
    assert(stability.update({b},100,100,3100)==-1);
    assert(stability.update({},100,100,3500)==-1 && stability.hits==0);

    // Shared with EngineTest.java, no photograph or label is needed.
    std::vector<uint32_t> pixels(80*40);
    for (size_t i=0;i<pixels.size();++i) pixels[i]=0xff000000 | ((i*1103515245u+12345u)&0xffffff);
    Image frame{pixels.data(),80,40};
    auto tensor=frame.rectify({4,7,75,2,71,36,8,31});
    uint64_t hash=0xcbf29ce484222325ULL;
    for (float f:tensor) hash=(hash ^ uint64_t(std::round((f+1)*127.5f))) * 0x100000001b3ULL;
    std::cout << "rectified RGB fingerprint: " << std::hex << hash << std::endl;
    assert(hash==0xab900e5dcbc471b8ULL);
    Letterbox input(frame,true);
    assert(input.w==384 && input.h==192);
    Box restored{};
    float row[]={0,0,350,155,.93f,1,0,0,350,0,350,155,0,155};
    assert(input.proposal(row,restored) && restored.twoRows && std::abs(restored.q[2]-350/4.8f)<.001f);
    row[4]=.34f;
    assert(!input.proposal(row,restored));
    std::string base=argv[1];
    Engine engine((base+"/pose26.onnx").c_str(),(base+"/recog.onnx").c_str());
    auto r=engine.recognize(frame,{{4,7,75,2,71,36,8,31},.9f,false});
    assert(std::isfinite(r.mean) && colors.find(r.color)!=colors.npos);
    std::fill(pixels.begin(),pixels.end(),0xff808080);
    assert(engine.scan(frame,true).empty() && engine.scan(frame,false).empty());
    std::cout << "OK: geometry, slots, filters, stability and both ONNX sessions" << std::endl;
}
