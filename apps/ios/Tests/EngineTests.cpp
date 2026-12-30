#include "Runtime.hpp"
#include <cassert>
#include <iostream>

using namespace plate;

int main(int argc,char **argv) {
    assert(argc==3);
    const Quad quad={35,45,65,45,65,55,35,55};
    assert(convex(quad) && !convex({}) && !convex({0,0,10,10,0,10,10,0}));
    const Box box{quad,.9f,false};
    {
        Box tilted{{20,10,120,20,110,60,30,50},.82f,false};
        Quad expected={14,9.4f,120,20,110,60,25.2f,49.4f};
        auto padded=tilted.crop(.06f);
        for (int i=0;i<8;i++) assert(std::abs(padded[i]-expected[i])<.0001f);
        assert(tilted.q[0]==20);
        tilted.twoRows=true;
        assert(tilted.crop(.06f)==tilted.q);

        std::vector<uint32_t> data(100*100,0xffffff);
        for (int y=44;y<57;y++) std::fill_n(data.begin()+y*100+34,33,0x640a14);
        Image scene{data.data(),100,100};
        assert(scene.plateLuma(quad)==38);
        auto bright=scene.rectify(quad,4,2,false,3);
        assert(bright[0]==1 && std::abs(bright[8]-(30/127.5f-1))<.0001f);
        assert(std::abs(bright[16]-(60/127.5f-1))<.0001f && data[5050]==0x640a14);
        uint32_t values[]={0x101010,0x101010,0x808080,0xffffff};
        Image sample{values,2,2};
        assert(sample.equalizedHighlights()==std::vector<uint32_t>({0,0,0x808080,0xffffff}));
        assert(values[0]==0x101010);
        values[3]=0;
        assert(sample.equalizedHighlights().empty());
        std::fill_n(values,4,0xffffff);
        assert(sample.equalizedHighlights().empty());
        std::vector<uint32_t> background(160*160);
        Image live{background.data(),160,160};
        assert(!live.strongGlare());
        background[0]=0xffffff;
        assert(live.strongGlare());
        std::fill(background.begin(),background.end(),0xffffff);
        assert(!live.strongGlare());
    }
    {
        std::vector<uint32_t> scene(100*100,0x202020);
        Image frame{scene.data(),100,100};
        for (int y=0;y<100;++y) std::fill(scene.begin()+100*y+66,scene.begin()+100*(y+1),0xffffff);
        assert(frame.glareSide(quad)==1);
        auto extended=box.crop(0,.06f);
        assert(extended[0]==35 && std::abs(extended[2]-66.8f)<.001f && box.q==quad);
        for (int y=0;y<100;++y) std::fill_n(scene.begin()+100*y,35,0xffffff);
        assert(frame.glareSide(quad)==0);
        for (int y=0;y<100;++y) std::fill(scene.begin()+100*y+66,scene.begin()+100*(y+1),0);
        assert(frame.glareSide(quad)==-1);
        std::fill(scene.begin(),scene.end(),0x404040);
        assert(frame.glareSide(quad)==0);
        Letterbox gamma(frame,100,0,true);
        assert(gamma.tensor[0]==114.f/255 && gamma.tensor[gamma.top*gamma.w+gamma.left]==128.f/255);
        assert(scene.front()==0x404040);

        constexpr int n=168*48;
        Floats input(n*3,(220/255.f-.588f)/.193f);
        for (int c=0;c<3;c++) input[c*n+84]=(80/255.f-.588f)/.193f;
        normalizePlate(input);
        assert(input[84]<input[83] && input[84]==input[n+84] && input[84]==input[2*n+84]);
        assert(input.back()==(144/255.f-.588f)/.193f);
    }
    float tones[]={0,1,0,0,0};
    auto read=[&](std::u32string_view number){
        Floats logits(8*83);
        for (size_t i=0;i<number.size();++i) logits.at(i*83+alphabet.find(number[i]))=16;
        auto colored=decode(logits.data(),tones,box);
        auto reference=decode(logits.data(),nullptr,box);
        assert(reference.color==U'\0' && reference.number==colored.number && reference.mean==colored.mean);
        return colored;
    };
    for (auto s : {U"粤A88888",U"沪AF71017",U"苏W22J99",U"浙A12345",U"川A12345D"}) {
        auto result=read(s);
        assert(result.number==s && result.plausible() && result.stable() && result.color==U'蓝');
    }
    assert(!read(U"").plausible() && !read(U"粤A1234I").plausible());
    assert(read(U"琼A6716学").plausible() && !read(U"琼A6716学").stable());
    {
        Rules tuned;
        tuned.set("minDetection", 99); // Outside the UI range.
        assert(tuned.minDetection==.40f);
        tuned.set("minDetection", 60);
        tuned.set("correctZero", 0);
        tuned.set("frames", 2);
        tuned.set("policeLive", 0);
        tuned.set("wideRatio", 31);
        assert(tuned.wideRatio==3.1f && tuned.frames==2);
        Floats logits(8*83);
        std::u32string raw=U"京0D1234";
        for (size_t j=0;j<raw.size();++j) logits.at(j*83+alphabet.find(raw[j]))=16;
        auto literalZero=decode(logits.data(),tones,box,8,alphabet,tuned);
        assert(literalZero.number==raw && !literalZero.correctedZero && !literalZero.plausible());
        assert(decode(logits.data(),tones,box).number==U"京OD1234");
        auto tracked=read(U"京AD1234"), cop=read(U"云A1234警");
        tracked.rules=cop.rules=tuned;
        Stability tracker;
        assert(cop.plausible() && !tracker.canTrack(cop,100,100));
        assert(tracker.update({tracked},100,100,300)==-1);
        assert(tracker.update({tracked},100,100,600)==0);
        tracked.box.score=.55f;
        assert(!tracked.plausible());
        auto ref=read(U"京AD1234");
        ref.mean=.93f;
        assert(!ref.acceptsReference(Fallback::singleRow));
        ref.rules.set("retryMean", 90);
        assert(ref.acceptsReference(Fallback::singleRow));
    }
    auto literal=read(U"粤OA0069"), candidate=read(U"粤0A0069");
    assert(literal.plausible() && literal.stable() && !literal.correctedZero);
    assert(candidate.number==U"粤OA0069" && candidate.correctedZero && candidate.stable());
    assert(read(U"粤A00009").number==U"粤A00009" && !read(U"粤AO0069").plausible());
    assert(!read(U"粤IA0069").plausible() && !read(U"粤1A0069").plausible());
    assert(read(U"使012345").number==U"使012345");
    auto doubleRow=read(U"粤0123456");
    assert(doubleRow.number==U"粤0123456" && !doubleRow.correctedZero);
    assert(!doubleRow.plausible());
    doubleRow.box.twoRows=true;
    assert(doubleRow.plausible() && !doubleRow.stable());
    {
        auto invalid=read(U"浙A122334");
        auto reason=invalid.referenceRetry();
        assert(reason==Fallback::format && !invalid.plausible() && !invalid.acceptsReference(reason));
        assert(read(U"").referenceRetry()==reason);
        invalid.rules.set("formatRetry",0);
        assert(invalid.referenceRetry()!=reason);
        invalid.rules.set("formatRetry",1);
        invalid.rules.set("formatDetection",91);
        assert(invalid.referenceRetry()!=reason);
        auto good=read(U"浙A12234");
        assert(good.referenceRetry()==Fallback::none && good.acceptsReference(reason));
        assert(read(U"沪AF71117").referenceRetry()==Fallback::none);
        good.mean=.93f;
        assert(!good.acceptsReference(reason));
        good.mean=.99f;
        good.weakest=.60f;
        assert(!good.acceptsReference(reason));
        auto officer=read(U"浙A1234警");
        assert(!officer.acceptsReference(reason));
        officer.color=U'白';
        assert(officer.acceptsReference(reason));
        officer.rules.set("policeRetry",0);
        assert(!officer.acceptsReference(reason));
        Stability s;
        for(int t:{300,600,900}) assert(s.update({invalid},100,100,t)==-1);
        assert(s.hits==0);
    }
    {
        auto police=read(U"粤01234警");
        police.color=U'白';
        assert(police.number==U"粤O1234警" && police.correctedZero && police.stable());
        assert(!read(U"粤A123警").stable() && !read(U"粤A1234港").stable());
        Stability s;
        assert(s.update({police,police},100,100,300)==-1);
        assert(s.update({police},100,100,300)==-1);
        assert(s.update({police},100,100,600)==-1);
        assert(s.update({police},100,100,900)==0);
        s.confirm(police.number);
        assert(s.update({police},100,100,1200)==-1 && s.hits==0);
        assert(police.acceptsReference(Fallback::police));
        assert(police.referenceRetry()==Fallback::none);
        police.mean=.971f;
        police.weakest=.796f;
        assert(police.referenceRetry()==Fallback::police);
        police.weakest=.70f;
        assert(!police.acceptsReference(Fallback::police));
        police.weakest=.57f;
        assert(!police.stable());
        assert(!read(U"粤A1234警").acceptsReference(Fallback::police)); // blue
        auto plain=read(U"粤A12345");
        plain.color=U'白';
        assert(plain.referenceRetry()==Fallback::none && !plain.acceptsReference(Fallback::police));
        plain.mean=.60f;
        assert(plain.referenceRetry()==Fallback::police);
        assert(read(U"粤A1234学").referenceRetry()==Fallback::none);
        std::vector<uint32_t> scene(10000,0x446699);
        Image frame{scene.data(),100,100};
        assert(!frame.redSuffix(quad));
        for (int y=45;y<=55;++y) std::fill_n(scene.begin()+y*100+61,5,0xbb6699);
        assert(frame.redSuffix(quad));
    }
    {
        auto low=read(U"粤A11223D");
        low.box={quad,.47f,true};
        low.mean=.77f;
        low.weakest=.36f;
        assert(low.referenceRetry()==Fallback::singleRow);
        auto single=read(U"粤A11223");
        single.box.score=low.box.score;
        assert(single.acceptsReference(low.referenceRetry()) && single.plausible() && !single.stable());
        single.box={quad,.85f,true};
        assert(single.referenceRetry()==Fallback::none && !single.acceptsReference(Fallback::singleRow));
        doubleRow.box.score=.47f;
        doubleRow.mean=.76f;
        assert(doubleRow.referenceRetry()==Fallback::none);
    }
    for (int steps : {21,42}) {
        Floats chars(steps*ctcAlphabet.size());
        std::u32string path=U"粤粤#AA1#1#2#33#4#应";
        for (size_t i=0;i<path.size();++i) chars.at(i*ctcAlphabet.size()+ctcAlphabet.find(path[i]))=16;
        auto r=decode(chars.data(),tones,box,steps,ctcAlphabet);
        assert(r.number==U"粤A11234应" && r.color==U'蓝');
        std::fill(chars.begin(),chars.end(),0);
        path=U"粤0A0#069";
        for (size_t i=0;i<path.size();++i) chars.at(i*ctcAlphabet.size()+ctcAlphabet.find(path[i]))=16;
        auto zero=decode(chars.data(),tones,box,steps,ctcAlphabet);
        assert(zero.number==U"粤OA0069" && zero.correctedZero);
    }
    {
        Floats logits(21*referenceAlphabet.size());
        std::u32string path=U"粤粤#AA1#1#2#33#4";
        for (size_t i=0;i<path.size();++i)
            logits.at(i*referenceAlphabet.size()+referenceAlphabet.find(path[i]))=16;
        assert(decode(logits.data(),tones,box,21,referenceAlphabet).number==U"粤A11234");
        std::fill(logits.begin(),logits.end(),0);
        path=U"粤粤00#0#0";
        for (size_t i=0;i<path.size();++i)
            logits.at(i*referenceAlphabet.size()+referenceAlphabet.find(path[i]))=16;
        auto normalized=decode(logits.data(),tones,box,21,referenceAlphabet);
        assert(normalized.number==U"粤O00" && normalized.correctedZero);
        Rules literal;
        literal.correctZero=false;
        assert(decode(logits.data(),tones,box,21,referenceAlphabet,literal).number==U"粤000");
        std::vector<uint32_t> rows(100*100,0);
        std::fill_n(rows.begin(),100*50,0xffffff);
        auto strip=Image{rows.data(),100,100}.rectify(quad,12,2,true,1,CropMode::stackRows);
        assert(strip[12]>0 && strip[23]<0);
    }
    Stability stability;
    auto a=read(U"苏A12345"), b=read(U"苏A12346");
    {
        Box second=a.box;
        for (int i=0;i<8;i+=2) second.q[i]+=100;
        second.score=.36f;
        std::vector<Box> boxes{second,a.box,a.box};
        distinctBoxes(boxes,.4f);
        assert(boxes.size()==1);
        second.score=.8f;
        boxes.push_back(second);
        distinctBoxes(boxes,.4f);
        assert(boxes.size()==2);
    }
    {
        Stability s;
        s.confirm(a.number,9000);
        assert(!s.newReading(a) && !s.newReading(read(U"")));
        assert(s.newReading(b) && s.hits==0); // A probe never casts a vote.
        s.update({},100,100,2000);
        assert(!s.canTrack(a,100,100));
        assert(s.update({a,b},100,100,2300)==-1);
        assert(!s.onlyVerified);
        assert(s.update({a,b},100,100,2600)==-1);
        assert(s.update({a,b},100,100,2900)==1);
        s.confirm(b.number,10900);
        assert(!s.newReading(b));
        s.update({a,b},100,100,9500);
        assert(s.onlyVerified);
        assert(!s.canTrack(a,100,100));
        s.update({},100,100,9800);
        assert(!s.onlyVerified);
        assert(s.newReading(a) && !s.newReading(b));
    }
    {
        Stability s;
        s.confirm(a.number);
        s.update({a,b},100,100,100);
        s.update({a,b},100,100,400);
        assert(s.hits==2);
        s.resetCandidate(); // Switching zoom must restart confirmation without forgetting a.
        assert(s.update({a,b},100,100,700)==-1 && s.hits==1);
        assert(!s.canTrack(a,100,100));
    }
    {
        Stability s;
        assert(s.tryGlare(0) && !s.tryGlare(300) && s.tryGlare(900));
        s.update({a},100,100,900);
        assert(s.tryGlare(1200)); // Continue a Gamma candidate without waiting for the idle timer.
        s={};
        s.update({a},100,100,300);
        assert(!s.tryGlare(600)); // Preserve center-strip tracking.
    }
    assert(stability.canTrack(a,100,100) && !stability.canTrack(a,100,200));
    auto weak=a;
    weak.box.score=.5f;
    assert(!stability.canTrack(weak,100,100));
    assert(stability.update({a},100,100,100)==-1);
    assert(stability.update({a},100,100,500)==-1);
    assert(stability.update({b},100,100,900)==-1);
    assert(stability.update({b},100,100,1300)==-1);
    assert(stability.update({b},100,100,1700)==0);
    assert(stability.update({b},100,100,3100)==-1);
    assert(stability.update({},100,100,3500)==-1 && stability.hits==1);
    assert(stability.update({},100,100,3800)==-1 && stability.hits==0);
    for (int t=4000;t<4600;t+=300) assert(stability.update({a,b},100,100,t)==-1);
    assert(stability.update({a,b},100,100,4600)==0);
    stability.confirm(a.number);
    assert(!stability.canTrack(a,100,100));
    assert(stability.update({a,b,b},100,100,4900)==-1 && stability.hits==1);
    assert(stability.update({a,b},100,100,5200)==-1);
    assert(stability.update({a,b},100,100,5500)==1);
    stability.confirm(b.number);
    assert(stability.update({a,b},100,100,5800)==-1 && stability.hits==0);
    assert(stability.update({a,b},100,100,6100)==-1 && stability.hits==0);
    assert(stability.update({},100,100,6400)==-1);
    assert(stability.update({a},100,100,6700)==-1 && stability.hits==1);
    {
        Stability s;
        assert(s.update({a},100,100,300)==-1);
        assert(s.update({a},100,100,300)==-1 && s.hits==1);
        assert(s.update({},100,100,600)==-1);
        assert(s.update({a},100,100,900)==-1 && s.hits==2);
        assert(s.update({b,a},100,100,1200)==1);
        s={};
        s.update({a},100,100,300);
        s.update({},100,100,600);
        s.update({a},100,100,900);
        s.update({},100,100,1200);
        assert(s.hits==1);
        assert(s.update({a},100,100,1500)==-1);
        assert(s.update({a},100,100,1800)==0);
        s={};
        s.update({a},100,100,1500);
        s.update({},100,100,1800);
        s.update({a},100,100,2900);
        assert(s.hits==1);
        s.update({},100,100,3200,true,false);
        assert(s.hits==0);  // Desktop cameras still require consecutive frames.
    }
    {
        Stability s;
        int center=0,detail=0;
        for (int ms=0;ms<18000;ms+=300) {
            if (!s.tryCenter(ms)) continue;
            ++center;
            if (s.tryDetail(ms)) ++detail;
        }
        assert(center==30 && detail==10);
        s={};
        assert(s.tryCenter(300) && s.tryDetail(300));
        s.update({a},100,100,300);
        assert(s.tryCenter(600) && s.tryDetail(600));
        s.confirm(a.number);
        s.update({},100,100,900,false);
        assert(!s.canTrack(a,100,100));
        s.update({},100,100,2400,true);
        assert(s.canTrack(a,100,100));
    }

    // Shared with EngineTest.java, no photograph or label is needed.
    std::vector<uint32_t> pixels(80*40);
    for (size_t i=0;i<pixels.size();++i) pixels[i]=0xff000000 | ((i*1103515245u+12345u)&0xffffff);
    Image frame{pixels.data(),80,40};
    auto tensor=frame.rectify({4,7,75,2,71,36,8,31});
    uint64_t hash=0xcbf29ce484222325ULL;
    for (float f:tensor) hash=(hash ^ uint64_t(std::round((f+1)*127.5f))) * 0x100000001b3ULL;
    std::cout << "rectified RGB fingerprint: " << std::hex << hash << std::endl;
    assert(hash==0xab900e5dcbc471b8ULL);
    Letterbox input(frame,384);
    assert(input.w==384 && input.h==192);
    Letterbox retry(frame,960);
    assert(retry.w==960 && retry.h==480);
    Box restored{};
    float row[]={0,0,350,155,.93f,1,0,0,350,0,350,155,0,155};
    assert(input.proposal(row,restored) && restored.twoRows && std::abs(restored.q[2]-350/4.8f)<.001f);
    row[4]=.34f;
    assert(!input.proposal(row,restored));
    {
        // The band starts 25 rows below the source origin. Padding belongs to YOLO only.
        std::vector<uint32_t> data(100*101,0);
        std::fill_n(data.begin()+25*100,51*100,0xff0000);
        Letterbox band({data.data(),100,101},512,25);
        assert(band.w==512 && band.h==288 && band.top==13);
        assert(band.tensor[band.w*band.top]==1.f);
        float detection[]={128,77,384,205,.9f,0,128,77,384,77,384,205,128,205};
        assert(band.proposal(detection,restored));
        assert(restored.center(0)==50 && restored.center(1)==50);
    }
    std::string base=argv[1];
    Engine engine((base+"/pose26.onnx").c_str(),(base+"/recog.onnx").c_str());
    auto r=engine.recognize(frame,{{4,7,75,2,71,36,8,31},.9f,false});
    bool numberOnly=std::string(argv[2])=="clearlpr_ref";
    assert(std::isfinite(r.mean) && (numberOnly ? r.color==U'\0' : colors.find(r.color)!=colors.npos));
    std::fill(pixels.begin(),pixels.end(),0xff808080);
    assert(engine.scan(frame,true).empty() && engine.scan(frame,false).empty());
    assert(!engine.hasNewPlate(frame) && !engine.hasCandidate());
    for (int ms : {300,600,900}) assert(engine.process(frame,true,ms).empty());
    std::cout << "OK: geometry, slots, filters, stability and both ONNX sessions" << std::endl;
}
