#pragma once

#include "Rules.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Input is upright, packed 0xAARRGGBB. Match Java Pixels, Plate and Stability.
namespace plate {
using Quad = std::array<float, 8>;
using Floats = std::vector<float>;
inline constexpr std::u32string_view alphabet =
    U"#京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新警学挂港澳使领民航应急临试超农WJIOABCDEFGHKLMNPQRSTUVXYZ0123456789";
inline constexpr std::u32string_view ctcAlphabet =
    U"#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品应急临试超农IO";
static_assert(ctcAlphabet.size() == 86);
inline constexpr auto referenceAlphabet = ctcAlphabet.substr(0,78);
static_assert(referenceAlphabet.back() == U'品');
enum class CropMode { whole, stackRows };
inline constexpr std::u32string_view colors = U"黑蓝绿白黄";
static_assert(alphabet.size() == 83);

inline bool convex(const Quad &q) {
    for (int i = 0; i < 8; i += 2) {
        const int j = (i + 2) % 8, k = (i + 4) % 8;
        float cross = (q[j]-q[i])*(q[k+1]-q[j+1]) - (q[j+1]-q[i+1])*(q[k]-q[j]);
        if (!(cross > 4) || !std::isfinite(cross)) return false;
    }
    return true;
}

struct Image {
    const uint32_t *data;
    int w, h;

    static uint32_t mix(uint32_t a, uint32_t b, unsigned t) {
        auto blend = [=](uint32_t mask, uint32_t rounding) {
            return (((a & mask)*(256-t) + (b & mask)*t + rounding) >> 8) & mask;
        };
        return blend(0xff00ff, 0x800080) | blend(0xff00, 0x8000);
    }
    uint32_t sample(float fx, float fy) const {
        fx = std::clamp(fx, 0.f, float(w-1));
        fy = std::clamp(fy, 0.f, float(h-1));
        int x = int(fx), y = int(fy), a = y*w + x, b = x+1 < w ? a+1 : a;
        int step = y+1 < h ? w : 0;
        unsigned u = unsigned((fx-x)*256), v = unsigned((fy-y)*256);
        return mix(mix(data[a], data[b], u), mix(data[a+step], data[b+step], u), v);
    }
    static int luma(uint32_t rgb) {
        return (77*((rgb>>16)&255)+150*((rgb>>8)&255)+29*(rgb&255)+128)>>8;
    }
    int plateLuma(const Quad &q) const {
        int sum=0;
        for (int j=0;j<4;++j) {
            float v=(j+.5f)/4;
            float x=q[0]+v*(q[6]-q[0]), y=q[1]+v*(q[7]-q[1]);
            float dx=q[2]+v*(q[4]-q[2])-x, dy=q[3]+v*(q[5]-q[3])-y;
            for (int i=0;i<8;++i) {
                float u=(i+.5f)/8;
                sum+=luma(sample(x+dx*u,y+dy*u));
            }
        }
        return sum/32;
    }
    // A red suffix can survive as a relative change even under a strong colour cast.
    // Sample the last glyph against the middle three. This is only a reason to run OCR.
    bool redSuffix(const Quad &q, const Rules &rules={}) const {
        int delta=0;
        for (int j=0; j<4; ++j) {
            float v=.2f+j*.2f;
            float x=q[0]+v*(q[6]-q[0]), y=q[1]+v*(q[7]-q[1]);
            float dx=q[2]+v*(q[4]-q[2])-x, dy=q[3]+v*(q[5]-q[3])-y;
            auto chroma=[&](float u) {
                auto rgb=sample(x+u*dx,y+u*dy);
                return int((rgb>>16)&255)-int(rgb&255);
            };
            for (int i=0; i<3; ++i) delta+=chroma(.88f+.03f*i)-chroma(.44f+.14f*i);
        }
        return delta>=12*rules.redDelta;
    }
    bool strongGlare(const Rules &rules={}) const {
        int count=0, dark=0, bright=0;
        for (int y=0;y<h;y+=16) for (int x=0;x<w;x+=16) {
            int value=luma(data[y*w+x]);
            if (value<rules.darkLuma) ++dark;
            if (value>=rules.brightLuma) ++bright;
            ++count;
        }
        return dark*4>=count && bright*100>=count;
    }
    // Sample just outside both short edges. Only expand toward a distinct light source.
    int glareSide(const Quad &q, const Rules &rules={}) const {
        int left=0, right=0;
        for (int j=0; j<8; ++j) {
            float v=(j+.5f)/8;
            float x=q[0]+v*(q[6]-q[0]), y=q[1]+v*(q[7]-q[1]);
            float dx=q[2]+v*(q[4]-q[2])-x, dy=q[3]+v*(q[5]-q[3])-y;
            for (float u : {.05f,.075f,.10f}) {
                left+=luma(sample(x-u*dx,y-u*dy));
                right+=luma(sample(x+(1+u)*dx,y+(1+u)*dy));
            }
        }
        if (std::max(left,right)<rules.edgeLuma*24 || std::abs(left-right)<rules.edgeDelta*24) return 0;
        return left>right ? -1 : 1;
    }
    // Detection only. Keep the original RGB pixels for rectification and color prediction.
    std::vector<uint32_t> equalizedHighlights(const Rules &rules={}) const {
        int n=w*h;
        std::array<int,256> hist{};
        for (int i=0;i<n;++i) ++hist[luma(data[i])];
        int bright=0;
        for (int i=rules.brightLuma;i<256;++i) bright+=hist[i];
        if (bright*1000LL<n) return {};
        int first=0;
        while (hist[first]==0) ++first;
        int range=n-hist[first];
        if (!range) return {};
        int count=0;
        hist[first]=0;
        for (int i=first+1;i<256;++i) {
            count+=hist[i];
            hist[i]=int((255LL*count+range/2)/range)*0x010101;
        }
        std::vector<uint32_t> gray(n);
        for (int i=0;i<n;++i) gray[i]=hist[luma(data[i])];
        return gray;
    }
    void resize(Floats &out, int width, int height, int stride, int plane,
                int offset, float divisor, float shift, bool ctc=false, int gain=1) const {
        for (int y=0; y<height; ++y) {
            for (int x=0; x<width; ++x) {
                auto c = sample((x+.5f)*w/width-.5f, (y+.5f)*h/height-.5f);
                int k = offset + y*stride + x;
                for (int ch=0; ch<3; ++ch) {
                    int value=std::min(255,int((c >> (ctc ? 8*ch : 16-8*ch)) & 255)*gain);
                    out[k+ch*plane] = ctc ? (value/255.f-.588f)/.193f : value/divisor-shift;
                }
            }
        }
    }
    Floats rectify(Quad q, int width=160, int height=64, bool ctc=false, int gain=1,
                   CropMode mode=CropMode::whole) const {
        if (!convex(q)) throw std::invalid_argument("quad");
        Quad rounded = q;
        for (auto &v : rounded) v = std::trunc(v);
        if (convex(rounded)) q = rounded;
        float dx1=q[2]-q[4], dx2=q[6]-q[4], dy1=q[3]-q[5], dy2=q[7]-q[5];
        float dx3=q[0]-q[2]+q[4]-q[6], dy3=q[1]-q[3]+q[5]-q[7];
        float det=dx1*dy2-dx2*dy1;
        float g=(dx3*dy2-dx2*dy3)/det, t=(dx1*dy3-dx3*dy1)/det;
        float a=q[2]*(1+g)-q[0], b=q[6]*(1+t)-q[0];
        float d=q[3]*(1+g)-q[1], e=q[7]*(1+t)-q[1];
        auto length = [&](int i, int j) {
            return int(std::hypot(double(q[i]-q[j]), double(q[i+1]-q[j+1])));
        };
        int cw = std::max(2, std::min(w, std::max(length(0,2), length(6,4))));
        int ch = std::max(6, std::min(h, std::max(length(0,6), length(2,4))));
        std::vector<uint32_t> flat(cw*ch);
        for (int y=0; y<ch; ++y) {
            for (int x=0; x<cw; ++x) {
                float u=float(x)/(cw-1), v=float(y)/(ch-1), inv=1/(g*u+t*v+1);
                if (!std::isfinite(inv)) throw std::invalid_argument("homography");
                flat[y*cw+x] = sample((a*u+b*v+q[0])*inv, (d*u+e*v+q[1])*inv);
            }
        }
        // Only the original 78-class recognizer expects double rows concatenated left to right.
        if (mode==CropMode::stackRows) {
            int top=5*ch/12, start=ch/3, bottom=ch-start;
            Image crop{flat.data(),cw,ch};
            std::vector<uint32_t> strip(2*cw*bottom);
            for (int y=0; y<bottom; ++y) {
                float srcY=std::min(float(top-1),(y+.5f)*top/bottom-.5f);
                for (int x=0; x<cw; ++x) strip[2*y*cw+x]=crop.sample(x,srcY);
                std::copy_n(flat.begin()+(y+start)*cw,cw,strip.begin()+(2*y+1)*cw);
            }
            flat.swap(strip);
            cw*=2;
            ch=bottom;
        }
        Floats out(3*width*height);
        Image{flat.data(),cw,ch}.resize(out,width,height,width,width*height,0,127.5f,1,ctc,gain);
        return out;
    }
};

struct Box {
    Quad q;
    float score;
    bool twoRows;
    float center(int axis) const {
        return (q[axis]+q[axis+2]+q[axis+4]+q[axis+6])*.25f;
    }
    bool sameLocation(const Box &other) const {
        for (int axis=0;axis<2;++axis) {
            float lo=q[axis],hi=lo;
            for (int j=axis+2;j<8;j+=2) { lo=std::min(lo,q[j]); hi=std::max(hi,q[j]); }
            if (std::abs(center(axis)-other.center(axis))>.4f*(hi-lo)) return false;
        }
        return true;
    }
    Quad crop(float margin, float right=0) const {
        if ((!margin && !right) || twoRows) return q;
        auto extended=q;
        for (int i=0;i<2;++i) {
            extended[i]+=margin*(q[i]-q[i+2]);
            extended[i+6]+=margin*(q[i+6]-q[i+4]);
            extended[i+2]+=right*(q[i+2]-q[i]);
            extended[i+4]+=right*(q[i+4]-q[i+6]);
        }
        return convex(extended) ? extended : q;
    }
};

// Fixed 168 x 48 BGR CTC tensor. Two integral images keep the 31 x 31 window O(pixels).
// Only this private OCR input is changed. Color always comes from a separate RGB reading.
inline void normalizePlate(Floats &input) {
    constexpr int w=168,h=48,n=w*h,stride=w+1;
    if (input.size()!=3*n) throw std::invalid_argument("CTC crop size");
    std::vector<std::array<int,2>> sums(stride*(h+1));
    for (int y=0; y<h; ++y) {
        int sum=0,squares=0;
        for (int x=0; x<w; ++x) {
            int k=y*w+x;
            auto channel=[&](int i){return int((input[k+i*n]*.193f+.588f)*255+.5f);};
            int l=(29*channel(0)+150*channel(1)+77*channel(2)+128)>>8;
            input[k]=float(l);
            sum+=l;
            squares+=l*l;
            int a=y*stride+x+1;
            sums[a+stride]={sum+sums[a][0],squares+sums[a][1]};
        }
    }
    for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
        int l=std::max(0,x-15), r=std::min(w,x+16);
        int t=std::max(0,y-15), b=std::min(h,y+16);
        auto average=[&](int i) {
            return (sums[b*stride+r][i]-sums[b*stride+l][i]-sums[t*stride+r][i]+sums[t*stride+l][i])
                /double((b-t)*(r-l));
        };
        int k=y*w+x;
        double mean=average(0);
        int v=std::clamp(int(144+53*(input[k]-mean)/std::sqrt(average(1)-mean*mean+144)),0,255);
        input[k]=input[k+n]=input[k+2*n]=(v/255.f-.588f)/.193f;
    }
}

struct Letterbox {
    int w, h, left, top, inset;
    float scale;
    Floats tensor;

    // A full-width strip has the same row stride as the source. Only YOLO sees the strip.
    Letterbox(Image im, int side, int inset=0, bool gamma=false) : inset(inset) {
        im.data+=inset*im.w;
        im.h-=2*inset;
        scale = float(side)/std::max(im.w, im.h);
        int dw = std::max(1, int(std::round(im.w*scale)));
        int dh = std::max(1, int(std::round(im.h*scale)));
        w = std::max(96, (dw+31)/32*32);
        h = std::max(96, (dh+31)/32*32);
        left = (w-dw)/2;
        top = (h-dh)/2;
        tensor.assign(3*w*h, 114.f/255);
        im.resize(tensor,dw,dh,w,w*h,top*w+left,255,0);
        if (gamma) {
            // Apply after downsampling, never to the padding or the source frame.
            static const auto lut=[] {
                std::array<float,256> values{};
                for (int i=0;i<256;++i) values[i]=std::round(std::sqrt(i*255.0))/255.f;
                return values;
            }();
            for (int c=0;c<3;++c) for (int y=0;y<dh;++y) {
                auto row=tensor.data()+c*w*h+(y+top)*w+left;
                for (int x=0;x<dw;++x) row[x]=lut[int(row[x]*255+.5f)];
            }
        }
    }
    bool proposal(const float *row, Box &box) const {
        if (!std::all_of(row, row+14, [](float x){return std::isfinite(x);}) ||
            row[4]<.35f || (row[2]-row[0])/scale<16 || (row[3]-row[1])/scale<6) return false;
        box.score=row[4];
        box.twoRows=row[5]>.5f;
        for (int j=0; j<8; ++j) {
            box.q[j]=(row[6+j]-(j%2 == 0 ? left : top))/scale+(j%2 == 0 ? 0 : inset);
            if (std::abs(box.q[j]) > 1e6f) return false;
        }
        return convex(box.q);
    }
};

inline bool digit(char32_t c) { return c>=U'0' && c<=U'9'; }
inline bool alpha(char32_t c) { return c>=U'A' && c<=U'Z'; }
inline bool letter(char32_t c) { return alpha(c) && c!=U'I' && c!=U'O'; }
inline bool regionLetter(char32_t c) { return letter(c) || c==U'O'; }
inline bool symbol(char32_t c) { return digit(c) || letter(c); }
inline bool energy(char32_t c) { return letter(c) && c<=U'K'; }
inline bool province(char32_t c) { return alphabet.substr(1,31).find(c)!=alphabet.npos; }

enum class Fallback { none, glare, singleRow, police, format };

struct Result {
    Box box;
    std::u32string number;
    char32_t color;
    float mean, weakest;
    bool correctedZero = false;
    Fallback fallback = Fallback::none;
    Rules rules{};
    bool regionalSuffix() const {
        const auto &s=number;
        return s.size()==7 && province(s[0]) && regionLetter(s[1])
            && std::all_of(s.begin()+2,s.end()-1,symbol)
            && std::u32string_view(U"学警港澳挂领使").find(s.back())!=alphabet.npos;
    }
    bool common() const {
        const auto &s=number;
        if (s.size()<7 || !province(s[0]) || !regionLetter(s[1])) return false;
        if (s.size()==7) return std::all_of(s.begin()+2,s.end(),symbol);
        return s.size()==8 && ((energy(s[2]) && symbol(s[3]) && std::all_of(s.begin()+4,s.end(),digit))
            || (energy(s[7]) && std::all_of(s.begin()+2,s.end()-1,digit)));
    }
    bool police() const {
        return number.size()==7 && number.back()==U'警' && regionalSuffix();
    }
    bool plausible() const {
        return box.score>=rules.minDetection && mean>=rules.minMean && validFormat();
    }
    bool validFormat() const {
        const auto &s=number;
        if (s.size()<7) return false;
        if (common()) return true;
        if (s.size()==7) {
            if (regionalSuffix()) return true;
            if (s.substr(0,2)==U"民航" && std::all_of(s.begin()+2,s.end(),symbol)) return true;
            if ((s[0]==U'使'||s[0]==U'领') && std::all_of(s.begin()+1,s.end(),digit)) return true;
        }
        if (s.size()==8 && box.twoRows && province(s[0]) && std::all_of(s.begin()+1,s.end(),digit)) return true;
        return (s.size()==8 || s.size()==9) && s.substr(0,2)==U"WJ"
            && std::all_of(s.begin()+2,s.end(),[](auto c){return alpha(c)||digit(c);});
    }
    bool stable() const {
        return box.score>=rules.stableDetection && mean>=rules.stableMean && weakest>=rules.stableWeak && (common() || police());
    }
    // A low detector score alone cannot overrule confident text. Also require a
    // wide quad inconsistent with a stacked layout, or a colour cue for police.
    Fallback referenceRetry() const {
        if (box.score<rules.minDetection) return Fallback::none;
        if (rules.formatRetry && !validFormat() && box.score>=rules.formatDetection &&
            (!box.twoRows || box.score>=rules.doubleLimit)) return Fallback::format;
        if (plausible()) {
            if (police()) {
                if (box.twoRows || (mean>=rules.overrideMean && weakest>=rules.overrideWeak)) return Fallback::none;
            } else if (!common()) return Fallback::none;
            else if (mean>=rules.stableMean && weakest>=rules.stableWeak) {
                const auto &q=box.q;
                if (!box.twoRows || box.score>=rules.stableDetection ||
                    std::hypot(q[2]-q[0],q[3]-q[1])<rules.wideRatio*std::hypot(q[6]-q[0],q[7]-q[1]))
                    return Fallback::none;
            }
        }
        if (box.twoRows) return box.score<rules.doubleLimit ? Fallback::singleRow : Fallback::none;
        return box.score>=rules.stableDetection ? Fallback::police : Fallback::none;
    }
    bool acceptsReference(Fallback reason) const {
        if (!(box.score>=rules.minDetection && mean>=rules.retryMean && weakest>=rules.retryWeak)) return false;
        if (reason==Fallback::format) return plausible() && (!police() || (rules.policeRetry && color==U'白'));
        if (box.twoRows) return false;
        if (reason==Fallback::police) return color==U'白' && police();
        return reason==Fallback::singleRow && common();
    }
};

inline Result decode(const float *chars, const float *tones, Box box, int steps=8,
                     std::u32string_view labels=alphabet, const Rules &rules={}) {
    bool ctc=labels==ctcAlphabet || labels==referenceAlphabet;
    if (ctc ? (steps!=21 && steps!=42) : steps!=8)
        throw std::invalid_argument("Unexpected character sequence length");
    Result r{box, {}, tones ? colors[std::max_element(tones,tones+5)-tones] : U'\0', 0, 1};
    r.rules=rules;
    int previous=0;
    for (int i=0; i<steps; ++i) {
        const float *row=chars+i*labels.size();
        auto best=std::max_element(row,row+labels.size());
        int index=int(best-row);
        bool emit=index!=0 && (!ctc || index!=previous);
        previous=index;
        if (!emit) continue;
        r.number.push_back(labels[index]);
        double denom=0;
        for (size_t j=0; j<labels.size(); ++j) denom+=std::exp(double(row[j]-*best));
        float probability=float(1/denom);
        r.mean+=probability;
        r.weakest=std::min(r.weakest,probability);
    }
    if (!r.number.empty()) r.mean/=r.number.size();
    // The reference CTC alphabet lacks O. Normalize after collapsing repeated emissions.
    if (rules.correctZero && r.number.size()>=2 && r.number[1]==U'0' &&
        (labels==referenceAlphabet || ((r.number.size()==7 || r.number.size()==8) && province(r.number[0])))) {
        r.number[1]=U'O';
        r.correctedZero=labels==referenceAlphabet || r.common() || r.regionalSuffix();
        if (!r.correctedZero) r.number[1]=U'0';
    }
    return r;
}

// A second detector proposal for the same location isn't a second vehicle.
inline void distinctBoxes(std::vector<Box> &boxes, float threshold) {
    size_t kept=0;
    for (const auto &box:boxes) {
        if (box.score<threshold) continue;
        size_t i=0;
        while (i<kept && !boxes[i].sameLocation(box)) ++i;
        if (i==kept) boxes[kept++]=box;
    }
    boxes.resize(kept);
}

struct Stability {
    std::u32string previous;
    // Skip a verified plate while it remains in view so a second plate can be tracked.
    std::unordered_map<std::u32string,int64_t> confirmed;
    int hits=0,consecutive=0;
    bool onlyVerified=false;
    int64_t last=0,nextCenter=0,nextDetail=0,lastGlare=-900;
    float x=0, y=0;
    void resetCandidate() { previous.clear(); hits=consecutive=0; last=0; }
    void confirm(const std::u32string &number, int64_t keepUntil=0) {
        confirmed[number]=keepUntil;
        resetCandidate();
    }
    bool newReading(const Result &p) const { return !confirmed.count(p.number) && p.plausible(); }
    bool tracking(int64_t ms) const { return hits>0 && ms>last && ms-last<=1300; }
    bool tryGlare(int64_t ms) {
        // A center-strip candidate must stay on the center path until confirmation.
        if (tracking(ms) ? lastGlare!=last : ms-lastGlare<900) return false;
        lastGlare=ms;
        return true;
    }
    // Probe less often while idle. Never throttle the next observation of a live candidate.
    bool tryCenter(int64_t ms) {
        if (ms<nextCenter && ms<nextDetail && !tracking(ms)) return false;
        nextCenter=ms+600;
        return true;
    }
    bool tryDetail(int64_t ms) {
        if (ms<nextDetail && !tracking(ms)) return false;
        nextDetail=ms+1800;
        return true;
    }
    bool canTrack(const Result &p, int w, int h) const {
        return !confirmed.count(p.number) &&
               std::abs(p.box.center(0)/w-.5f)<.39f && std::abs(p.box.center(1)/h-.5f)<.18f && p.stable() && (p.rules.policeLive || p.common());
    }
    int update(const std::vector<Result> &items, int w, int h, int64_t ms,
               bool searchedAllScales=true, bool mobile=true) {
        if (hits>0 && ms<=last) return -1;
        // A skipped detail pass cannot tell us whether a distant plate has left.
        if (searchedAllScales) {
            for (auto it=confirmed.begin(); it!=confirmed.end();) {
                if (ms>=it->second && std::none_of(items.begin(),items.end(),
                    [&](const Result &p){ return p.number==it->first; })) it=confirmed.erase(it);
                else ++it;
            }
        }
        int best=-1;
        double distance=1;
        bool active=tracking(ms);
        onlyVerified=!items.empty();
        for (size_t i=0; i<items.size(); ++i) {
            auto &p=items[i];
            if (!confirmed.count(p.number)) onlyVerified=false;
            if (!canTrack(p,w,h)) continue;
            float dx=p.box.center(0)/w-.5f, dy=p.box.center(1)/h-.5f;
            if (mobile && active && previous==p.number &&
                std::hypot(double(p.box.center(0)/w-x),double(p.box.center(1)/h-y))<=.13) {
                best=int(i);
                break;
            }
            double dist=std::hypot(double(dx),double(dy));
            if (dist<distance) {
                best=int(i);
                distance=dist;
            }
        }
        if (best<0) {
            // At most one missing frame in four. A new gap discards hits before the old gap.
            if (mobile && active && consecutive>0) {
                hits=consecutive;
                consecutive=0;
            } else resetCandidate();
            return -1;
        }
        auto &p=items[best];
        float nx=p.box.center(0)/w, ny=p.box.center(1)/h;
        bool same=active && previous==p.number && std::hypot(double(nx-x),double(ny-y))<=.13;
        consecutive=same ? consecutive+1 : 1;
        hits=same ? hits+1 : 1;
        previous=p.number;
        last=ms;
        x=nx; y=ny;
        return hits>=p.rules.frames ? best : -1;
    }
};
}
