#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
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
    void resize(Floats &out, int width, int height, int stride, int plane,
                int offset, float divisor, float shift, bool ctc=false) const {
        for (int y=0; y<height; ++y) {
            for (int x=0; x<width; ++x) {
                auto c = sample((x+.5f)*w/width-.5f, (y+.5f)*h/height-.5f);
                int k = offset + y*stride + x;
                for (int ch=0; ch<3; ++ch) {
                    auto value=(c >> (ctc ? 8*ch : 16-8*ch)) & 255;
                    out[k+ch*plane] = ctc ? (value/255.f-.588f)/.193f : value/divisor-shift;
                }
            }
        }
    }
    // Map unit square -> plate quad, then resize the whole crop, including both rows.
    Floats rectify(Quad q, int width=160, int height=64, bool ctc=false) const {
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
        Floats out(3*width*height);
        Image{flat.data(),cw,ch}.resize(out,width,height,width,width*height,0,127.5f,1,ctc);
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
};

struct Letterbox {
    int w, h, left, top;
    float scale;
    Floats tensor;

    Letterbox(Image im, bool quick) {
        scale = (quick ? 384.f : 640.f)/std::max(im.w, im.h);
        int dw = std::max(1, int(std::round(im.w*scale)));
        int dh = std::max(1, int(std::round(im.h*scale)));
        w = std::max(96, (dw+31)/32*32);
        h = std::max(96, (dh+31)/32*32);
        left = (w-dw)/2;
        top = (h-dh)/2;
        tensor.assign(3*w*h, 114.f/255);
        im.resize(tensor,dw,dh,w,w*h,top*w+left,255,0);
    }
    bool proposal(const float *row, Box &box) const {
        if (!std::all_of(row, row+14, [](float x){return std::isfinite(x);}) ||
            row[4]<.35f || (row[2]-row[0])/scale<16 || (row[3]-row[1])/scale<6) return false;
        box.score=row[4];
        box.twoRows=row[5]>.5f;
        for (int j=0; j<8; ++j) {
            box.q[j]=(row[6+j]-(j%2 == 0 ? left : top))/scale;
            if (std::abs(box.q[j]) > 1e6f) return false;
        }
        return convex(box.q);
    }
};

inline bool digit(char32_t c) { return c>=U'0' && c<=U'9'; }
inline bool alpha(char32_t c) { return c>=U'A' && c<=U'Z'; }
inline bool letter(char32_t c) { return alpha(c) && c!=U'I' && c!=U'O'; }
inline bool symbol(char32_t c) { return digit(c) || letter(c); }
inline bool energy(char32_t c) { return letter(c) && c<=U'K'; }
inline bool province(char32_t c) { return alphabet.substr(1,31).find(c)!=alphabet.npos; }

struct Result {
    Box box;
    std::u32string number;
    char32_t color;
    float mean, weakest;
    bool common() const {
        const auto &s=number;
        if (s.size()<7 || !province(s[0]) || !letter(s[1])) return false;
        if (s.size()==7) return std::all_of(s.begin()+2,s.end(),symbol);
        return s.size()==8 && ((energy(s[2]) && symbol(s[3]) && std::all_of(s.begin()+4,s.end(),digit))
            || (energy(s[7]) && std::all_of(s.begin()+2,s.end()-1,digit)));
    }
    bool plausible() const {
        const auto &s=number;
        if (!(box.score>=.40f && mean>=.65f) || s.size()<7) return false;
        if (common()) return true;
        if (s.size()==7) {
            if (province(s[0]) && letter(s[1]) && std::all_of(s.begin()+2,s.end()-1,symbol)
                && std::u32string_view(U"学警港澳挂领使").find(s.back())!=alphabet.npos) return true;
            if (s.substr(0,2)==U"民航" && std::all_of(s.begin()+2,s.end(),symbol)) return true;
            if ((s[0]==U'使'||s[0]==U'领') && std::all_of(s.begin()+1,s.end(),digit)) return true;
        }
        if (s.size()==8 && box.twoRows && province(s[0]) && std::all_of(s.begin()+1,s.end(),digit)) return true;
        return (s.size()==8 || s.size()==9) && s.substr(0,2)==U"WJ"
            && std::all_of(s.begin()+2,s.end(),[](auto c){return alpha(c)||digit(c);});
    }
    bool stable() const {
        return common() && box.score>=.53f && mean>=.88f && weakest>=.58f;
    }
};

inline Result decode(const float *chars, const float *tones, Box box, int steps=8, bool ctc=false) {
    if (ctc ? (steps!=21 && steps!=42) : steps!=8)
        throw std::invalid_argument("Unexpected character sequence length");
    auto labels=ctc ? ctcAlphabet : alphabet;
    Result r{box, {}, colors[std::max_element(tones,tones+5)-tones], 0, 1};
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
    return r;
}

struct Stability {
    std::u32string previous;
    int hits=0;
    int64_t last=0;
    float x=0, y=0;
    int update(const std::vector<Result> &items, int w, int h, int64_t ms) {
        int best=-1;
        double distance=1;
        for (size_t i=0; i<items.size(); ++i) {
            auto &p=items[i];
            float dx=p.box.center(0)/w-.5f, dy=p.box.center(1)/h-.5f;
            double dist=std::hypot(double(dx),double(dy));
            if (std::abs(dx)<.39f && std::abs(dy)<.18f && dist<distance && p.stable()) {
                best=int(i);
                distance=dist;
            }
        }
        if (best<0) { *this={}; return -1; }
        auto &p=items[best];
        float nx=p.box.center(0)/w, ny=p.box.center(1)/h;
        bool same=previous==p.number && ms>last && ms-last<=1300 &&
                  std::hypot(double(nx-x),double(ny-y))<=.13;
        hits=same ? hits+1 : 1;
        previous=p.number;
        last=ms;
        x=nx; y=ny;
        return hits>=3 ? best : -1;
    }
};
}
