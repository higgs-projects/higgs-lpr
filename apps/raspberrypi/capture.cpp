// All live sources and offline MJPEG replay share the same recognition pipeline.
#include "Runtime.hpp"
#include "camera/Source.hpp"
extern "C" {
#include <libavformat/avformat.h>
#include <json-c/json.h>
#include <turbojpeg.h>
#include <openssl/rand.h>
#include <openssl/sha.h>
}
#include <atomic>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <csignal>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

namespace fs = std::filesystem;
using Bytes = std::vector<unsigned char>;
using Clock = std::chrono::steady_clock;
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;

static std::string hex(const unsigned char *bytes, size_t n) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (size_t i=0; i<n; ++i) {
        result += digits[bytes[i] >> 4];
        result += digits[bytes[i] & 15];
    }
    return result;
}
static std::string identifier() {
    unsigned char raw[16];
    if (RAND_bytes(raw, sizeof(raw)) != 1) throw std::runtime_error("UUID generation failed");
    raw[6] = (raw[6] & 15) | 64;
    raw[8] = (raw[8] & 63) | 128;
    auto s = hex(raw, sizeof(raw));
    return s.substr(0,8)+"-"+s.substr(8,4)+"-"+s.substr(12,4)+"-"+s.substr(16,4)+"-"+s.substr(20);
}
static std::string utf8(const std::u32string &s) {
    std::string out;
    for (char32_t c : s) { // The model alphabet is ASCII or BMP Chinese.
        if (c < 128) out += char(c);
        else if (c < 2048) { out += char(192 | (c>>6)); out += char(128 | (c&63)); }
        else { out += char(224 | (c>>12)); out += char(128 | ((c>>6)&63)); out += char(128 | (c&63)); }
    }
    return out;
}
struct Frame {
    Bytes jpeg;
    int64_t capturedAt;
    double seconds;
    char camera=0;
};
static void writeFile(const fs::path &path, const void *bytes, size_t length) {
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(path, std::ios::binary);
    output.write(static_cast<const char *>(bytes), length);
    output.close();
}

// Only the systemd recorder shares its active filename with the disk monitor.
// Publish before opening a new file, and retire the old name only after close.
class SegmentRecorder {
    fs::path directory, runtime;
    std::ofstream file;
    double started=0, nextCheck=0;
    bool paused=false;
    char recordedCamera=0;

    void announce(const std::string &name) {
        if (runtime.empty()) return;
        auto tmp=runtime/"recording.tmp";
        writeFile(tmp,name.data(),name.size());
        fs::rename(tmp,runtime/"recording");
    }
public:
    SegmentRecorder(const fs::path &dir,const char *heartbeat):directory(dir) {
        if (heartbeat && !dir.empty()) runtime=fs::path(heartbeat).parent_path();
        file.exceptions(std::ios::failbit|std::ios::badbit);
    }
    void append(const Frame &frame) try {
        if (directory.empty()) return;
        if (!runtime.empty() && frame.seconds>=nextCheck) {
            nextCheck=frame.seconds+1;
            std::error_code error;
            // Keep some headroom for samples even if the manager is offline.
            auto space=fs::space(directory,error);
            bool stop=error || space.available<512000000 || fs::exists(runtime/"pause-recording",error);
            if (stop && !paused) {
                if (file.is_open()) file.close();
                announce("-");
            }
            paused=stop;
        }
        if (paused) return;
        if (!file.is_open() || recordedCamera!=frame.camera || frame.seconds-started>=60) {
            if (file.is_open()) file.close();
            auto name=std::to_string(frame.capturedAt)+"-"+identifier()+".mjpeg";
            announce(name);
            file.open(directory/name,std::ios::binary);
            started=frame.seconds;
            recordedCamera=frame.camera;
        }
        file.write(reinterpret_cast<const char *>(frame.jpeg.data()),frame.jpeg.size());
    } catch (const std::exception &e) {
        if (runtime.empty()) throw;
        // A recording write failure must not stop the inference worker.
        std::cerr<<"Recording paused: "<<e.what()<<"\n";
        file.exceptions(std::ios::goodbit);
        if (file.is_open()) file.close();
        file.clear();
        file.exceptions(std::ios::failbit|std::ios::badbit);
        paused=true;
        nextCheck=frame.seconds+5;
        try { announce("-"); } catch (const std::exception &) {}
    }
    void close() {
        if (file.is_open()) file.close();
        paused=false;
        nextCheck=0;
        if (!runtime.empty()) {
            std::error_code error;
            fs::remove(runtime/"recording",error);
        }
    }
};

// The manager renews a short lease in the systemd runtime directory while a
// phone is watching. Only this worker touches preview files. The camera thread
// can skip a busy slot and never waits for a viewer or for JPEG encoding.
class CameraPreview {
    std::mutex mutex;
    std::condition_variable changed;
    std::atomic<bool> wanted{false};
    bool stopping=false;
    std::thread worker;
    AVPacket *slot=nullptr;

    void publish(const fs::path &dir) {
        const auto request=dir/"live.request", temp=dir/"live.tmp", image=dir/"live.jpg";
        std::unique_lock lock(mutex);
        bool published=true; // Discard a stale frame after a service restart.
        while (!stopping) {
            std::error_code error;
            auto stamp=fs::last_write_time(request,error);
            auto now=fs::file_time_type::clock::now();
            if (error || stamp>now || stamp<=now-std::chrono::seconds(2)) {
                if (published) fs::remove(image,error);
                published=false;
                changed.wait_for(lock,std::chrono::milliseconds(350),[&]{return stopping;});
                continue;
            }
            wanted=true;
            changed.wait_for(lock,std::chrono::seconds(1),[&]{return stopping || slot->size>0;});
            wanted=false;
            if (stopping) break;
            if (!slot->size) continue;
            try {
                writeFile(temp,slot->data,slot->size);
                fs::rename(temp,image);
                published=true;
            } catch (const std::exception &) {
                fs::remove(temp,error);
            }
            av_packet_unref(slot);
            changed.wait_for(lock,std::chrono::milliseconds(250),[&]{return stopping;});
        }
        std::error_code error;
        fs::remove(image,error);
    }

public:
    explicit CameraPreview(const char *heartbeat) {
        if (!heartbeat || !(slot=av_packet_alloc())) return;
        try {
            worker=std::thread(&CameraPreview::publish,this,fs::path(heartbeat).parent_path());
        } catch (const std::exception &e) {
            std::cerr<<"Camera preview unavailable: "<<e.what()<<"\n";
        }
    }
    void offer(const AVPacket *packet) {
        if (!wanted.load(std::memory_order_relaxed)) return;
        std::unique_lock lock(mutex,std::try_to_lock);
        // Never retain V4L2 mmap buffers beyond the input callback. Copy only
        // the compressed frames requested by the preview (at most 4 per second).
        if (lock && wanted && av_new_packet(slot,packet->size)==0) {
            std::copy_n(packet->data, packet->size, slot->data);
            wanted=false;
            changed.notify_one();
        }
    }
    ~CameraPreview() {
        if (worker.joinable()) {
            { std::lock_guard lock(mutex); stopping=true; }
            changed.notify_one();
            worker.join();
        }
        av_packet_free(&slot);
    }
};

class Recognizer {
    plate::Engine engine;
    tjhandle decoder = tjInitDecompress();
    std::vector<uint32_t> pixels;
    void preview(const plate::Box &box,int w,int h) {
        float left=w,top=h,right=0,bottom=0;
        for (size_t i=0;i<8;i+=2) {
            left=std::min(left,box.q[i]); top=std::min(top,box.q[i+1]);
            right=std::max(right,box.q[i]); bottom=std::max(bottom,box.q[i+1]);
        }
        int x=std::clamp(int(std::floor(left)),0,w-1), y=std::clamp(int(std::floor(top)),0,h-1);
        int width=std::clamp(int(std::ceil(right)),x+1,w)-x;
        int height=std::clamp(int(std::ceil(bottom)),y+1,h)-y;
        auto compressor=tjInitCompress();
        if (!compressor) return;
        unsigned char *out=nullptr;
        unsigned long size=0;
        int rc=tjCompress2(compressor,reinterpret_cast<unsigned char *>(pixels.data()+y*w+x),
                           width,w*4,height,TJPF_BGRA,&out,&size,TJSAMP_420,85,TJFLAG_FASTDCT);
        std::unique_ptr<unsigned char,decltype(&tjFree)> buffer(out,tjFree);
        tjDestroy(compressor);
        if (rc==0) {
            auto tmp=store/".latest.jpg.tmp";
            writeFile(tmp,buffer.get(),size);
            fs::rename(tmp,store/"latest.jpg");
        }
    }
    std::unordered_map<std::string,double> seen;
    fs::path store;
    std::string model;
    bool misses;
public:
    Recognizer(const char *detector, const char *ocr, fs::path root, bool keep):
        engine(detector,ocr), store(std::move(root)), model(fs::path(ocr).stem().string()), misses(keep) {
        if (!decoder) throw std::runtime_error("JPEG decoder unavailable");
        fs::create_directories(store/"pending");
    }
    ~Recognizer() { tjDestroy(decoder); }

    void process(const Frame &frame) {
        int w,h,subsampling,colorSpace;
        const auto &jpg=frame.jpeg;
        if (tjDecompressHeader3(decoder,jpg.data(),jpg.size(),&w,&h,&subsampling,&colorSpace) ||
            w<10 || h<10 || w>8192 || h>8192 || int64_t(w)*h>24000000)
            throw std::runtime_error("Invalid JPEG dimensions");
        pixels.resize(size_t(w)*h);
        if (tjDecompress2(decoder,jpg.data(),jpg.size(),reinterpret_cast<unsigned char *>(pixels.data()),
                          w,0,h,TJPF_BGRA,TJFLAG_FASTDCT)) throw std::runtime_error("Invalid JPEG scan");
        // 车载采集按抽取的独立帧做完整识别，采集器再按时间去重，避免高速过车必须连续命中。
        auto results=engine.scan({pixels.data(),w,h},false);
        for (auto it=seen.begin(); it!=seen.end();) {
            if (it->second<=frame.seconds) it=seen.erase(it); else ++it;
        }
        auto keyFor=[](const plate::Result &r){ return r.number.empty()?std::string("unread"):utf8(r.number); };
        auto fresh=std::find_if(results.begin(),results.end(),[&](const auto &r){return !seen.count(keyFor(r));});
        if (fresh==results.end() && (!results.empty() || !misses || seen.count("miss"))) return;
        if (fresh!=results.end()) std::rotate(results.begin(),fresh,fresh+1);
        const auto *hit=results.empty()?nullptr:&results.front();
        auto id=identifier();
        unsigned char digest[SHA256_DIGEST_LENGTH];
        SHA256(jpg.data(),jpg.size(),digest);
        Json metadata(json_object_new_object(),json_object_put);
        auto add=[&](const char *k,json_object *v){json_object_object_add(metadata.get(),k,v);};
        auto str=[&](const char *k,const std::string &s){add(k,json_object_new_string(s.c_str()));};
        str("id",id); str("platform","raspberrypi"); str("source","车载采集"); str("model",model);
        if (frame.camera) str("camera",frame.camera=='d'?"IMX296":"IMX462");
        str("sha256",hex(digest,sizeof(digest)));
        add("history",json_object_new_boolean(false));
        add("width",json_object_new_int(w)); add("height",json_object_new_int(h));
        add("capturedAt",json_object_new_int64(frame.capturedAt));
        auto writePlate=[&](json_object *row,const plate::Result *hit){
            auto add=[&](const char *k,json_object *v){json_object_object_add(row,k,v);};
            auto str=[&](const char *k,const std::string &v){add(k,json_object_new_string(v.c_str()));};
            auto number=hit?utf8(hit->number):std::string();
            auto predicted=number;
            if (hit && hit->correctedZero) {
                auto raw=hit->number;
                raw[1]=U'0';
                predicted=utf8(raw);
            }
            str("predicted",predicted); str("number",number);
            str("color",hit && hit->color ? utf8({hit->color}) : "");
            add("fallback",json_object_new_boolean(hit && hit->fallback!=plate::Fallback::none));
            add("doubleRow",json_object_new_boolean(hit && hit->box.twoRows));
            auto corners=json_object_new_array();
            add("corners",corners);
            if (hit) for (int i=0; i<8; i+=2) {
                auto point=json_object_new_array();
                json_object_array_add(point,json_object_new_double(std::clamp(hit->box.q[i]/w,0.f,1.f)));
                json_object_array_add(point,json_object_new_double(std::clamp(hit->box.q[i+1]/h,0.f,1.f)));
                json_object_array_add(corners,point);
            }
            if (!hit || !hit->validFormat()) str("problem",hit?"读数待核对":"未定位");
        };
        writePlate(metadata.get(),hit);
        if (results.size()>1) {
            auto extras=json_object_new_array();
            add("additionalPlates",extras);
            for (size_t i=1;i<results.size();++i) {
                auto row=json_object_new_object();
                json_object_array_add(extras,row);
                writePlate(row,&results[i]);
            }
        }
        auto pending=store/"pending", draft=pending/("."+id);
        fs::create_directory(draft);
        try {
            writeFile(draft/"photo.jpg",jpg.data(),jpg.size());
            std::string json=json_object_to_json_string_ext(metadata.get(),JSON_C_TO_STRING_PLAIN);
            writeFile(draft/"sample.json",json.data(),json.size());
            fs::rename(draft,pending/id);
        } catch (...) { fs::remove_all(draft); throw; }
        if (hit) preview(hit->box,w,h);
        if (results.empty()) seen["miss"]=frame.seconds+30;
        for (const auto &r:results) seen[keyFor(r)]=frame.seconds+30;
        std::cout << id << " " << (hit?keyFor(*hit):"miss") << std::endl;
    }
};

struct Latest {
    std::mutex mutex;
    std::condition_variable changed;
    std::optional<Frame> pending;
    bool finished=false;
    std::exception_ptr error;
    size_t skipped=0;
    void infer(Recognizer &recognizer) {
        try {
            while (true) {
                std::unique_lock lock(mutex);
                changed.wait(lock,[&]{return finished || pending;});
                if (!pending) return;
                auto frame=std::move(*pending);
                pending.reset();
                lock.unlock();
                recognizer.process(frame);
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            error=std::current_exception();
        }
    }
};

static int run(int argc,char **argv) {
    if (argc==3 && std::string(argv[1])=="--v4l2-feed") {
        camera::v4l2Feed(std::stod(argv[2]));
        return 0;
    }
    if (argc<6) {
        std::cerr<<"Usage: higgs-capture DETECTOR.onnx OCR.onnx STORE INPUT.mjpeg|-|--v4l2|--rtsp|--dual FPS [--keep-misses] [--record DIR]\n";
        return 2;
    }
    const std::string input=argv[4];
    const bool live=input=="-" || input=="--v4l2" || input=="--rtsp" || input=="--dual";
    const double fps=std::stod(argv[5]);
    if (!std::isfinite(fps) || fps<=0) throw std::runtime_error("Invalid input FPS");
    fs::path recording;
    bool misses=false;
    for (int i=6;i<argc;++i) {
        std::string opt=argv[i];
        if (opt=="--record" && i+1<argc) recording=argv[++i];
        else if (opt=="--keep-misses") misses=true;
        else throw std::runtime_error("Unknown or incomplete option: "+opt);
    }
    Recognizer recognizer(argv[1],argv[2],argv[3],misses);
    const char *heartbeat=std::getenv("HIGGS_HEARTBEAT");
    const char *managed=live && recording==fs::path(argv[3])/"drives" ? heartbeat : nullptr;
    if (!recording.empty()) {
        std::error_code error;
        fs::create_directories(recording,error);
        if (error && !managed) throw fs::filesystem_error("Recording directory",recording,error);
        if (error) std::cerr<<"Recording unavailable: "<<error.message()<<"\n";
    }
    SegmentRecorder recorder(recording,managed);
    size_t count=0;
    Latest latest;
    std::thread worker;
    if (live) {
        // Ctrl+C stops rpicam-vid. Drain its pipe and finish the last JPEG/sample.
        if (input=="-" || input=="--dual") std::signal(SIGINT,SIG_IGN);
        worker=std::thread(&Latest::infer,&latest,std::ref(recognizer));
    }
    auto finish=[&] {
        if (worker.joinable()) {
            { std::lock_guard lock(latest.mutex); latest.finished=true; }
            latest.changed.notify_one();
            worker.join();
        }
    };
    try {
        auto start=Clock::now();
        CameraPreview preview(live ? heartbeat : nullptr);
        double lastHeartbeat=-3;
        auto consume=[&](char source,const AVPacket *packet) {
            if (packet->size<=0 || packet->size>16*1024*1024) throw std::runtime_error("Invalid JPEG size");
            double seconds=live?std::chrono::duration<double>(Clock::now()-start).count():count/fps;
            auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            Frame frame{{packet->data,packet->data+packet->size},ms,seconds,source};
            preview.offer(packet);
            recorder.append(frame);
            ++count;
            if (live) {
                std::lock_guard lock(latest.mutex);
                if (latest.error) std::rethrow_exception(latest.error);
                latest.skipped+=latest.pending.has_value();
                latest.pending=std::move(frame);
                latest.changed.notify_one();
                if (heartbeat && seconds-lastHeartbeat>=3) {
                    auto temporary=std::string(heartbeat)+".tmp";
                    auto counters=std::to_string(count)+" "+std::to_string(latest.skipped);
                    writeFile(temporary,counters.data(),counters.size());
                    fs::rename(temporary,heartbeat);
                    lastHeartbeat=seconds;
                }
            } else recognizer.process(frame);
        };
        if (input=="--dual") camera::dual(consume);
        else camera::capture(input,fps,[&](const AVPacket *packet){consume(0,packet);},[&] {
            // Finalize the old segment immediately. Never append across an RTSP outage.
            recorder.close();
            lastHeartbeat=-3;
            if (heartbeat) {
                std::error_code error;
                fs::remove(heartbeat,error);
            }
        });
        if (!count && (input=="-" || !live)) throw std::runtime_error("Empty camera input");
        recorder.close();
    } catch (...) { finish(); throw; }
    finish();
    if (latest.error) std::rethrow_exception(latest.error);
    std::cerr<<"Received "<<count<<" frames; skipped for live inference: "<<latest.skipped<<"\n";
    return 0;
}
int main(int argc,char **argv) {
    try { return run(argc,argv); }
    catch (const std::exception &e) { std::cerr<<e.what()<<"\n"; return 1; }
}
