#include "Source.hpp"
#include "Jpeg.hpp"
extern "C" {
#include <libavdevice/avdevice.h>
}
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace camera {
namespace {
using Clock=std::chrono::steady_clock;
volatile std::sig_atomic_t stopping=0;
void stop(int) { stopping=1; }
std::string setting(const char *name, const char *fallback) {
    const char *value=std::getenv(name);
    return value && *value ? value : fallback;
}

struct Session {
    AVFormatContext *input=nullptr;
    AVPacket *packet=av_packet_alloc();
    AVDictionary *options=nullptr;
    Clock::time_point deadline=Clock::time_point::max();

    ~Session() {
        av_dict_free(&options);
        av_packet_free(&packet);
        avformat_close_input(&input);
    }
    static int interrupt(void *opaque) {
        return stopping || Clock::now()>=static_cast<Session *>(opaque)->deadline;
    }
    void option(const char *key, const std::string &value) {
        if (av_dict_set(&options,key,value.c_str(),0)<0) throw std::bad_alloc();
    }
    void read(const std::string &source, double fps, const Receive &receive) {
        if (!packet) throw std::bad_alloc();
        bool network=source=="--rtsp", device=source=="--v4l2";
        std::string path=source=="-" ? "pipe:0" : source;
        const char *format="mjpeg";
        if (device) {
            format="video4linux2";
            path=setting("VIDEO_DEVICE","/dev/video0");
            option("input_format",setting("VIDEO_FORMAT","mjpeg"));
            option("video_size",setting("WIDTH","1280")+"x"+setting("HEIGHT","720"));
            option("framerate",std::to_string(static_cast<int>(fps)));
        } else if (network) {
            format="rtsp";
            std::ifstream file(setting("RTSP_FILE","/var/lib/higgs-manager/rtsp.url"));
            if (!std::getline(file,path) || path.rfind("rtsp://",0)!=0)
                throw std::runtime_error("RTSP address missing");
            option("rtsp_transport",setting("RTSP_TRANSPORT","tcp"));
            option("allowed_media_types","video");
            option("timeout","5000000");
            deadline=Clock::now()+std::chrono::seconds(8);
        }
        const auto *demux=av_find_input_format(format);
        if (!demux) throw std::runtime_error("Camera input backend unavailable in FFmpeg");
        input=avformat_alloc_context();
        if (!input) throw std::bad_alloc();
        if (network || device) input->interrupt_callback={interrupt,this};
        if (avformat_open_input(&input,path.c_str(),demux,&options)<0)
            throw std::runtime_error("Cannot open camera input");
        // RTSP SDP already identifies the codec. Probing an entire GOP here
        // delays the first frame and creates a burst of stale frames on reconnect.
        int stream=av_find_best_stream(input,AVMEDIA_TYPE_VIDEO,-1,-1,nullptr,0);
        if (stream<0) throw std::runtime_error("Missing camera video stream");
        auto params=input->streams[stream]->codecpar;
        const bool direct=params->codec_id==AV_CODEC_ID_MJPEG;
        Jpeg jpeg;
        if (!direct) jpeg.open(params);
        // RTSP cameras set their own rate. Drop excess frames before JPEG encoding.
        auto next=Clock::now();
        auto period=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1/fps));
        auto due=[&] {
            if (!network) return true;
            auto now=Clock::now();
            deadline=now+std::chrono::seconds(8);
            if (now+period/20<next) return false;
            next=std::max(next+period,now+period/2);
            return true;
        };
        int status=0;
        while (!stopping && (status=av_read_frame(input,packet))>=0) {
            if (packet->stream_index==stream && packet->size>0 && !(packet->flags&AV_PKT_FLAG_CORRUPT)) {
                if (network && Clock::now()>=deadline) break;
                if (!direct) jpeg.push(packet,receive,due);
                else if (due()) receive(packet);
            }
            av_packet_unref(packet);
        }
        if (!stopping && (network || device || status!=AVERROR_EOF))
            throw std::runtime_error("Camera stream interrupted");
    }
};
}

void capture(const std::string &input, double fps, const Receive &receive,
             const std::function<void()> &disconnected) {
    if (input=="--v4l2" || input=="--rtsp") {
        std::signal(SIGINT,stop);
        std::signal(SIGTERM,stop);
        if (input=="--v4l2") avdevice_register_all();
    }
    if (input!="--rtsp") {
        Session().read(input,fps,receive);
        return;
    }
    // FFmpeg diagnostics may contain credentials. Do not forward them to journald.
    av_log_set_level(AV_LOG_QUIET);
    int delay=1;
    while (!stopping) {
        bool delivering=false, connected=false;
        try {
            Session().read(input,fps,[&](const AVPacket *packet) {
                delivering=true;
                receive(packet);
                delivering=false;
                connected=true;
                delay=1;
            });
        } catch (const std::runtime_error &e) {
            if (delivering) throw; // storage and inference errors are not network failures
            if (stopping) break;
            if (connected) disconnected();
            std::cerr<<e.what()<<"; retry RTSP in "<<delay<<"s\n";
            for (int i=0;i<delay*10 && !stopping;++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            delay=std::min(30,delay*2);
        }
    }
}
}
