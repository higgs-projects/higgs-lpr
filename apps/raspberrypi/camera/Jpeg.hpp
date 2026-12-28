#pragma once
#include "Source.hpp"
extern "C" {
#include <libswscale/swscale.h>
}

namespace camera {
// Non-MJPEG inputs only. Decode inter-frame dependencies before rate limiting.
// Keep codec buffers and conversion tables across frames.
class Jpeg {
    AVCodecContext *decoder=nullptr, *encoder=nullptr;
    AVFrame *decoded=av_frame_alloc(), *converted=av_frame_alloc();
    AVPacket *output=av_packet_alloc();
    SwsContext *scale=nullptr;

    void encode(const Receive &receive);
public:
    Jpeg() = default;
    Jpeg(const Jpeg &) = delete;
    ~Jpeg();
    void open(const AVCodecParameters *params);
    void push(const AVPacket *packet, const Receive &receive, const std::function<bool()> &due);
};
}
