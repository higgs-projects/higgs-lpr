#pragma once

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}
#include <functional>
#include <string>

namespace camera {
// The callback borrows one complete JPEG. Consumers retaining it must copy or ref it.
using Receive = std::function<void(const AVPacket *)>;
void dual(const std::function<void(char,const AVPacket *)> &receive);
void v4l2Feed(double fps);
void capture(const std::string &input, double fps, const Receive &receive,
             const std::function<void()> &disconnected);
}
