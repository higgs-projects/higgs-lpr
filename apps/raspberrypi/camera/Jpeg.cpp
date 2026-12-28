#include "Jpeg.hpp"
#include <stdexcept>

namespace camera {
Jpeg::~Jpeg() {
    sws_freeContext(scale);
    av_frame_free(&decoded);
    av_frame_free(&converted);
    av_packet_free(&output);
    avcodec_free_context(&decoder);
    avcodec_free_context(&encoder);
}

void Jpeg::open(const AVCodecParameters *params) {
    if (!decoded || !converted || !output) throw std::bad_alloc();
    const auto *codec=avcodec_find_decoder(params->codec_id);
    if (!codec) throw std::runtime_error("Video decoder unavailable");
    decoder=avcodec_alloc_context3(codec);
    if (!decoder || avcodec_parameters_to_context(decoder,params)<0)
        throw std::runtime_error("Invalid video parameters");
    decoder->thread_count=2;
    decoder->max_pixels=4096*4096;
    if (avcodec_open2(decoder,codec,nullptr)<0)
        throw std::runtime_error("Cannot start camera decoder");
}

void Jpeg::push(const AVPacket *packet, const Receive &receive, const std::function<bool()> &due) {
    int status=avcodec_send_packet(decoder,packet);
    if (status==AVERROR_INVALIDDATA) return; // e.g. joining a stream between keyframes
    if (status<0) throw std::runtime_error("Video packet decode failed");
    while ((status=avcodec_receive_frame(decoder,decoded))==0) {
        if (due()) encode(receive);
        av_frame_unref(decoded);
    }
    if (status!=AVERROR(EAGAIN) && status!=AVERROR_INVALIDDATA)
        throw std::runtime_error("Video frame decode failed");
}

void Jpeg::encode(const Receive &receive) {
    int w=decoded->width, h=decoded->height;
    if (w<=0 || h<=0 || w>4096 || h>4096) throw std::runtime_error("Unsupported camera dimensions");
    if (!encoder || encoder->width!=w || encoder->height!=h) {
        avcodec_free_context(&encoder);
        const auto *codec=avcodec_find_encoder(AV_CODEC_ID_MJPEG);
        encoder=avcodec_alloc_context3(codec);
        if (!codec || !encoder) throw std::runtime_error("JPEG encoder unavailable");
        encoder->width=w;
        encoder->height=h;
        encoder->pix_fmt=AV_PIX_FMT_YUVJ420P;
        encoder->color_range=AVCOL_RANGE_JPEG;
        encoder->time_base={1,120};
        encoder->thread_count=1;
        encoder->flags|=AV_CODEC_FLAG_QSCALE;
        encoder->global_quality=3*FF_QP2LAMBDA;
        av_frame_unref(converted);
        converted->format=encoder->pix_fmt;
        converted->width=w;
        converted->height=h;
        converted->quality=encoder->global_quality;
        converted->pts=0;
        if (avcodec_open2(encoder,codec,nullptr)<0 || av_frame_get_buffer(converted,32)<0)
            throw std::runtime_error("Cannot start JPEG encoder");
    }
    // Stay in YUV and preserve full-range luminance. Never resize the plate image.
    const auto format=static_cast<AVPixelFormat>(decoded->format);
    scale=sws_getCachedContext(scale,w,h,format,w,h,AV_PIX_FMT_YUV420P,SWS_FAST_BILINEAR,nullptr,nullptr,nullptr);
    if (!scale || av_frame_make_writable(converted)<0) throw std::runtime_error("JPEG conversion unavailable");
    auto matrix=sws_getCoefficients(SWS_CS_DEFAULT);
    bool full=decoded->color_range==AVCOL_RANGE_JPEG || format==AV_PIX_FMT_YUVJ420P;
    sws_setColorspaceDetails(scale,matrix,full,matrix,1,0,1<<16,1<<16);
    if (sws_scale(scale,decoded->data,decoded->linesize,0,h,converted->data,converted->linesize)!=h ||
        avcodec_send_frame(encoder,converted)<0 || avcodec_receive_packet(encoder,output)<0)
        throw std::runtime_error("JPEG conversion failed");
    ++converted->pts;
    receive(output);
    av_packet_unref(output);
}
}
