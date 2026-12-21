#pragma once

#include "Core.hpp"
#include <onnxruntime_cxx_api.h>

namespace plate {
class Engine {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"HiggsLPR"};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    Ort::Session pose{nullptr}, reader{nullptr};
    Stability stability;
    int height, width;
    bool ctc;

    std::vector<Ort::Value> run(Ort::Session &session, Floats &input, int h, int w,
                                const char *const *names, size_t count) {
        const int64_t dims[]={1,3,h,w};
        Ort::Value value=Ort::Value::CreateTensor<float>(memory,input.data(),input.size(),dims,4);
        const char *inputs[]={"image"};
        return session.Run(Ort::RunOptions{nullptr},inputs,&value,1,names,count);
    }
    static const float *checked(const Ort::Value &value, std::vector<int64_t> dims) {
        auto info=value.GetTensorTypeAndShapeInfo();
        if (info.GetShape()!=dims || info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("Incompatible ONNX output");
        return value.GetTensorData<float>();
    }
public:
    Engine(const char *detectorPath, const char *readerPath) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2);
        options.SetInterOpNumThreads(1);
        options.AddConfigEntry("session.intra_op.allow_spinning","0");
        options.AddConfigEntry("session.inter_op.allow_spinning","0");
        pose=Ort::Session(env,detectorPath,options);
        reader=Ort::Session(env,readerPath,options);
        auto dims=reader.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        ctc=dims==std::vector<int64_t>{1,3,48,168};
        if (!ctc && dims!=std::vector<int64_t>{1,3,64,160} && dims!=std::vector<int64_t>{1,3,224,224})
            throw std::runtime_error("Unsupported recognition input");
        height=int(dims[2]);
        width=int(dims[3]);
    }
    std::u32string_view labels() const { return ctc ? ctcAlphabet : alphabet; }

    Result recognize(Image frame, Box box) {
        auto crop=frame.rectify(box.q,width,height,ctc);
        const char *outputs[]={"characters","colors"};
        auto predictions=run(reader,crop,height,width,outputs,2);
        auto dims=predictions[0].GetTensorTypeAndShapeInfo().GetShape();
        if (dims.size()!=3 || dims[1]<1 || dims[1]>42) throw std::runtime_error("Invalid reader output");
        return decode(checked(predictions[0],{1,dims[1],int64_t(labels().size())}),
                      checked(predictions[1],{1,5}),box,int(dims[1]),ctc);
    }
    std::vector<Result> scan(Image frame, bool quick) {
        Letterbox input(frame,quick);
        const char *outputs[]={"plates"};
        auto predictions=run(pose,input.tensor,input.h,input.w,outputs,1);
        auto rows=checked(predictions[0],{1,300,14});
        int count=0;
        std::vector<Result> results;
        for (int i=0; i<300; ++i) {
            Box box{};
            if (!input.proposal(rows+i*14,box)) continue;
            auto candidate=recognize(frame,box);
            if (candidate.plausible()) results.push_back(candidate);
            if (++count >= (quick ? 4 : 12)) break;
        }
        std::stable_sort(results.begin(),results.end(),[](const auto &a,const auto &b){
            return a.box.score*a.mean > b.box.score*b.mean;
        });
        return results;
    }
    void reset() { stability={}; }
    std::vector<Result> process(Image frame, bool automatic, int64_t ms) {
        if (!automatic) { reset(); return scan(frame,false); }
        auto fast=scan(frame,true);
        int match=stability.update(fast,frame.w,frame.h,ms);
        if (match<0) return {};
        reset();
        const auto &target=fast[match];
        auto full=scan(frame,false);
        for (auto it=full.begin(); it!=full.end(); ++it) {
            if (!it->stable() || it->number!=target.number) continue;
            float dx=(it->box.center(0)-target.box.center(0))/frame.w;
            float dy=(it->box.center(1)-target.box.center(1))/frame.h;
            if (std::hypot(double(dx),double(dy))<.1) {
                std::rotate(full.begin(),it,it+1);
                return full;
            }
        }
        return {};
    }
};
}
