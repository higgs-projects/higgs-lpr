#pragma once

#include "Core.hpp"
#include <filesystem>
#include <onnxruntime_cxx_api.h>

namespace plate {
// One bit per path entered on this image. Disabled paths never count as a hit.
struct RuleUsage {
    bool glareScan=false, dimBoost=false, expand=false, glareCTC=false;
    bool singleRow=false, policeRetry=false, formatRetry=false, correctZero=false;
};
// 一个实例持有检测、识别会话和跨帧跟踪状态。同一实例的推理、切换模型、配置更新应串行调用。
class Engine {
#ifdef HIGGS_LPR_EVENT_REPLAY
public:
    // CPU video evaluator only. One list per detector pass, before fallback or validity filtering.
    std::vector<std::vector<Result>> eventReads;
#endif
private:
    RuleUsage usage;
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"HiggsLPR"};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    Ort::SessionOptions options;
    Ort::Session pose{nullptr}, recognition{nullptr}, fallback{nullptr}, original{nullptr};
    bool originalUnavailable=false;
    std::filesystem::path fallbackPath;
    Stability stability;
    Rules rules;
    int height, width;
    std::u32string_view labels;
    bool clearLPR, cnnCTC;

    std::vector<Ort::Value> run(Ort::Session &session, Floats &input, int h, int w,
                                const char *const *names, size_t count, const char *inputName="image") {
        const int64_t dims[]={1,3,h,w};
        auto value=Ort::Value::CreateTensor<float>(memory,input.data(),input.size(),dims,4);
        return session.Run(Ort::RunOptions{nullptr},&inputName,&value,1,names,count);
    }
    static const float *checked(const Ort::Value &value, std::vector<int64_t> dims) {
        auto info=value.GetTensorTypeAndShapeInfo();
        if (info.GetShape()!=dims || info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("Incompatible ONNX output");
        return value.GetTensorData<float>();
    }
public:
    Engine(const char *detectorPath, const char *recognitionPath, std::u32string_view expected={}, int threads=2) {
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        options.AddConfigEntry("session.intra_op.allow_spinning","0");
        options.AddConfigEntry("session.inter_op.allow_spinning","0");
        pose=Ort::Session(env,detectorPath,options);
        fallbackPath=std::filesystem::path(detectorPath).parent_path()/"recog_cnn_ctc.onnx";
        selectRecognitionModel(recognitionPath,expected);
    }

    // 先验证新模型的输入、输出和字表，成功后替换识别器并重置跟踪，复用检测器。
    void selectRecognitionModel(const char *path, std::u32string_view expected={}) {
        Ort::Session candidate(env,path,options);
        Ort::AllocatorWithDefaultOptions allocator;
        // The published ClearLPR graph has one input (images) and only the eight character logits.
        bool isClear=candidate.GetOutputCount()==1;
        if (candidate.GetInputCount()!=1 || (!isClear && candidate.GetOutputCount()!=2) ||
            std::string_view(candidate.GetInputNameAllocated(0,allocator).get())!=(isClear ? "images" : "image") ||
            std::string_view(candidate.GetOutputNameAllocated(0,allocator).get())!=(isClear ? "logits" : "characters") ||
            (!isClear && std::string_view(candidate.GetOutputNameAllocated(1,allocator).get())!="colors"))
            throw std::runtime_error("Incompatible recognition interface");
        auto dims=candidate.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (isClear && dims!=std::vector<int64_t>{1,3,64,160})
            throw std::runtime_error("Incompatible ClearLPR input");
        bool isCTC=dims==std::vector<int64_t>{1,3,48,168};
        if (!isCTC && dims!=std::vector<int64_t>{1,3,64,160} && dims!=std::vector<int64_t>{1,3,224,224})
            throw std::runtime_error("Unsupported recognition input");
        auto output=candidate.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        auto symbols=isCTC ? ctcAlphabet : alphabet;
        if (isCTC && output==std::vector<int64_t>{1,21,78}) symbols=referenceAlphabet;
        if (output.size()!=3 || output[0]!=1 || output[2]!=int64_t(symbols.size()) ||
            (isCTC ? (output[1]!=21 && output[1]!=42) : output[1]!=8) ||
            (!expected.empty() && expected!=symbols))
            throw std::runtime_error("Incompatible recognition alphabet");
        recognition=std::move(candidate);
        labels=symbols;
        if (labels==referenceAlphabet) original=Ort::Session{nullptr};
        cnnCTC=isCTC && output[1]==21;
        clearLPR=isClear;
        height=int(dims[2]);
        width=int(dims[3]);
        reset();
    }
    // One detector pass for offline comparisons. No fallback, tracking or OCR filtering.
    std::vector<Box> detectOnly(Image frame) { return detect(frame,640,12); }
    const RuleUsage &lastUsage() const { return usage; }
    // 已有四角时只读取这个车牌，适用于独立检查裁图 OCR。
    Result recognize(Image frame, Box box, Floats *input=nullptr) {
        return read(frame,box,0,1,Reader::selected,false,input);
    }
private:
    enum class Reader { selected, trainedCTC, originalCTC };
    Result read(Image frame, Box box, float margin, int gain, Reader reader=Reader::selected, bool normalize=false,
                Floats *input=nullptr) {
        bool assisting=reader!=Reader::selected;
        auto symbols=reader==Reader::originalCTC ? referenceAlphabet : assisting ? ctcAlphabet : labels;
        int w=assisting ? 168 : width, h=assisting ? 48 : height;
        auto mode=symbols==referenceAlphabet && box.twoRows ? CropMode::stackRows : CropMode::whole;
        usage.expand |= margin>0;
        usage.dimBoost |= gain>1;
        auto quad=box.crop(margin);
        auto crop=frame.rectify(quad,w,h,symbols!=alphabet,gain,mode);
        if (normalize) normalizePlate(crop);
        if (input) *input=crop;
        if (clearLPR && !assisting) {
            const char *output="logits";
            auto predictions=run(recognition,crop,h,w,&output,1,"images");
            return decode(checked(predictions[0],{1,8,int64_t(symbols.size())}),nullptr,box,8,symbols,rules);
        }
        const char *outputs[]={"characters","colors"};
        auto &session=reader==Reader::originalCTC ? original : assisting ? fallback : recognition;
        auto predictions=run(session,crop,h,w,outputs,2);
        auto dims=predictions[0].GetTensorTypeAndShapeInfo().GetShape();
        if (dims.size()!=3 || dims[1]<1 || dims[1]>42) throw std::runtime_error("Invalid recognition output");
        return decode(checked(predictions[0],{1,dims[1],int64_t(symbols.size())}),
                      checked(predictions[1],{1,5}),box,int(dims[1]),symbols,rules);
    }
    std::vector<Box> detect(Image frame, int side, size_t limit, int inset=0, bool gamma=false) {
        Letterbox input(frame,side,inset,gamma);
        const char *outputs[]={"plates"};
        auto predictions=run(pose,input.tensor,input.h,input.w,outputs,1);
        auto rows=checked(predictions[0],{1,300,14});
        std::vector<Box> boxes;
        for (int i=0; i<300; ++i) {
            Box box{};
            if (!input.proposal(rows+i*14,box)) continue;
            boxes.push_back(box);
            if (boxes.size()>=limit) break;
        }
        return boxes;
    }
    // Shared across scales on a single frame. Do not retry every box in a busy scene.
    struct Recovery {
        bool night;
        int remaining;
        int referenceLeft=remaining;
        bool equalized=false;
        std::vector<Box> formatAttempts{};
        std::vector<Result> rejected{};
        void reject(const Result &candidate) {
            for (auto &old:rejected) {
                if (!old.box.sameLocation(candidate.box)) continue;
                if ((old.number.empty() && !candidate.number.empty()) ||
                    (old.number.empty()==candidate.number.empty() &&
                     candidate.box.score*(candidate.number.empty()?1:candidate.mean)>old.box.score*(old.number.empty()?1:old.mean)))
                    old=candidate;
                return;
            }
            rejected.push_back(candidate);
        }
        void appendDiagnostics(std::vector<Result> &valid) const {
            for (const auto &r:rejected)
                if (valid.size()<12 && std::none_of(valid.begin(),valid.end(),
                    [&](const auto &v){return r.box.sameLocation(v.box);})) valid.push_back(r);
        }
        void preview(std::vector<Result> &out) const {
            if (!rejected.empty()) out.push_back(rejected.front());
        }
    };
    // Reference retries share the 78-symbol model and a frame-level budget.
    // Format retry preserves the detector's layout. The other paths try one line.
    bool tryReference(Image frame, Result &candidate, Recovery &budget, bool quick) {
        if (!budget.referenceLeft) return false;
        auto reason=candidate.referenceRetry();
        if (reason==Fallback::none && !candidate.box.twoRows && candidate.number.size()==7 &&
            (candidate.color==0 || candidate.color==U'白') && candidate.stable() && candidate.common() &&
            frame.redSuffix(candidate.box.q,rules)) reason=Fallback::police;
        if (reason==Fallback::none || (reason==Fallback::police && !rules.policeRetry) ||
            (reason==Fallback::singleRow && !rules.singleRow)) return false;
        if (reason==Fallback::format) {
            if (labels==referenceAlphabet || std::any_of(budget.formatAttempts.begin(),budget.formatAttempts.end(),
                [&](const auto &box){return candidate.box.sameLocation(box);})) return false;
            budget.formatAttempts.push_back(candidate.box);
        }
        bool selected=labels==referenceAlphabet;
        if (selected && reason==Fallback::police && !quick) return false;
        if (!selected && !original) {
            if (originalUnavailable) return false;
            auto path=fallbackPath.parent_path()/"recog_cnn_ctc_ref.onnx";
            if (!std::filesystem::exists(path)) { originalUnavailable=true; return false; }
            original=Ort::Session(env,path.c_str(),options);
        }
        --budget.referenceLeft;
        usage.singleRow |= reason==Fallback::singleRow;
        usage.policeRetry |= reason==Fallback::police;
        usage.formatRetry |= reason==Fallback::format;
        Box whole=candidate.box;
        if (reason!=Fallback::format) whole.twoRows=false;
        float margin=rules.expand && quick && reason==Fallback::police ? rules.quickMargin : 0.f;
        auto other=read(frame,whole,margin,1,selected ? Reader::selected : Reader::originalCTC);
        if (!other.acceptsReference(reason)) return false;
        if (candidate.mean>=rules.stableMean && candidate.weakest>=rules.stableWeak && candidate.plausible() &&
            (other.mean<rules.overrideMean || other.weakest<rules.overrideWeak)) return false;
        other.fallback=reason;
        candidate=std::move(other);
        return true;
    }
    void recover(Image frame, Box box, Result &candidate, Recovery &budget) {
        if (!rules.glareCTC || !budget.remaining || box.twoRows || box.score<rules.stableDetection) return;
        bool stable=candidate.stable();
        if (stable && !budget.night) return;
        // A valid special plate is not eligible for common-format automatic confirmation.
        if (candidate.plausible() && !candidate.common()) return;
        int side=frame.glareSide(box.q,rules);
        if (stable && (!rules.expand || !side)) return;
        bool washedOut=budget.equalized && frame.plateLuma(box.q)>=rules.washedLuma;
        if (!side && !budget.night && !washedOut) return;
        --budget.remaining;
        // A selected 21-step CTC can re-read its own crop. Other models borrow the bundled CTC.
        if (!cnnCTC && !fallback) {
            if (!std::filesystem::exists(fallbackPath)) return;
            fallback=Ort::Session(env,fallbackPath.c_str(),options);
        }
        auto expand=[&](float margin) {
            return Box{box.crop(side<0 ? margin : 0.f,side>0 ? margin : 0.f),box.score,false};
        };
        usage.glareCTC=true;
        usage.expand |= rules.expand && side!=0;
        auto crop=rules.expand ? expand(rules.margin) : box;
        auto reader=cnnCTC ? Reader::selected : Reader::trainedCTC;
        auto color=cnnCTC && !side ? candidate : read(frame,crop,0,1,reader);
        auto result=color;
        if (side || !color.stable()) {
            result=read(frame,crop,0,1,reader,true);
            result.color=color.color;
        }
        if (!result.stable() || !result.common()) return;
        if (stable) {
            if (candidate.number==result.number) return;
            // A clipped edge can yield a confident wrong number. Require agreement at two margins.
            auto check=read(frame,expand(rules.checkMargin),0,1,reader,true);
            if (!check.stable() || check.number!=result.number) return;
        }
        result.box=box;
        result.fallback=Fallback::glare;
        candidate=std::move(result);
    }
    std::vector<Result> readBoxes(Image frame, const std::vector<Box> &boxes, bool retry, Recovery &budget,
                                  bool quick=false) {
        std::vector<Result> results;
#ifdef HIGGS_LPR_EVENT_REPLAY
        auto &reads = eventReads.emplace_back();
#endif
        for (const auto &box:boxes) {
            if (box.score<rules.minDetection) {
                budget.reject(Result{box,{},0,0,0,false,Fallback::none,rules});
                continue;
            }
            bool dim=box.score>=rules.stableDetection && !box.twoRows && frame.plateLuma(box.q)<rules.dimLuma;
            float margin=!rules.expand ? 0 : dim ? rules.margin : retry && !box.twoRows ? rules.retryMargin : 0.f;
            auto candidate=read(frame,box,margin,rules.dimBoost && dim ? 3 : 1);
#ifdef HIGGS_LPR_EVENT_REPLAY
            reads.push_back(candidate);
#endif
            if (margin>0 && !candidate.plausible()) {
                budget.reject(candidate);
                candidate=read(frame,box,0,1);
            }
            if (!tryReference(frame,candidate,budget,quick)) recover(frame,box,candidate,budget);
            usage.correctZero |= candidate.correctedZero;
            if (candidate.plausible()) results.push_back(candidate); else budget.reject(candidate);
        }
        std::stable_sort(results.begin(),results.end(),[](const auto &a,const auto &b){
            return a.box.score*a.mean > b.box.score*b.mean;
        });
        return results;
    }
    std::vector<Result> gammaScan(Image frame, Recovery &budget, size_t limit) {
        usage.glareScan=true;
        return readBoxes(frame,detect(frame,640,limit,0,true),false,budget);
    }
    std::vector<Result> scan(Image frame, bool quick, Recovery &budget) {
        size_t limit=quick ? 4 : 12;
        auto results=readBoxes(frame,detect(frame,quick ? 384 : 640,limit),false,budget,quick);
        if (!results.empty()) return results;
        if (rules.glareScan && budget.night) results=gammaScan(frame,budget,limit);
        if (quick || !results.empty()) return results;
        results=readBoxes(frame,detect(frame,960,limit),true,budget);
        if (!results.empty()) return results;
        if (!rules.glareScan) return results;
        auto contrast=frame.equalizedHighlights(rules);
        if (contrast.empty()) return results;
        usage.glareScan=true;
        budget.equalized=true;
        return readBoxes(frame,detect({contrast.data(),frame.w,frame.h},960,limit),true,budget);
    }
public:
    // 完整照片模式还返回已定位但读号失败的框，供界面显示裁图和失败原因。
    std::vector<Result> scan(Image frame, bool quick) {
        usage={};
        Recovery budget{frame.strongGlare(rules),quick ? 1 : 3};
        auto valid=scan(frame,quick,budget);
        if (!quick) budget.appendDiagnostics(valid);
        return valid;
    }
    // Explicit photo comparison uses the reference reader without changing the camera tracker.
    std::vector<Result> originalPhoto(Image frame) {
        if (labels==referenceAlphabet) return scan(frame,false);
        if (!original) {
            auto path=fallbackPath.parent_path()/"recog_cnn_ctc_ref.onnx";
            original=Ort::Session(env,path.c_str(),options);
        }
        // Swap just the reader and its input contract; keep the detector and rules warm.
        std::u32string_view otherLabels=referenceAlphabet;
        int otherWidth=168,otherHeight=48;
        bool otherClear=false,otherCTC=true;
        auto swapReader=[&] {
            std::swap(recognition,original);
            std::swap(labels,otherLabels);
            std::swap(width,otherWidth);
            std::swap(height,otherHeight);
            std::swap(clearLPR,otherClear);
            std::swap(cnnCTC,otherCTC);
        };
        swapReader();
        try {
            auto results=scan(frame,false);
            swapReader();
            return results;
        } catch (...) { swapReader(); throw; }
    }
    void configure(const Rules &value) { rules=value; reset(); }
    void reset() { stability={}; }
    int candidateHits() const { return stability.hits; }
    bool hasCandidate() const { return stability.hits>0; }
    bool onlyVerified() const { return stability.onlyVerified; }
    // 变焦搜索时探测新车牌，探测帧不累计到连续确认次数。
    bool hasNewPlate(Image frame) {
        auto boxes=detect(frame,384,4);
        distinctBoxes(boxes,rules.minDetection);
        if (boxes.size()>stability.confirmed.size()) return true;
        // Ambiguous count: compare at most two crops without retries.
        for (size_t i=0; i<boxes.size() && i<2; ++i)
            if (stability.newReading(read(frame,boxes[i],0,1))) return true;
        return false;
    }
    void resetCandidate() { stability.resetCandidate(); }
    // 自动模式跨帧积累计数，高清复核成功才返回确认结果；preview 可接收尚未确认的诊断读数。
    // mobile 控制手机中心补扫，hot 收紧推理预算，两个标志均由调用端提供。
    std::vector<Result> process(Image frame, bool automatic, int64_t ms, bool mobile=true, bool hot=false,
                                std::vector<Result> *preview=nullptr, bool *mismatch=nullptr) {
        if (mismatch) *mismatch=false;
        if (!automatic) { reset(); return scan(frame,false); }
        usage={};
        Recovery budget{!hot && frame.strongGlare(rules),hot ? 0 : 1};
        auto fast=readBoxes(frame,detect(frame,384,4),false,budget,true);
        bool gamma=rules.glareScan && fast.empty() && budget.night && stability.tryGlare(ms);
        if (gamma) fast=gammaScan(frame,budget,4);
        auto trackable=[&](const Result &p){ return stability.canTrack(p,frame.w,frame.h); };
        auto addCenter=[&](int side) {
            auto extra=readBoxes(frame,detect(frame,side,4,frame.h/4),false,budget);
            fast.insert(fast.end(),extra.begin(),extra.end());
        };
        int verifySide=0;
        if (mobile && rules.hdScan && !hot && !gamma && std::none_of(fast.begin(),fast.end(),trackable) && stability.tryCenter(ms)) {
            addCenter(512);
            verifySide=768;
            if (std::none_of(fast.begin(),fast.end(),trackable) && stability.tryDetail(ms)) {
                addCenter(768);
                verifySide=960;
            }
        }
        // Multiple detector passes on one source frame count as one observation.
        int match=stability.update(fast,frame.w,frame.h,ms,!mobile || hot || !rules.hdScan || verifySide==960,mobile);
        if (match<0) {
            if (preview) {
                if (fast.empty()) budget.preview(*preview);
                else if (!fast.front().stable() || (!rules.policeLive && !fast.front().common()))
                    preview->push_back(fast.front());
            }
            return {};
        }
        const auto &target=fast[match];
        std::vector<Result> full;
        Recovery verify{budget.night, hot ? 0 : 1};
        if (hot) full=readBoxes(frame,detect(frame,640,12),false,verify);
        else if (verifySide) full=readBoxes(frame,detect(frame,verifySide,12,frame.h/4),false,verify);
        else if (budget.night) {
            // Verify against the original first. Never repeat the same Gamma inference.
            full=readBoxes(frame,detect(frame,640,12),false,verify);
            if (rules.glareScan && full.empty() && !gamma) full=gammaScan(frame,verify,12);
        } else full=scan(frame,false,verify);
        for (auto it=full.begin(); it!=full.end(); ++it) {
            if (!it->stable() || it->number!=target.number) continue;
            float dx=(it->box.center(0)-target.box.center(0))/frame.w;
            float dy=(it->box.center(1)-target.box.center(1))/frame.h;
            if (std::hypot(double(dx),double(dy))<.1) {
                stability.confirm(target.number,mobile ? ms+8000 : 0);
                std::rotate(full.begin(),it,it+1);
                // Keep failed boxes from the confirmation frame available for manual annotation.
                verify.appendDiagnostics(full);
                return full;
            }
        }
        stability.resetCandidate();
        if (mismatch) *mismatch=true;
        if (preview) {
            if (full.empty()) verify.preview(*preview);
            else preview->push_back(full.front());
        }
        return {};
    }
};
}
