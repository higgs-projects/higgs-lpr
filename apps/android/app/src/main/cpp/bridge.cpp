// JNI owns only frame transfer and Java result construction; inference lives in apps/shared.
#include "Runtime.hpp"
#include <jni.h>
#include <memory>

namespace {
struct Scanner {
    plate::Engine engine;
    std::vector<uint32_t> pixels;
    Scanner(const std::string &detector,const std::string &model,const std::u32string &labels)
        :engine(detector.c_str(),model.c_str(),labels){}
    // 将 Java ARGB 数组复制到可复用的缓冲区，耗时推理期间 JVM 可自由移动原数组。
    plate::Image image(JNIEnv *env,jintArray array,int w,int h){
        int64_t n=int64_t(w)*h;
        if(!array || w<=0 || h<=0 || n>env->GetArrayLength(array))
            throw std::invalid_argument("Invalid ARGB frame");
        pixels.resize(size_t(n));
        env->GetIntArrayRegion(array,0,jsize(n),reinterpret_cast<jint*>(pixels.data()));
        if(env->ExceptionCheck())throw std::runtime_error("Cannot read pixels");
        return {pixels.data(),w,h};
    }
};
Scanner &get(jlong handle){return *reinterpret_cast<Scanner*>(handle);}
void fail(JNIEnv *env,const std::exception &error){
    if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),error.what());
}
std::string path(JNIEnv *env,jstring value){
    const char *chars=env->GetStringUTFChars(value,nullptr);
    if(!chars)throw std::bad_alloc();
    std::string result;
    try {result=chars;} catch(...){env->ReleaseStringUTFChars(value,chars);throw;}
    env->ReleaseStringUTFChars(value,chars);
    return result;
}
std::u32string alphabet(JNIEnv *env,jstring value){
    if(!value)return {};
    std::vector<jchar> chars(env->GetStringLength(value));
    env->GetStringRegion(value,0,chars.size(),chars.data());
    return {chars.begin(),chars.end()};
}
jstring text(JNIEnv *env,const std::u32string &s){
    // All symbols in the model vocabulary are BMP characters.
    std::u16string chars(s.begin(),s.end());
    return env->NewString(reinterpret_cast<const jchar*>(chars.data()),chars.size());
}
jobject reading(JNIEnv *env,jclass cls,jmethodID ctor,const plate::Result &r){
    if(env->PushLocalFrame(6)<0)return nullptr;
    auto raw=r.number;
    if(r.correctedZero)raw[1]=U'0';
    auto number=text(env,r.number),original=text(env,raw);
    auto color=text(env,r.color?std::u32string{r.color,U'牌'}:U"");
    auto corners=env->NewFloatArray(8);
    jobject item=nullptr;
    if(!env->ExceptionCheck()){
        env->SetFloatArrayRegion(corners,0,8,r.box.q.data());
        int problem=r.box.score<r.rules.minDetection?1:r.number.empty()?2:!r.validFormat()?3:!r.plausible()?4:0;
        item=env->NewObject(cls,ctor,number,original,color,corners,r.box.score,r.mean,r.weakest,
                            jint(r.box.twoRows),jint(r.stable()),problem,jint(r.fallback));
    }
    return env->PopLocalFrame(item);
}
struct PlateType {
    jclass cls;
    jmethodID ctor;
    explicit PlateType(JNIEnv *env):cls(env->FindClass("dev/higgs/lpr/engine/Plate")),
        ctor(cls?env->GetMethodID(cls,"<init>","(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;[FFFFZZII)V"):nullptr){
        if(!ctor)throw std::runtime_error("Plate constructor unavailable");
    }
};
jobjectArray readings(JNIEnv *env,const std::vector<plate::Result> &results){
    PlateType t(env);
    auto list=env->NewObjectArray(results.size(),t.cls,nullptr);
    for(size_t i=0;i<results.size()&&!env->ExceptionCheck();++i){
        auto value=reading(env,t.cls,t.ctor,results[i]);
        if(!env->ExceptionCheck())env->SetObjectArrayElement(list,i,value);
        env->DeleteLocalRef(value);
    }
    return list;
}
}
#define JNI_ENGINE(name) Java_dev_higgs_lpr_engine_PlateEngine_##name
extern "C" {
JNIEXPORT jlong JNICALL JNI_ENGINE(create)(JNIEnv *env,jclass,jstring detector,jstring model,jstring labels){
    try{return reinterpret_cast<jlong>(new Scanner(path(env,detector),path(env,model),alphabet(env,labels)));}
    catch(const std::exception &e){fail(env,e);return 0;}
}
JNIEXPORT void JNICALL JNI_ENGINE(select)(JNIEnv *env,jclass,jlong p,jstring file,jstring labels){
    try{get(p).engine.selectRecognitionModel(path(env,file).c_str(),alphabet(env,labels));}
    catch(const std::exception &e){fail(env,e);}
}
JNIEXPORT void JNICALL JNI_ENGINE(settings)(JNIEnv *env,jclass,jlong p,jintArray values){
    try{
        jint raw[std::size(plate::ruleFields)];
        if(env->GetArrayLength(values)!=std::size(raw))throw std::invalid_argument("Incompatible rule schema");
        env->GetIntArrayRegion(values,0,std::size(raw),raw);
        if(env->ExceptionCheck())return;
        plate::Rules rules;
        for(size_t i=0;i<std::size(raw);++i)rules.set(plate::ruleFields[i].key,raw[i]);
        get(p).engine.configure(rules);
    }catch(const std::exception &e){fail(env,e);}
}
JNIEXPORT jobjectArray JNICALL JNI_ENGINE(photo)(JNIEnv *env,jclass,jlong p,jintArray a,jint w,jint h,jboolean quick,jboolean original){
    try{
        auto &s=get(p);
        auto frame=s.image(env,a,w,h);
        auto results=original?s.engine.originalPhoto(frame):s.engine.scan(frame,quick);
        return readings(env,results);
    }catch(const std::exception &e){fail(env,e);return nullptr;}
}
JNIEXPORT jobject JNICALL JNI_ENGINE(live)(JNIEnv *env,jclass,jlong p,jintArray a,jint w,jint h,jlong ms,jboolean hot){
    try{
        auto &s=get(p);
        std::vector<plate::Result> preview;
        bool mismatch=false;
        auto results=s.engine.process(s.image(env,a,w,h),true,ms,true,hot,&preview,&mismatch);
        PlateType type(env);
        auto cls=env->FindClass("dev/higgs/lpr/engine/PlateEngine$LiveScan");
        if(!cls)return nullptr;
        auto ctor=env->GetMethodID(cls,"<init>","([Ldev/higgs/lpr/engine/Plate;ZLdev/higgs/lpr/engine/Plate;)V");
        if(!ctor)return nullptr;
        auto result=readings(env,results);
        auto candidate=preview.empty()?nullptr:reading(env,type.cls,type.ctor,preview.front());
        if(env->ExceptionCheck())return nullptr;
        return env->NewObject(cls,ctor,result,jint(mismatch),candidate);
    }catch(const std::exception &e){fail(env,e);return nullptr;}
}
JNIEXPORT jboolean JNICALL JNI_ENGINE(probe)(JNIEnv *env,jclass,jlong p,jintArray a,jint w,jint h){
    try{auto &s=get(p);return s.engine.hasNewPlate(s.image(env,a,w,h));}
    catch(const std::exception &e){fail(env,e);return false;}
}
JNIEXPORT jint JNICALL JNI_ENGINE(hits)(JNIEnv*,jclass,jlong p){return get(p).engine.candidateHits();}
JNIEXPORT jboolean JNICALL JNI_ENGINE(verified)(JNIEnv*,jclass,jlong p){return get(p).engine.onlyVerified();}
JNIEXPORT void JNICALL JNI_ENGINE(reset)(JNIEnv*,jclass,jlong p,jboolean candidate){
    if(candidate)get(p).engine.resetCandidate();else get(p).engine.reset();
}
JNIEXPORT void JNICALL JNI_ENGINE(destroy)(JNIEnv*,jclass,jlong p){delete reinterpret_cast<Scanner*>(p);}
}
