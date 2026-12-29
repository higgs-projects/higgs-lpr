#import "Bridge.h"
#include "Runtime.hpp"
#include <memory>

@implementation PLReading
@end

static NSString *text(std::u32string_view characters) {
    return [[NSString alloc] initWithBytes:characters.data()
                                    length:characters.size()*sizeof(char32_t)
                                  encoding:NSUTF32LittleEndianStringEncoding];
}

// iOS 和 macOS 共用此桥接。像素由调用方的 vector 持有，有效期覆盖本次同步推理。
static plate::Image frameFromImage(CGImageRef image, std::vector<uint32_t> &pixels) {
    int w = (int)CGImageGetWidth(image), h = (int)CGImageGetHeight(image);
    if (w<2 || h<2 || w>4096 || h>4096) throw std::invalid_argument("image dimensions");
    pixels.resize(w*h);
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(pixels.data(),w,h,8,w*4,space,
        (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
    CGColorSpaceRelease(space);
    if (!ctx) throw std::runtime_error("context");
    CGContextDrawImage(ctx,CGRectMake(0,0,w,h),image);
    CGContextRelease(ctx);
    return {pixels.data(),w,h};
}

@implementation PLScanner {
    std::unique_ptr<plate::Engine> _engine;
}

+ (NSArray<NSDictionary<NSString *, id> *> *)ruleFields {
    NSMutableArray *fields = [NSMutableArray array];
    for (const auto &f : plate::ruleFields) {
        [fields addObject:@{@"key": @(f.key), @"group": @(f.group), @"title": @(f.title),
                             @"initial": @(f.initial), @"low": @(f.low), @"high": @(f.high),
                             @"unit": @(f.unit), @"floor": @(f.floor), @"gap": @(f.gap)}];
    }
    return fields;
}

- (void)configureRules:(NSDictionary<NSString *, NSNumber *> *)values {
    plate::Rules rules;
    for (NSString *key in values) rules.set(key.UTF8String, values[key].intValue);
    if (_engine) _engine->configure(rules);
}

- (void)reset {
    if (_engine) _engine->reset();
}

- (BOOL)hasCandidate {
    return _engine && _engine->hasCandidate();
}

- (BOOL)onlyVerified {
    return _engine && _engine->onlyVerified();
}

- (void)resetCandidate {
    if (_engine) _engine->resetCandidate();
}

- (BOOL)selectRecognitionModel:(NSString *)file alphabet:(NSString *)alphabet error:(NSError **)error {
    try {
        NSBundle *bundle = NSBundle.mainBundle;
        NSString *recognitionPath = [bundle pathForResource:file ofType:nil inDirectory:@"models"];
        if (!recognitionPath) throw std::runtime_error("Missing recognizer");
        auto expected = [alphabet isEqual:text(plate::ctcAlphabet)] ? plate::ctcAlphabet : plate::alphabet;
        if ([alphabet isEqual:text(plate::referenceAlphabet)]) expected = plate::referenceAlphabet;
        if (![alphabet isEqual:text(expected)]) throw std::runtime_error("Unknown recognition alphabet");
        if (_engine) {
            _engine->selectRecognitionModel(recognitionPath.fileSystemRepresentation,expected);
        } else {
            NSString *pose = [bundle pathForResource:@"pose26" ofType:@"onnx" inDirectory:@"models"];
            if (!pose) throw std::runtime_error("Missing detector");
            _engine = std::make_unique<plate::Engine>(pose.fileSystemRepresentation,recognitionPath.fileSystemRepresentation,expected);
        }
        return YES;
    } catch (const std::exception &) {
        if (error) *error = [NSError errorWithDomain:@"dev.higgs.lpr.inference" code:2
            userInfo:@{NSLocalizedDescriptionKey:@"识别模型加载失败，请核对模型文件。"}];
        return NO;
    }
}

- (nullable NSNumber *)hasNewPlate:(CGImageRef)image error:(NSError **)error {
    try {
        if (!_engine) throw std::runtime_error("No detector");
        std::vector<uint32_t> pixels;
        return @(_engine->hasNewPlate(frameFromImage(image,pixels)));
    } catch (const std::exception &) {
        if (error) *error = [NSError errorWithDomain:@"dev.higgs.lpr.inference" code:1
            userInfo:@{NSLocalizedDescriptionKey:@"车牌定位失败，请重新打开相机。"}];
        return nil;
    }
}

- (nullable NSArray<PLReading *> *)scan:(CGImageRef)image
                             automatic:(BOOL)automatic
                          milliseconds:(int64_t)milliseconds
                                 error:(NSError **)error {
    try {
        if (!_engine) throw std::runtime_error("No recognizer selected");
        std::vector<uint32_t> pixels;
        auto frame = frameFromImage(image,pixels);
        bool hot = NSProcessInfo.processInfo.thermalState >= NSProcessInfoThermalStateSerious;
        std::vector<plate::Result> preview;
        auto results = _engine->process(frame,automatic,milliseconds,!TARGET_OS_OSX,hot,&preview);
        bool previewOnly = automatic && results.empty() && !preview.empty();
        if (previewOnly) results.swap(preview);
        NSMutableArray *items = [NSMutableArray array];
        for (const auto &r : results) {
            PLReading *item = [PLReading new];
            item.number = text(r.number);
            item.color = r.color ? [text(std::u32string_view(&r.color,1)) stringByAppendingString:@"牌"] : @"";
            item.mean = r.mean;
            if (r.box.score<r.rules.minDetection) item.problem = @"定位置信度低";
            else if (r.number.empty()) item.problem = @"识别失败";
            else if (!r.validFormat()) item.problem = @"识别格式错误";
            else if (!r.plausible()) item.problem = @"识别置信度低";
            else if (previewOnly) item.problem = @"未通过自动确认";
            item.doubleRow = r.box.twoRows;
            item.correctedZero = r.correctedZero;
            item.ctcFallback = r.fallback!=plate::Fallback::none;
            switch (r.fallback) {
                case plate::Fallback::none: break;
                case plate::Fallback::glare:
                    item.fallbackNote = @"CNN + CTC 强光补读";
                    break;
                case plate::Fallback::singleRow:
                    item.fallbackNote = @"原版 CNN + CTC 单行补读";
                    item.fallbackReader = @"原版 CNN + CTC";
                    break;
                case plate::Fallback::format:
                    item.fallbackNote = @"原版 CNN + CTC 格式补读";
                    item.fallbackReader = @"原版 CNN + CTC";
                    break;
                case plate::Fallback::police:
                    item.fallbackNote = @"原版 CNN + CTC 警牌补读";
                    item.fallbackReader = @"原版 CNN + CTC";
                    break;
            }
            NSMutableArray *points = [NSMutableArray array];
            for (int i=0; i<8; i+=2) {
                CGPoint p = CGPointMake(r.box.q[i]/frame.w, r.box.q[i+1]/frame.h);
#if TARGET_OS_OSX
                [points addObject:[NSValue valueWithPoint:p]];
#else
                [points addObject:[NSValue valueWithCGPoint:p]];
#endif
            }
            item.corners = points;
            [items addObject:item];
        }
        return items;
    } catch (const std::exception &) {
        [self reset];
        if (error) *error = [NSError errorWithDomain:@"dev.higgs.lpr.inference" code:1
            userInfo:@{NSLocalizedDescriptionKey:@"识别失败，请核对模型文件或更换照片。"}];
        return nil;
    }
}
@end
