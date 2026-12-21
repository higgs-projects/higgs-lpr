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

@implementation PLScanner {
    std::unique_ptr<plate::Engine> _engine;
}

- (void)reset {
    if (_engine) _engine->reset();
}

- (nullable NSArray<PLReading *> *)scan:(CGImageRef)image
                             automatic:(BOOL)automatic
                          milliseconds:(int64_t)milliseconds
                                 error:(NSError **)error {
    try {
        if (!_engine) {
            NSBundle *bundle = NSBundle.mainBundle;
            NSString *pose = [bundle pathForResource:@"pose26" ofType:@"onnx" inDirectory:@"models"];
            NSString *reader = [bundle pathForResource:@"recog" ofType:@"onnx" inDirectory:@"models"];
            NSURL *url = [bundle URLForResource:@"interface" withExtension:@"json" subdirectory:@"models"];
            NSData *data = url ? [NSData dataWithContentsOfURL:url] : nil;
            NSDictionary *meta = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
            if (!pose || !reader) throw std::runtime_error("Missing models");
            auto engine = std::make_unique<plate::Engine>(pose.fileSystemRepresentation,reader.fileSystemRepresentation);
            if (![meta[@"alphabet"] isEqual:text(engine->labels())] ||
                ![meta[@"blank"] isEqual:@0] || ![meta[@"color_order"] isEqual:@[@"黑",@"蓝",@"绿",@"白",@"黄"]])
                throw std::runtime_error("Incompatible model bundle");
            _engine = std::move(engine);
        }
        int w = (int)CGImageGetWidth(image), h = (int)CGImageGetHeight(image);
        if (w<2 || h<2 || w>4096 || h>4096) throw std::invalid_argument("image dimensions");
        std::vector<uint32_t> pixels(w*h);
        CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(pixels.data(),w,h,8,w*4,space,
            (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
        CGColorSpaceRelease(space);
        if (!ctx) throw std::runtime_error("context");
        CGContextDrawImage(ctx,CGRectMake(0,0,w,h),image);
        CGContextRelease(ctx);
        auto results = _engine->process({pixels.data(),w,h},automatic,milliseconds);
        NSMutableArray *items = [NSMutableArray array];
        for (const auto &r : results) {
            PLReading *item = [PLReading new];
            item.number = text(r.number);
            item.color = [text(std::u32string_view(&r.color,1)) stringByAppendingString:@"牌"];
            item.mean = r.mean;
            item.doubleRow = r.box.twoRows;
            NSMutableArray *points = [NSMutableArray array];
            for (int i=0; i<8; i+=2) {
                CGPoint p = CGPointMake(r.box.q[i]/w, r.box.q[i+1]/h);
                [points addObject:[NSValue valueWithCGPoint:p]];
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
