#import <TargetConditionals.h>
#if TARGET_OS_OSX
#import <AppKit/AppKit.h>
#else
#import <UIKit/UIKit.h>
#endif

NS_ASSUME_NONNULL_BEGIN
@interface PLReading : NSObject
@property(nonatomic,copy) NSString *number;
@property(nonatomic,copy) NSString *color;
@property(nonatomic) BOOL doubleRow;
@property(nonatomic,copy,nullable) NSString *problem;
@property(nonatomic) BOOL correctedZero;
@property(nonatomic) BOOL ctcFallback;
@property(nonatomic,copy,nullable) NSString *fallbackNote;
@property(nonatomic,copy,nullable) NSString *fallbackReader;
@property(nonatomic) float mean;
@property(nonatomic,copy) NSArray<NSValue *> *corners;
@end

// All methods must run on the same serial inference queue.
@interface PLScanner : NSObject
+ (NSArray<NSDictionary<NSString *, id> *> *)ruleFields NS_SWIFT_NAME(ruleFields());
- (void)configureRules:(NSDictionary<NSString *, NSNumber *> *)values NS_SWIFT_NAME(configureRules(_:));
- (BOOL)selectRecognitionModel:(NSString *)file alphabet:(NSString *)alphabet error:(NSError **)error
    NS_SWIFT_NAME(selectRecognitionModel(_:alphabet:));
- (nullable NSArray<PLReading *> *)scan:(CGImageRef)image
                             automatic:(BOOL)automatic
                          milliseconds:(int64_t)milliseconds
                                 error:(NSError **)error;
- (void)reset;
@property(nonatomic, readonly) BOOL hasCandidate;
@property(nonatomic, readonly) BOOL onlyVerified;
- (nullable NSNumber *)hasNewPlate:(CGImageRef)image error:(NSError **)error NS_SWIFT_NAME(hasNewPlate(_:));
- (void)resetCandidate;
@end
NS_ASSUME_NONNULL_END
