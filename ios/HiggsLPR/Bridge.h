#import <UIKit/UIKit.h>

NS_ASSUME_NONNULL_BEGIN
@interface PLReading : NSObject
@property(nonatomic,copy) NSString *number;
@property(nonatomic,copy) NSString *color;
@property(nonatomic) BOOL doubleRow;
@property(nonatomic) float mean;
@property(nonatomic,copy) NSArray<NSValue *> *corners;
@end

// All methods must run on the same serial inference queue.
@interface PLScanner : NSObject
- (nullable NSArray<PLReading *> *)scan:(CGImageRef)image
                             automatic:(BOOL)automatic
                          milliseconds:(int64_t)milliseconds
                                 error:(NSError **)error;
- (void)reset;
@end
NS_ASSUME_NONNULL_END
