# Image conversion

`Nv12ToRgbOp` uses NPP to convert full-resolution BT.709 NV12 frames to RGB8 images.
Link `isaac::operators::image_conversion` to use it.

`YuvToRgbOp` converts and resizes NV12, UYVY, or YUYV frames to contiguous HWC RGB8
tensors. Link `isaac::operators::image_conversion::yuv_to_rgb` to use it.
`OP_image_conversion` enables both graph operators.

## CUDA kernel

`convert_yuv_to_rgb` accepts device pointers, dimensions, row pitches in bytes, and a
CUDA stream. Source width and height must be even. Output width and height must be
positive and may be odd. The destination pitch must hold at least three bytes per
output pixel.



The kernel supports BT.601 and BT.709, takes packed YUV chroma from the even row of each row
pair, and rounds and clips to RGB8 before bilinear resizing. It does not expand
limited-range luma.

With `OP_image_conversion=ON`, build just the CUDA kernel with
`cmake --build <build-dir> --target image_conversion_yuv_to_rgb_kernel`.
Include `operators/image_conversion/yuv_to_rgb.h` and link
`isaac::operators::image_conversion::yuv_to_rgb_kernel`.
