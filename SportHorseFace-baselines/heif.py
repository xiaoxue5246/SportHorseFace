"""Read the display-oriented primary RGB image with libheif (CFFI ABI mode)."""

from ctypes.util import find_library
from functools import lru_cache
import os

from cffi import FFI
from PIL import Image


@lru_cache(maxsize=1)
def _library():
    ffi = FFI()
    ffi.cdef("""
        typedef struct heif_context heif_context;
        typedef struct heif_image_handle heif_image_handle;
        typedef struct heif_image heif_image;
        struct heif_error { int code; int subcode; const char *message; };
        heif_context *heif_context_alloc(void);
        void heif_context_free(heif_context *);
        struct heif_error heif_context_read_from_file(heif_context *, const char *, const void *);
        struct heif_error heif_context_get_primary_image_handle(heif_context *, heif_image_handle **);
        void heif_image_handle_release(const heif_image_handle *);
        struct heif_error heif_decode_image(const heif_image_handle *, heif_image **, int, int, const void *);
        int heif_image_get_width(const heif_image *, int);
        int heif_image_get_height(const heif_image *, int);
        const unsigned char *heif_image_get_plane_readonly(const heif_image *, int, int *);
        void heif_image_release(const heif_image *);
    """)
    return ffi, ffi.dlopen(find_library("heif") or "libheif.so.1")


def read_heif(path):
    ffi, lib = _library()

    def check(error):
        if error.code:
            raise ValueError(f"{path}: {ffi.string(error.message).decode(errors='replace')}")

    context = lib.heif_context_alloc()
    if context == ffi.NULL:
        raise MemoryError("libheif could not allocate an image context")
    handle = ffi.new("heif_image_handle **")
    image = ffi.new("heif_image **")
    try:
        check(lib.heif_context_read_from_file(context, os.fsencode(path), ffi.NULL))
        check(lib.heif_context_get_primary_image_handle(context, handle))
        # heif_colorspace_RGB = 1, heif_chroma_interleaved_RGB = 10.
        check(lib.heif_decode_image(handle[0], image, 1, 10, ffi.NULL))
        channel = 10  # heif_channel_interleaved
        size = (
            lib.heif_image_get_width(image[0], channel),
            lib.heif_image_get_height(image[0], channel),
        )
        stride = ffi.new("int *")
        pixels = lib.heif_image_get_plane_readonly(image[0], channel, stride)
        if pixels == ffi.NULL:
            raise ValueError(f"{path}: missing RGB plane")
        raw = bytes(ffi.buffer(pixels, stride[0] * size[1]))
        rgb = Image.frombytes("RGB", size, raw, "raw", "RGB", stride[0])
        return rgb
    finally:
        if image[0] != ffi.NULL:
            lib.heif_image_release(image[0])
        if handle[0] != ffi.NULL:
            lib.heif_image_handle_release(handle[0])
        lib.heif_context_free(context)
