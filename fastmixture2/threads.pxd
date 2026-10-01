# cython: language_level=3

# Accelerate stores its BLAS threading mode on each calling thread
cdef extern from *:
    """
    #ifdef __APPLE__
    #include <dlfcn.h>
    static void *fm_blas_lib = NULL;
    static int (*fm_blas_get)(void) = NULL;
    static int (*fm_blas_set)(int) = NULL;

    static inline int fm_blas_init(void) {
        if (fm_blas_lib == NULL) {
            fm_blas_lib = dlopen(
                "/System/Library/Frameworks/Accelerate.framework/Accelerate",
                RTLD_LAZY | RTLD_LOCAL);
            if (fm_blas_lib != NULL) {
                fm_blas_get = (int (*)(void))dlsym(fm_blas_lib, "BLASGetThreading");
                fm_blas_set = (int (*)(int))dlsym(fm_blas_lib, "BLASSetThreading");
            }
        }
        return fm_blas_get != NULL && fm_blas_set != NULL;
    }

    static inline int fm_blas_serial(void) {
        if (fm_blas_get == NULL || fm_blas_set == NULL) return -1;
        const int old = fm_blas_get();
        return fm_blas_set(1) == 0 ? old : -1;
    }

    static CYTHON_UNUSED inline void fm_blas_restore(int old) {
        if (old >= 0) fm_blas_set(old);
    }
    #else
    static inline int fm_blas_init(void) { return 1; }
    static inline int fm_blas_serial(void) { return -1; }
    static CYTHON_UNUSED inline void fm_blas_restore(int old) { (void)old; }
    #endif
    """
    int fm_blas_init() noexcept nogil
    int fm_blas_serial() noexcept nogil
    void fm_blas_restore(int) noexcept nogil
